# Data and training

How raw CSV files become validated tables, and how the pipeline picks, checks and registers a model.
Back to the [main README](../README.md).

## Platform

The pipeline runs on **Databricks Free Edition** with serverless compute:

| Concern | Tool |
|---|---|
| Orchestration | Lakeflow Jobs |
| Storage | Delta tables and volumes in Unity Catalog |
| Experiment tracking, model registry | MLflow with Unity Catalog |
| Infrastructure as code | Databricks Asset Bundle (`pipeline/databricks.yml`) |

The bundle has two targets, `dev` and `prod`. Every variant parameter, table name and threshold lives in
`pipeline/config.yaml`, so the code has no hard-coded values and a control experiment is a one-line config change.

Serverless compute means no cluster to manage, but each task waits for its environment to start.
A training iteration takes 30-70 s, while fitting the model itself takes a fraction of a second.

## Medallion architecture

<img src="images/medallion_layers.png" width="720" alt="Record structure in bronze, silver and gold">

| Layer | Tables | Purpose |
|---|---|---|
| Landing | volume `data`: `raw/`, `landing/batches/` | source CSV files as delivered |
| Bronze | `bronze_insurance_raw`, `bronze_insurance_batches` | all values stored as strings, plus `_source_file`, `_ingested_at`, `_rescued_data` |
| Silver | `silver_insurance_clean`, `silver_reference`, `silver_batches` | typed and validated rows used for training and inference |
| Silver | `silver_quarantine` | rejected rows with the raw record and the reason |
| Gold | `gold_predictions` | client-facing data only: features, prediction, `batch_id`, `predicted_at` |
| Ops | `ops_batch_status`, `ops_monitoring_metrics` | pipeline state and monitoring metrics for the team |

Bronze keeps values as strings on purpose. If the source sends something unexpected, the original value is preserved
and can be inspected, instead of turning into a silent null.

Ingestion uses **Auto Loader**. It remembers processed files in a checkpoint, so a rerun never duplicates data.
All tables are **Delta**:
- writes are atomic, so a failure cannot leave half a batch;
- every change creates a table version that can be read later (`VERSION AS OF`);
- `CHECK` constraints reject physically impossible values.

## Data: reference and batches

The dataset is [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance):
1 338 rows, target `charges`, metric MAE. One duplicate was removed, which leaves 1 337 rows.

Rows are shuffled with `seed = 4` and split in two parts:
- **Reference** – the first 40 % (534 rows), used for training. This is "the past".
- **5 batches** of about 160 rows, the data that arrives while the model is in service. One batch is one day.

Drift for the variant is a **prior shift**: from batch 3, copies of smokers are added. The share of smokers grows,
but the dependence of charges on the features stays the same.

| | Reference | Batch 1 | Batch 2 | Batch 3 | Batch 4 | Batch 5 |
|---|---|---|---|---|---|---|
| Rows | 534 | 161 | 161 | 209 | 256 | 304 |
| Smoker share | 0.225 | 0.118 | 0.174 | 0.407 | 0.512 | 0.589 |

<img src="../reports/figures/01_data_profile.png" width="720" alt="Charges distribution and smoker share in the reference and batches">

As the smoker share grows, the median charge grows with it: from about $9.5k in the reference to about $21k in batch 5.
This is the drift that monitoring has to catch.

The reference precedes the batches in time. Otherwise the model would "see the future", and its validation score
would be too optimistic.

## Data quality

The checks run in three layers:

1. **Type contract.** Column order and types are defined in `config.yaml`. Values are cast with `try_cast`,
   and a value that does not fit its type is reported as a type error.
2. **DQX rules.** [Databricks Labs DQX](https://github.com/databrickslabs/dqx) profiles `silver_reference` and generates
   `is_not_null`, `is_in_range` and `is_in_list` rules. Numeric ranges are widened by 0.5 of the observed range,
   so normal variation is not treated as an error. The rules are stored in `pipeline/data/dq_checks.yml`,
   which means every change is visible in Git history.
3. **Delta `CHECK` constraints** on silver tables: age 18-100, BMI 10-70, children 0-10, `charges >= 0`.

A bad **row** goes to `silver_quarantine`, and the rest of the batch continues.
The whole **batch** is quarantined when columns are missing, values do not match the type contract,
or more than 5 % of rows are invalid.

<img src="images/quarantine_status.png" width="760" alt="Batch status of the two test batches">

Two corrupted test batches show both levels:
- **Batch 6** has age written as `"61.0"` in 156 rows, so the whole batch is quarantined.
- **Batch 7** has two rows with BMI = 250. Only those 2 rows are quarantined, and 159 rows reach silver.

<img src="images/quarantine_rows.png" width="760" alt="Quarantined rows with DQX reasons">

Each quarantined row keeps the raw record and the rule it broke, so it can be fixed and loaded again.

Validation also guards training. When the reference lost its `age` column, `validate_reference` failed after
3 attempts and every downstream task was marked *Upstream failed*.

<img src="images/failed_validation.png" width="760" alt="Training job stopped by failed validation">

Retrying a data error does not help, because the data stays the same. Retries are meant for transient failures
such as a network error.

## Training job

`training-v4` picks the best model and puts it into the registry. It validates the reference data,
splits it, trains all candidates in parallel and registers the best one.

<img src="images/training_run.png" width="760" alt="Training job run with parallel candidate training">

The ML code lives in `src/` (`ml.py`, `quality.py`, `monitoring.py`) and does not depend on Databricks.
The tasks only call these functions.

### Candidates

The reference is split into 400 training rows and 134 validation rows. The variant defines two model families:

- **Ridge** is a linear regression with a penalty on large coefficients. `alpha` sets the strength of the penalty:
  a larger `alpha` gives a simpler, more cautious model. It is fast and easy to explain, but by itself it sees
  only linear effects.
- **Random Forest** is an ensemble of decision trees, each trained on a random part of the data, with their
  predictions averaged. It finds non-linear effects and interactions by itself, but it is slower and harder to explain.
  The grid varies the number of trees (`n_estimators`) and their depth (`max_depth`).

Both are wrapped in the same scikit-learn pipeline with the Lab 2 feature engineering, imputation, scaling and
one-hot encoding. Whether a family predicts the log of charges, which evens out the skewed target,
is set per family in `config.yaml` (`log_target`).

With their hyperparameter grids, this gives 7 candidates:

| Family | Hyperparameters | Validation MAE, $ |
|---|---|---|
| Ridge | 3 values of `alpha` | 1 902 (best, `alpha = 0.1`), 1 927, 2 315 |
| Random Forest | 4 combinations of `n_estimators` and `max_depth` | 1 955, 1 986, 1 987, 2 014 |
| Baseline (median for everyone) | – | 9 579 |

<img src="../reports/figures/02_grid_search.png" width="640" alt="Validation MAE of all candidates against the baseline">

The candidates train 4 at a time: 1 min 19 s instead of about 4 min sequentially.

The same runs in MLflow: one parent run with a nested run per candidate.

<img src="images/mlflow_candidates.png" width="760" alt="Seven candidate runs nested under one parent run in MLflow">

Ridge wins and is also faster: 0.02-0.18 s per fit against 0.7-1.1 s for Random Forest.
A linear model is enough here because the main non-linear effect, smoking combined with obesity,
is already encoded as features (`smoker_bmi`, `smoker_obese`) from the feature engineering of Lab 2.

### Quality gate

A model is registered only if its skill score is at least 0.3 and, when a champion exists,
it beats the champion by a margin of 1 %. Skill shows how much of the baseline error the model removes:
`skill = 1 - 1902 / 9579 = 0.801`, so the best model removes 80 % of it.

MLflow records happen after all iterations finish. Only then is the best candidate known,
so one model is stored instead of seven, and a failed iteration leaves no partial record.

## Model registry

<img src="images/model_registry.png" width="760" alt="Model versions with aliases in Unity Catalog">

| Alias | Meaning |
|---|---|
| `@champion` | the model that inference uses |
| `@challenger` | a retrained candidate waiting for a human decision |
| `@baseline` | a fixed reference point used to reset the simulation |

Inference always loads `models:/...@champion`. Replacing a model means moving the alias: the code does not change,
old versions stay in the registry, and rollback is instant.

## Reproducibility

Any model can be trained again with the same result. Five things are recorded:

| What | How |
|---|---|
| Code | Git, one commit per change |
| Data | Delta table version (`VERSION AS OF`) and SHA-256 hash of the training data, logged to MLflow |
| Hyperparameters | logged to MLflow for every candidate |
| Randomness | `seed = 4` |
| Environment | pinned library versions in `pipeline/requirements.txt` |

Retraining on the same table version gives the same validation MAE: **1 901.57**.
