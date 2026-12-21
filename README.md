# Insurance Cost MLOps

A production-style MLOps pipeline on Databricks: from raw CSV files to a model that is validated, served on a schedule,
monitored for drift and retrained with human approval.

<img src="docs/images/architecture.png" width="900" alt="Path of a batch from a CSV file to predictions and monitoring">

The model predicts annual medical insurance charges ([Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance), regression, metric MAE).
The model itself is simple on purpose: the focus of the project is everything around it.

## At a glance

| | |
|---|---|
| Best model | Ridge, validation MAE **$1 902**, skill score **0.80** against a median baseline |
| Drift detection | PSI caught the injected smoker drift on batch 4 (**0.37** > 0.2), exactly as forecast |
| Retraining | one approved replacement, **−5.8 %** MAE on the following batches |
| Reliability | 2 retries raised the success rate of a flaky flow from **75 %** to **100 %** |
| Data quality | no broken row reached the model; bad rows and batches went to quarantine |
| Reproducibility | retraining on the same data version gives the same MAE, **1 901.57** |

## MLOps capabilities

MLOps combines machine learning, DevOps and data engineering to deliver not only code, but also data and models
that keep changing. The table follows the goals of MLOps and shows how each one is met here.

| Goal | What it means | How it is done here |
|---|---|---|
| **Reproducibility** | any model can be trained again with the same result | code in Git, Delta table version and data hash logged to MLflow, parameters in MLflow, `seed = 4`, pinned libraries |
| **Automation** | training, checks and deployment run without manual steps | scheduled inference, retraining triggered by alerts, parallel candidate search, infrastructure as code (Asset Bundle) |
| **Reliability** | failures are detected, contained and recovered | retries for transient errors, quarantine for bad data, row reconciliation, email on failure and on long runs, instant rollback by alias |
| **Manageability** | who trained which model, when and on which data | model registry with `@champion` / `@challenger` / `@baseline`, `job_run_id` in every record, decision and comment tags on every version |
| **Responsibility** | explainability, fairness, compliance | a human approves every replacement, a [model card](docs/model-card.md); explainability and fairness checks are on the [roadmap](#roadmap) |
| **Speed** | from idea to production in days | one config file for all parameters, a change of a threshold is one line |

## ML life cycle

The life cycle of an ML system is closed: monitoring leads back to data and training, because the world changes.

| Stage | Implementation | Details |
|---|---|---|
| 1. Data | Auto Loader, medallion layers, type contract, DQX rules, quarantine | [Data and training](docs/data-and-training.md) |
| 2. Experiments | MLflow: one parent run, a nested run per candidate | [Data and training](docs/data-and-training.md#candidates) |
| 3. Training | `training-v4` job, 7 candidates trained 4 at a time | [Data and training](docs/data-and-training.md#training-job) |
| 4. Validation | quality gate: skill ≥ 0.3 and a 1 % gain over the champion | [Data and training](docs/data-and-training.md#quality-gate) |
| 5. Deployment | scheduled batch inference, model loaded by `@champion` | [Batch inference](docs/inference.md) |
| 6. Monitoring | PSI, degradation, volume, alerts → retraining | [Monitoring](docs/monitoring.md), [Retraining and release](docs/retraining-and-release.md) |

## MLOps maturity

By the Google classification, MLOps maturity has three levels:

| Level | Description | Here |
|---|---|---|
| 0 – manual process | notebooks, a model passed as a file, rare releases, no monitoring | left behind |
| **1 – pipeline automation** | automated training pipeline, continuous training on new data, model registry, validation, monitoring | **this project** |
| 2 – CI/CD of pipelines | the pipeline itself is tested and deployed automatically, frequent releases, full observability | next step |

To reach level 2, the pipeline needs CI/CD: tests and `databricks bundle validate` on every pull request,
and automatic deployment to `prod` after merge.

## Stack

| Concern | Tool | Prefect equivalent |
|---|---|---|
| Orchestration | Lakeflow Jobs | flows and tasks |
| Parallel training | For each task | `task.map()` |
| Retries | `max_retries`, own exponential backoff | `retries`, `retry_delay_seconds` |
| Cache | own key from data content, parameters and code | `INPUTS + TASK_SOURCE` |
| Human approval | `promote-v4` job with parameters | `pause_flow_run` |
| Storage | Delta tables and volumes in Unity Catalog | – |
| Data quality | Databricks Labs DQX | – |
| Tracking and registry | MLflow with Unity Catalog | MLflow |
| Infrastructure as code | Databricks Asset Bundles | deployments |

## Documentation

| Document | Content |
|---|---|
| [Data and training](docs/data-and-training.md) | medallion layers, data quality and quarantine, candidate search, quality gate, registry, reproducibility |
| [Reliability](docs/reliability.md) | forecast, retries, cache, parallelism |
| [Batch inference](docs/inference.md) | path of a batch, scheduling, reconciliation, idempotency |
| [Monitoring](docs/monitoring.md) | drift types, PSI, degradation, alerts, what is monitored |
| [Retraining and release](docs/retraining-and-release.md) | retraining with human approval, release strategies, retry backoff experiment |
| [Incidents](docs/incidents.md) | four incidents: what happened, why and what to change |
| [Model card](docs/model-card.md) | intended use, data, metrics, limitations, ethical considerations |
