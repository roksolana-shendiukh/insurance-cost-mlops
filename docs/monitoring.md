# Monitoring

How the pipeline checks that the data and the model are still fine, and what is missing for production.
Back to the [main README](../README.md).

## Why monitoring

A model is trained on the past, while the world keeps changing. A model that was good a year ago may describe
a different world today. Monitoring closes the ML life cycle: it detects the change and triggers retraining.

Two things can change:

| Change | Meaning | In this project |
|---|---|---|
| **Data drift** | the distribution of features changes | yes |
| **Prior shift** | the share of groups changes, the dependence of the target on features stays the same | yes, the smoker share grows |
| **Concept drift** | the dependence itself changes, for example new prices for the same client | not simulated |

## Metrics

| Metric | Question | Threshold |
|---|---|---|
| **PSI** per feature | Has the **data** changed compared with the reference? | max PSI > 0.2 |
| **Degradation** | Has the **model** got worse? | > 10 % |
| **Row count change** vs the previous batch | Did the volume jump? | logged |

**PSI** (Population Stability Index) compares the share of values in each bin of the reference (e) and
of the batch (a): PSI = Σ (a − e) · ln(a / e), with 10 bins. Below 0.1 means no change, 0.1-0.2 a moderate change,
above 0.2 significant drift.

**Degradation** = (batch MAE − validation MAE) / validation MAE. It needs true labels, so in real life it comes
with a delay: the actual cost is known only after the client's claims.

An alert is raised when PSI or degradation crosses its threshold.

## Results without retraining

The system was reset to day 0, and all 5 batches were processed by the first champion, with no retraining.
This shows the pure effect of drift on an unchanged model and gives a baseline for the
[retraining experiment](retraining-and-release.md).

| Batch | MAE, $ | Degradation | Max PSI (feature) | Alert reason |
|---|---|---|---|---|
| 1 | 2 720 | 43.1 % | 0.10 (bmi) | degradation |
| 2 | 2 289 | 20.4 % | 0.04 (bmi) | degradation |
| 3 | 2 675 | 40.7 % | 0.16 (smoker) | degradation |
| 4 | 2 051 | 7.9 % | 0.37 (smoker) | PSI |
| 5 | 2 981 | 56.8 % | 0.58 (smoker) | PSI and degradation |

<img src="../reports/figures/06_monitoring.png" width="680" alt="Champion MAE, max PSI and degradation per batch">

- **Drift was caught as forecast.** PSI of `smoker` grows 0.16, 0.37, 0.58 and first crosses 0.2 on batch 4.
- **Batches 1-3 are false alarms.** There is no drift yet, but degradation is 20-43 %.
  The reference MAE comes from only 134 validation rows and is optimistic, so a 10 % threshold is too strict for such samples.
- **Batch 4 has drift without degradation:** PSI 0.37, degradation only 7.9 %.
  Drift does not always mean a worse model, so PSI and degradation have to be read together.
- **Batch 5 has both,** and this is where retraining is really needed.
- **No batch was quarantined:** the drift changes the distribution, not the schema or value ranges.

Each batch gets a short report in MLflow:

<img src="images/monitoring_report.png" width="560" alt="Monitoring report of batch 5 in MLflow">

## What is monitored

Data observability usually looks at five dimensions. Four of them are covered:

| Dimension | What is tracked |
|---|---|
| Freshness | not alerted yet, see the roadmap below |
| Volume | rows per batch, change vs the previous batch, row reconciliation |
| Schema | missing columns, type errors against the contract, rescued data from Auto Loader |
| Distribution | DQX rules, PSI per feature, degradation of the champion |
| Lineage | `job_run_id` in every record, `_source_file` and `_ingested_at` in bronze |

## Alerts

There are two kinds of alerts, and they answer different questions.

| Alert | When | Where it goes |
|---|---|---|
| Monitoring alert | max PSI > 0.2 or degradation > 10 % | `ops_monitoring_metrics` and MLflow; triggers retraining |
| Job notification | the job fails or runs longer than its limit (inference 10 min, training 15 min, promote 5 min) | email |

The email address and duration limits are bundle variables in `pipeline/databricks.yml`, not values in job code.

<img src="images/job_notifications.png" width="560" alt="Failure notification and duration limit of the inference job">

Alerts have a cost. Too many false alarms lead to **alert fatigue**: people stop reacting, and a real problem
gets missed. Batches 1-3 above are exactly this risk, which is why the roadmap starts with a better reference.

## Roadmap

- **Better reference.** Measure the reference MAE on more data and refresh it after an approved model replacement.
- **SQL alerts** on freshness (no new batch for N hours), drift and quarantine share, built on the `ops_*` tables,
  so monitoring alerts reach people.
- **Two dashboards:** an internal one for the team (status, quarantine, PSI, duration) and a client one based only on `gold_predictions`.
- **Anomaly detection** with Data Quality Monitoring in Unity Catalog, once enough history is collected.
- **SLO and runbook:** a target processing time per batch and a step-by-step guide for every alert type.
