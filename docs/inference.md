# Batch inference

How the model serves new data every day.
Back to the [main README](../README.md). Monitoring of the results is described in [monitoring.md](monitoring.md).

## Path of a batch

<img src="images/architecture.png" width="900" alt="Path of a batch from a CSV file to predictions and monitoring">

The `inference-v4` job runs every 2 minutes, which stands for one day. Each run processes one batch:

1. **Ingest.** Auto Loader moves new files from the landing folder to `bronze_insurance_batches`.
2. **Pick the batch.** The next batch is the smallest `batch_id` in bronze without a row in `ops_batch_status`.
   The pipeline state comes from the data itself, so there is no separate state file.
3. **Check quality.** The type contract and DQX rules split the rows: valid rows go to `silver_batches`,
   invalid rows go to `silver_quarantine` (see [data quality](data-and-training.md#data-quality)).
4. **Reconcile.** Bronze rows must equal silver rows plus quarantined rows. Otherwise the task fails,
   so no row can disappear unnoticed.
5. **Predict.** The model is loaded by alias `@champion` and writes predictions to `gold_predictions`.
6. **Monitor.** Metrics go to `ops_monitoring_metrics`, the batch status to `ops_batch_status`,
   and a run with a markdown report to the MLflow `monitoring` experiment.

Every ops, gold and quarantine record carries `job_run_id`, so any prediction can be traced back to the job run that created it.

`gold_predictions` holds only client-facing data: features, prediction, `batch_id` and `predicted_at`.
Statuses and metrics live in separate `ops_*` tables, so internal data never reaches the client.

## Batch or online inference

This pipeline uses **batch** inference: predictions for a group of records on a schedule.
**Online** inference answers each request immediately through an API and needs model serving,
low latency and safe releases. Batch inference fits this case, because insurance prices are recalculated
for groups of clients, not in real time.

## Scheduling

- `max_concurrent_runs: 1` prevents two runs from processing batches at the same time.
  Two scheduled runs that overlapped with a manual run were marked *Skipped*.
- A manual run with `batch_id = 5` reprocesses a chosen batch, the analogue of a custom run in Prefect.
- The schedule is paused in the bundle and enabled only for demos, to save serverless quota.
  In production it would be a daily cron, and only one line of the bundle would change.

## Idempotency

Rerunning a batch does not create duplicates in silver and gold: rows of that `batch_id` are overwritten
(`replaceWhere`), and the status is updated with `MERGE`.
The exception is `ops_monitoring_metrics`, which is appended. A rerun adds a second row for the batch,
so this table should also switch to `MERGE` by `batch_id`.

## Bad data is not a job failure

When a batch is quarantined, the job still ends as *Succeeded*: a bad file is an expected situation
that the pipeline handles by itself. *Failed* is reserved for real faults, such as a reconciliation mismatch,
so an email is not sent for every bad file.
