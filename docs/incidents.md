# Incident analysis

Four incidents met while building and running the pipeline. Each is described in the same way:
what happened, why, what the pipeline did and what to change.
Back to the [main README](../README.md).

## Incident 1 – chaos run failed after exhausted retries

| Field | Value |
|---|---|
| Run | `chaos-v4`, run `304941792629934` |
| Time, state | 18.12.2026 12:22:27, **Failed** after 195 s |
| Task | `step3` (also `step1`) |
| Numbers | `fail_rate = 0.9`, `max_retries = 2`, pause 5 s; `step1` failed twice and succeeded on attempt 3, `step3` failed all 3 attempts |
| Cause | each attempt fails with probability 0.9, so a task succeeds within 3 attempts with probability 1 - 0.9³ = 0.271, and the whole 3-step run only with 0.271³ ≈ 0.02 |
| What the pipeline did | Lakeflow retried every failed task twice with a 5 s pause, kept the successful `step1` and `step2`, and marked the run Failed when `step3` ran out of retries |
| What to change | exponential backoff with jitter instead of a fixed pause ([E3](retraining-and-release.md#experiment-e3-retry-backoff)) and **Repair run** to rerun only the failed task; an email on failure is now configured for all jobs |

## Incident 2 – data drift alert on batch 4

| Field | Value |
|---|---|
| Run | `inference-v4`, run `347721419694520` (scheduled), MLflow run `batch-4` |
| Time, state | 18.12.2026 13:22:00, Succeeded in 49 s, **alert = 1** |
| Task | `process_batch` (`monitor_batch` in `src/inference.py`) |
| Numbers | PSI of `smoker` = **0.369** > 0.2 (other features ≤ 0.106); MAE 2 051, degradation 7.9 % < 10 % |
| Cause | injected prior shift: smoker share 0.512 in batch 4 against 0.225 in the reference |
| What the pipeline did | wrote predictions to `gold_predictions`, the alert and metrics to `ops_monitoring_metrics` and MLflow (`report.md`), and the batch status to `ops_batch_status`; no retraining, because automatic retraining was off in this run |
| What to change | retrain on alert ([done](retraining-and-release.md)), a SQL alert on drift over `ops_monitoring_metrics`, and a degradation reference measured on a larger sample: batches 1-3 raised false alarms (20-43 % degradation without drift) |

## Incident 3 – challenger rejected by a human

| Field | Value |
|---|---|
| Runs | `inference-v4` run `1095853568698770` → `training-v4` run `871417668822218` (`upto_batch = 1`) → `promote-v4` run `236191354996406` |
| Time, state | 19.12.2026 10:01:31 - 10:08:55, all Succeeded, decision **rejected** |
| Task | `select_and_register` (challenger), `promote` (decision) |
| Numbers | challenger v5 MAE **2 646.97** against champion v1 **2 720.43** (2.7 % gain on 161 rows), skill 0.637 ≥ 0.3, max PSI 0.10 |
| Cause | the alert on batch 1 came from degradation (43.1 %) against an optimistic reference MAE, not from drift; the gain was within noise |
| What the pipeline did | the alert triggered `training-v4`, the candidate passed the gate and was registered as `@challenger` without touching `@champion`; after the rejection the alias was removed and the decision and comment were saved as tags |
| What to change | retrain only on drift, or on degradation over two batches in a row, and require a gain larger than the batch noise (for example, a bootstrap interval) before asking a human |

## Incident 4 – batch quarantined because of a type mismatch

| Field | Value |
|---|---|
| Run | `inference-v4`, run `1047295465651579` |
| Time, state | 20.12.2026, batch status **quarantined** |
| Task | `process_batch` (`check_batch` in `src/quality.py`) |
| Numbers | 161 rows, 156 with a type error in `age`, all 161 invalid (100 % > 5 %), 0 rows written to silver |
| Cause | the source wrote age as a decimal number (`"61.0"`), while the data contract requires an integer |
| What the pipeline did | sent the whole batch to `silver_quarantine` with raw records and reasons, did not call the model, and reconciliation 161 = 0 + 161 passed |
| What to change | a SQL alert on a quarantined batch, an agreed format with the data source, and optionally converting `"61.0"` to `61` when the fractional part is zero |

## Conclusions

- **Scheduling.** The inference job processed all 5 batches on a 2-minute schedule without a human,
  and `max_concurrent_runs: 1` skipped 2 overlapping runs instead of running them in parallel.
- **Data quality.** No broken row reached the model: a batch with a wrong age type went to quarantine as a whole,
  2 rows with an impossible BMI were rejected one by one, and row reconciliation held for every batch.
- **Retries and cache.** Retries raised the success rate from 0.75 to 1.0, in line with the theory,
  and the cache made repeated training 6.2 times faster.
- **Monitoring.** PSI found the smoker drift exactly when forecast, on batch 4 (0.37) and batch 5 (0.58),
  but degradation raised false alarms on batches 1-3.
- **Retraining.** With human approval the champion changed once, which reduced the mean MAE on batches 4-5 by 5.8 %.
- **Main weakness:** the monitoring reference. It should be measured on more data and refreshed after an approved replacement.
