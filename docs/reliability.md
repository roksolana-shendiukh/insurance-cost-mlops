# Reliability: forecast, retries, cache and parallelism

How the pipeline survives transient failures, avoids repeated work and uses parallelism.
Back to the [main README](../README.md).

## Forecast

The forecast below was committed **before** the experiments
([commit `0dfc46e`](https://github.com/roksolana-shendiukh/insurance-cost-mlops/commit/0dfc46e)), so it was not adjusted to the results.
The text is unchanged.

> Written before the experiments of steps 6-8 (FAIL_RATE = 0.1, K = 3 tasks).
>
> **1. Retries.** P(success) = (1 - p^(r+1))^K, E[attempts] = K * (1 + p + ... + p^r):
>
> | Retries r | P(success) | E[attempts] |
> |---|---|---|
> | 0 | 0.729 | 3.00 |
> | 1 | 0.970 | 3.30 |
> | 2 | 0.997 | 3.33 |
> | 3 | 0.9997 | 3.33 |
>
> **2. Caching.** A repeated run with cached training is expected to be 2-3 times faster. Fitting takes
> only 0.02-1.78 s per candidate, so the remaining overhead (reading data, hashing inputs, loading cached
> models) keeps the speedup far from infinite.
>
> **3. Drift.** PSI of `smoker` per batch is about 0.08, 0.02, 0.16, 0.37 and 0.62; numeric features
> without drift give noise of about 0.07. Max PSI is expected to exceed 0.2 first on batch 4 because of
> `smoker` (batch 3 is close to the threshold).
>
> **4. Degradation.** Validation MAE of the champion is 1902. Smokers have higher charges and larger
> absolute errors, so MAE is expected to exceed the 10% degradation threshold from batch 3.
>
> **5. Retraining.** The drift is a prior shift: the share of smokers grows, but the dependence of charges
> on features does not change. The champion is expected to change 0-1 times, and retraining should
> improve MAE by only a few percent: the growth of MAE comes from more expensive clients, not from
> model error.

### Forecast vs result

| What | Forecast | Result | Match |
|---|---|---|---|
| Success rate, r = 0 / r = 2 | 0.729 / 0.997 | 0.75 / 1.00 | yes |
| Cache speedup | 2-3x | 6.2x | no |
| PSI of `smoker` | 0.08 / 0.02 / 0.16 / 0.37 / 0.62 | 0.08 / 0.02 / 0.16 / 0.37 / 0.58 | yes |
| First drift alert | batch 4 | batch 4 | yes |
| Degradation above 10 % | from batch 3 | from batch 1 | no |
| Champion replacements | 0-1 | 1 | yes |

Two misses, both explained:
- **Cache.** The overhead turned out smaller than expected, about 0.6 s, so the speedup is larger.
- **Degradation.** The reference MAE was measured on only 134 validation rows and is optimistic,
  so even batches without drift show 20-43 % higher error.

## Retries

### Chaos experiment

A flow of K = 3 steps, each failing with probability 0.1 to imitate an unavailable source.
For every number of retries r = 0..3 the flow ran 20 times.
Retries are done by `run_with_retries` in `src/reliability.py`: it retries only transient errors (`ConnectionError`)
and passes data errors through at once, because retrying them cannot help.
The random generator is seeded with the variant number, so the experiment is reproducible.

| Retries r | Success rate | Theory | Mean attempts | Mean duration, s |
|---|---|---|---|---|
| 0 | 0.75 | 0.729 | 2.75 | 0.125 |
| 1 | 0.90 | 0.970 | 3.25 | 0.21 |
| 2 | 1.00 | 0.997 | 3.45 | 0.24 |
| 3 | 1.00 | 0.9997 | 3.40 | 0.23 |

<img src="../reports/figures/03_retries.png" width="680" alt="Success rate and duration by number of retries">

- Without retries a quarter of runs fail; two retries make all 20 runs succeed.
- The price is time: the duration grows from 0.125 to 0.23 s because of the pause before each retry.
- The theory lies inside the 95 % confidence intervals of the experiment: 0.75 ± 0.19 for r = 0 and 0.90 ± 0.13 for r = 1.
- With r = 0 the mean is 2.75 attempts, not 3: the flow stops at the first failed step.

### Built-in retries in Lakeflow Jobs

The `chaos-v4` job has three steps with `max_retries: 2` and a fixed 5 s pause:
- with `fail_rate = 0.5`, step 3 failed once and succeeded on the second attempt, and the run succeeded;
- with `fail_rate = 0.9`, step 3 used all 3 attempts and the run failed. The whole run succeeds with only
  about 2 % probability: (1 - 0.9³)³ ≈ 0.02.

Lakeflow Jobs supports only a fixed pause, so exponential backoff is implemented in `run_with_retries`
and compared with the fixed pause in [experiment E3](retraining-and-release.md#experiment-e3-retry-backoff).

## Cache

Lakeflow Jobs has no task cache, so the pipeline has its own. The cache key is a SHA-256 hash of:
- the content of the training and validation data;
- the model family and its parameters;
- the source code of the training functions.

This is the analogue of the `INPUTS + TASK_SOURCE` cache policy in Prefect. Trained models are stored in
the Unity Catalog volume, one file per key.

The key is built from the data **content**, not from the table name. A table keeps its name when it changes,
so a key built from the name could return a stale model.

| Run | Duration, s | From cache |
|---|---|---|
| cold (cache cleared) | 3.80 | 0 / 7 |
| repeated | 0.81 | 7 / 7 |
| repeated again | 0.61 | 7 / 7 |
| different data split | 3.60 | 0 / 7 |

<img src="../reports/figures/04_cache.png" width="620" alt="Training duration with and without cache">

- A cached run is 6.2 times faster, but not instant. Reading data, hashing it and loading 7 models are not cached,
  because they are needed to find out whether a result exists.
- A different data split gives different keys, so all 7 candidates train again and no stale result is returned.
- For large tables, hashing the data becomes expensive. The Delta table version is a cheaper key:
  any change creates a new version, and reading the version number needs no scan.

## Parallelism

<img src="../reports/figures/05_gantt.png" width="720" alt="Gantt chart of the training job run">

Overlapping bars on the Gantt chart show that candidate iterations ran at the same time, up to 4 at once
(`concurrency: 4`, the analogue of `max_workers=4` in Prefect).
Seven candidates took 1 min 19 s instead of about 4 min sequentially.
Most of each bar is serverless start-up time, not training.
