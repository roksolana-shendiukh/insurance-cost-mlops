# Retraining and release

How the pipeline retrains the model after an alert and why a human approves the replacement.
Back to the [main README](../README.md).

## How retraining works

1. **Trigger.** When monitoring raises an alert, the inference job starts the training job (`run_job_task`).
   Training uses the reference plus all batches up to the current one, and only rows that passed the quality checks.
2. **Gate.** The new model has to pass the [quality gate](data-and-training.md#quality-gate):
   skill at least 0.3 and a gain of more than 1 % over the champion.
3. **Challenger.** A model that passes is registered with alias `@challenger`. The champion does not change.
4. **Human decision.** A person runs the `promote-v4` job with the version, approve or reject, and a comment.
   Approve moves `@champion` to the challenger. Reject keeps the current champion.
5. **Audit trail.** The decision and the comment are saved as tags on the model version and on the training run.

If nobody decides before the next retraining, the old challenger is marked `timeout` and the champion stays.
This is the analogue of a paused Prefect flow that times out.

**Why a human?** Automation can replace a good model because of a random gain. A person sees the context:
whether there is real drift, and whether the gain is larger than the noise.

## Results

The system was reset to day 0, and the inference job processed 5 batches with automatic retraining.
Each challenger got a decision before the next batch.

| Batch | Champion | Challenger MAE, $ | Champion MAE, $ | Decision | Reason |
|---|---|---|---|---|---|
| 1 | v1 | 2 647 | 2 720 | rejected (v5) | 2.7 % gain on 161 rows is within noise; no drift (PSI 0.10) |
| 2 | v1 | 2 324 | 2 289 | gate failed | the challenger is worse |
| 3 | v1 | 2 536 | 2 675 | **approved (v6)** | 5.2 % gain on 209 rows; drift has started (smoker share 0.41) |
| 4 | v6 | 1 880 | 1 885 | gate failed | 0.3 % gain < 1 % margin |
| 5 | v6 | 2 838 | 2 855 | gate failed | 0.6 % gain < 1 % margin |

<img src="../reports/figures/07_retrain_effect.png" width="680" alt="Champion MAE with and without retraining">

- **Effect.** After the replacement, the mean MAE on batches 4-5 is 2 370 against 2 516 without retraining: **−5.8 %**.
- **One replacement**, as forecast (0-1). The gate and the margin blocked 3 of 5 retrained models,
  and a human rejected one more.
- **Alerts did not stop after the replacement.** PSI is computed against the old reference, so the smoker drift
  is still reported. Retraining updates the model, but not the monitoring reference.
- **Reproducibility.** The test and the demo retraining on batch 3 gave the same data version hash
  and the same MAE of 2 535.76.

Retraining does not help, or even hurts, when the alert is false (batch 1), when there is too little new data
for a real gain, or when the new data is broken. The last case is why only validated rows are used for training.

## Release strategy

The pipeline uses **champion/challenger with human approval**: the challenger is evaluated on labelled data,
compared with the champion, and after approval replaces it at once by moving the alias.

Other strategies and when they fit:

| Strategy | How it works | When to use |
|---|---|---|
| **Champion/challenger** (this project) | the challenger is compared offline, then replaces the champion completely | batch inference, low traffic, a human in the loop |
| **Shadow** | the new model runs in parallel on live data, but its predictions are only logged, not served | to test a model on real data with zero risk for clients |
| **Canary** | the new model serves a small share of requests, then more if it behaves well | online serving with enough traffic |
| **A/B test** | traffic is split between models, and a business metric decides | when the offline metric does not reflect the business effect |
| **Blue-green** | two environments, traffic switches from one to the other at once | instant switch and instant rollback of the whole service |

Shadow is the natural next step here: the challenger would also score every batch, and its predictions
would be compared with the champion on real data before a human decides.

## Experiment E3: retry backoff

A source is down for the first 5 s, and 20 clients try to reach it at the same time.
Two retry policies are compared, both implemented by `run_with_retries`:
- a **fixed** 1 s pause;
- **exponential backoff** starting at 1 s with **jitter** 0.5: the pause doubles every time and is shifted at random.

| Policy | Mean attempts | Mean duration, s | Max duration, s | Calls to the source |
|---|---|---|---|---|
| fixed 1 s | 6.0 | 5.0 | 5.0 | 120 |
| exponential(1) + jitter 0.5 | 4.1 | 8.1 | 15.8 | 82 |

<img src="../reports/figures/08_experiment.png" width="900" alt="Attempts, duration and load on the source for both retry policies">

- **Fixed pause** is faster, because it catches the recovery at once. But all 20 clients hit the source
  at the same moment every second. This **thundering herd** can bring a recovering source down again.
- **Backoff with jitter** makes 32 % fewer calls and spreads them in time. The price is longer waiting:
  3.1 s more on average, with a tail of up to 16 s.

With many clients, backoff with jitter is the better choice: it is a little slower, but it does not
overload the source when it comes back.
