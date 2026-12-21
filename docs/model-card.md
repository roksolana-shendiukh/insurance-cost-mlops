# Model card: insurance charges regression

A short passport of the model, following [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (Mitchell et al., 2019).
Back to the [main README](../README.md).

## Model details

| | |
|---|---|
| Type | Ridge regression (`alpha = 0.1`) in a scikit-learn pipeline |
| Features | `age`, `sex`, `bmi`, `children`, `smoker`, `region`, plus engineered `smoker_bmi`, `is_obese`, `smoker_obese` |
| Output | predicted annual medical charges, $ |
| Registry | Unity Catalog model, alias `@champion`; the first version also has alias `@baseline` |
| Selection | best of 7 candidates (Ridge, Random Forest) by validation MAE, see [data and training](data-and-training.md#candidates) |

## Intended use

- **Intended:** a learning and portfolio project that shows an MLOps pipeline: batch scoring of groups of clients,
  monitoring and retraining.
- **Not intended:** real pricing, underwriting or any decision about a specific person.

## Data

- **Source:** the public [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) from Kaggle,
  1 337 rows after removing one duplicate.
- **Training:** the reference part, 534 rows (400 for training, 134 for validation).
- **Serving:** 5 batches with an injected prior shift (more smokers from batch 3).

## Metrics

| Metric | Value |
|---|---|
| Validation MAE | $1 902 |
| Baseline MAE (median for everyone) | $9 579 |
| Skill score (1 − MAE / baseline MAE) | 0.801 |
| MAE on batches without retraining | $2 051 - $2 981 |

## Limitations

- **Small data.** 134 validation rows give an optimistic reference MAE, which caused false degradation alarms.
- **One market.** The data covers US regions only, and the model should not be applied elsewhere.
- **Strong dependence on smoking and BMI.** A shift in these groups changes the error a lot, as batches 3-5 show.
- **No explanations.** Predictions are not explained per client yet (for example, with SHAP).

## Ethical considerations

- `sex` and `region` are used as features. Pricing based on them can be discriminatory,
  and a fairness check (for example, with Fairlearn) has not been done yet.
- Under the EU AI Act, risk assessment and pricing for life and health insurance is a **high-risk** use.
  Such a system would need risk management, data governance, documentation, human oversight
  and logging before production use.
- What already supports responsible use: a human approves every model replacement, every decision is logged
  with a comment, and every prediction can be traced to the job run and the model version.
