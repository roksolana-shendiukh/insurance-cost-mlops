import numpy as np
import pandas as pd

HIGHER_IS_BETTER = {"r2"}


def psi(ref, cur, bins: int = 10) -> float:
    """Population Stability Index for a numeric or categorical feature."""
    ref, cur = pd.Series(ref), pd.Series(cur)
    if pd.api.types.is_numeric_dtype(ref) and ref.nunique() > bins:
        edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = pd.cut(ref, edges).value_counts(normalize=True, sort=False)
        a = pd.cut(cur, edges).value_counts(normalize=True, sort=False)
    else:
        e = ref.astype(str).value_counts(normalize=True)
        a = cur.astype(str).value_counts(normalize=True)
        e, a = e.align(a, fill_value=0)
    e, a = np.clip(e.values, 1e-4, None), np.clip(a.values, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def degradation(current: float, reference: float, metric: str) -> float:
    """Relative worsening of the metric: > 0 means the model became worse."""
    d = (reference - current) if metric in HIGHER_IS_BETTER else (current - reference)
    return d / (abs(reference) + 1e-12)
