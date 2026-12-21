import itertools
import time

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import ENGINEERED_BINARY, ENGINEERED_NUMERIC, add_features, feature_names_out

ESTIMATORS = {
    "ridge": lambda seed, **p: Ridge(**p),
    "rf": lambda seed, **p: RandomForestRegressor(random_state=seed, n_jobs=-1, **p),
}
HIGHER_IS_BETTER = {"r2"}


def split_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[target]), df[target]


def build_pipeline(family: str, params: dict, cfg: dict) -> Pipeline:
    """Feature engineering, preprocessing and the model of the given family."""
    feat = cfg["features"]
    features = FunctionTransformer(
        add_features,
        kw_args={"obesity_threshold": feat["obesity_threshold"]},
        feature_names_out=feature_names_out,
    )
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]),
         feat["numeric"] + ENGINEERED_NUMERIC),
        ("bin", SimpleImputer(strategy="most_frequent"), ENGINEERED_BINARY),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                                   sparse_output=False))]),
         feat["categorical"]),
    ])

    model = ESTIMATORS[family](cfg["project"]["seed"], **params)
    if cfg["training"]["models"][family]["log_target"]:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)

    return Pipeline([("features", features), ("prep", preprocessor), ("model", model)])


def make_grid(cfg: dict) -> list[dict]:
    """All combinations of hyperparameters for every model family in the config."""
    grid = []
    for family, spec in cfg["training"]["models"].items():
        space = spec["params"]
        for values in itertools.product(*space.values()):
            grid.append({"family": family, "params": dict(zip(space, values))})
    return grid


def train_candidate(family: str, params: dict, train: pd.DataFrame, valid: pd.DataFrame,
                    cfg: dict) -> dict:
    """Fit one candidate on train and score it on valid."""
    target, metric = cfg["data"]["target"], cfg["training"]["metric"]
    X_train, y_train = split_xy(train, target)
    X_valid, y_valid = split_xy(valid, target)

    start = time.perf_counter()
    model = build_pipeline(family, params, cfg).fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    return {"family": family, "params": params, "model": model,
            "score": score(model, X_valid, y_valid, metric), "fit_seconds": fit_seconds}


def dummy_model() -> DummyRegressor:
    """Naive baseline: always predicts the median of the training target."""
    return DummyRegressor(strategy="median")


def score(model, X: pd.DataFrame, y: pd.Series, metric: str) -> float:
    pred = model.predict(X)
    return float({
        "mae": lambda: metrics.mean_absolute_error(y, pred),
        "rmse": lambda: metrics.root_mean_squared_error(y, pred),
        "r2": lambda: metrics.r2_score(y, pred),
    }[metric]())


def skill(m: float, m_dummy: float, metric: str) -> float:
    """Share of possible improvement over Dummy: 0 = as Dummy, 1 = perfect."""
    if metric in HIGHER_IS_BETTER:
        return (m - m_dummy) / (1.0 - m_dummy + 1e-12)
    return 1 - m / (m_dummy + 1e-12)


def is_better(a: float, b: float, margin: float, metric: str) -> bool:
    """Whether value a beats value b by at least the relative margin."""
    if metric in HIGHER_IS_BETTER:
        return a > b * (1 + margin)
    return a < b * (1 - margin)
