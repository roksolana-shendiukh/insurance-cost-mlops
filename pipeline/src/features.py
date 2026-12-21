import pandas as pd

ENGINEERED_NUMERIC = ["smoker_bmi"]
ENGINEERED_BINARY = ["is_obese", "smoker_obese"]
ENGINEERED_FEATURES = ENGINEERED_BINARY + ENGINEERED_NUMERIC


def add_features(df: pd.DataFrame, obesity_threshold: float = 30.0) -> pd.DataFrame:
    """Add the smoker x obesity interaction features from Lab 2."""
    out = df.copy()
    is_smoker = (out["smoker"] == "yes").astype(int)
    out["is_obese"] = (out["bmi"] >= obesity_threshold).astype(int)
    out["smoker_obese"] = is_smoker * out["is_obese"]
    out["smoker_bmi"] = is_smoker * out["bmi"]
    return out


def feature_names_out(transformer, input_features) -> list[str]:
    """Column names after add_features, used by FunctionTransformer."""
    return list(input_features) + ENGINEERED_FEATURES
