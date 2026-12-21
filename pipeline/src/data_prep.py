from pathlib import Path

import numpy as np
import pandas as pd


def data_columns(cfg: dict) -> list[str]:
    """Columns of the dataset in the source order: the model pipeline expects exactly this order."""
    return list(cfg["data"]["columns"])


def clean_raw(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Cleaning from Lab 2 for data read from the bronze table: drop technical columns, missing target, duplicates."""
    target = cfg["data"]["target"]
    df = df[[c for c in df.columns if not c.startswith("_") and c != "batch_id"]]
    df = df.dropna(subset=[target]).drop_duplicates()
    df = df.drop(columns=cfg["data"]["drop_cols"], errors="ignore")
    return df.reset_index(drop=True)


def split_reference_batches(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Shuffle rows, take the first part as reference data and split the rest into batches."""
    seed = cfg["project"]["seed"]
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n_ref = int(len(df) * cfg["data"]["ref_frac"])
    reference = df.iloc[:n_ref].reset_index(drop=True)
    rest = df.iloc[n_ref:]

    chunks = np.array_split(np.arange(len(rest)), cfg["data"]["n_batches"])
    batches = [rest.iloc[idx].reset_index(drop=True) for idx in chunks]
    return reference, batches


def inject_drift(batch: pd.DataFrame, b: int, cfg: dict) -> pd.DataFrame:
    """Add the variant drift to batch number b (counted from 1)."""
    drift = cfg["drift"]
    k = b - drift["start"] + 1
    if drift["kind"] == "none" or k <= 0:
        return batch
    if drift["kind"] != "prior":
        raise ValueError(f"Drift kind '{drift['kind']}' is not implemented")

    seed = cfg["project"]["seed"] + b
    group = batch[batch[drift["feature"]] == drift["value"]]
    extra = group.sample(n=int(drift["step"] * k * len(batch)), replace=True, random_state=seed)
    out = pd.concat([batch, extra]).sample(frac=1, random_state=seed)
    return out.reset_index(drop=True)


def write_landing_batches(batches: list[pd.DataFrame], cfg: dict) -> list[Path]:
    """Simulate the source system: drop one CSV file per batch into the landing folder."""
    landing = Path(cfg["paths"]["batches_landing"])
    landing.mkdir(parents=True, exist_ok=True)
    paths = []
    for b, batch in enumerate(batches, start=1):
        path = landing / cfg["storage"]["batch_file"].format(b=b)
        batch.to_csv(path, index=False)
        paths.append(path)
    return paths

