import hashlib
import json
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from src.config import ROOT

CHAMPION = "champion"
CHALLENGER = "challenger"
BASELINE = "baseline"


def setup_mlflow() -> None:
    """Use the Unity Catalog model registry."""
    mlflow.set_registry_uri("databricks-uc")


def data_version(*frames: pd.DataFrame) -> str:
    """Short SHA-256 of the data content: the same data always gives the same version."""
    h = hashlib.sha256()
    for df in frames:
        h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:12]


def get_alias_version(cfg: dict, alias: str):
    """Return the version number the alias points to, or None."""
    try:
        mv = MlflowClient().get_model_version_by_alias(cfg["env"]["model_name"], alias)
    except MlflowException:
        return None
    return int(mv.version)


def clear_alias(cfg: dict, alias: str) -> None:
    """Remove the alias if it exists."""
    try:
        MlflowClient().delete_registered_model_alias(cfg["env"]["model_name"], alias)
    except MlflowException:
        pass


def load_champion(cfg: dict):
    """Return (model, version, tags) of the current champion, or (None, None, {}) if there is none."""
    name = cfg["env"]["model_name"]
    try:
        mv = MlflowClient().get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        return None, None, {}
    model = mlflow.sklearn.load_model(f"models:/{name}@{CHAMPION}")
    return model, int(mv.version), dict(mv.tags)


def log_training_run(cfg: dict, run_name: str, params: dict, metrics: dict,
                     results: list[dict], best: dict, X_valid: pd.DataFrame) -> str:
    """Log a parent run with a nested run per candidate; return the URI of the best model."""
    metric = cfg["training"]["metric"]
    mlflow.set_experiment(cfg["env"]["experiment"])
    model_uri = None

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for r in results:
            with mlflow.start_run(run_name=r["family"], nested=True):
                mlflow.log_params({"family": r["family"], **r["params"]})
                mlflow.log_metrics({metric: r["score"], "skill": r["skill"],
                                    "fit_seconds": r["fit_seconds"]})
                if r is best:
                    info = mlflow.sklearn.log_model(
                        r["model"],
                        name="model",
                        serialization_format="cloudpickle",
                        signature=infer_signature(X_valid, r["model"].predict(X_valid)),
                        input_example=X_valid.head(3),
                        code_paths=[str(ROOT / "src")],
                    )
                    model_uri = info.model_uri
    return model_uri


def register_version(cfg: dict, model_uri: str, best: dict, upto_batch: int,
                     alias: str = CHAMPION, extra_tags: dict | None = None) -> int:
    """Register the model in Unity Catalog, tag the version and move the alias to it."""
    name = cfg["env"]["model_name"]
    mv = mlflow.register_model(model_uri, name)
    client = MlflowClient()
    tags = {"family": best["family"], "params": json.dumps(best["params"]),
            "val_score": round(best["score"], 2), "upto_batch": upto_batch, **(extra_tags or {})}
    for key, value in tags.items():
        client.set_model_version_tag(name, mv.version, key, str(value))
    client.set_registered_model_alias(name, alias, mv.version)
    return int(mv.version)


def tag_decision(cfg: dict, version: int, decision: str, comment: str) -> None:
    """Save the decision on the model version and on the parent training run."""
    name = cfg["env"]["model_name"]
    client = MlflowClient()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for key, value in {"decision": decision, "comment": comment, "decided_at": now}.items():
        client.set_model_version_tag(name, str(version), key, value)
    run_id = client.get_model_version(name, str(version)).run_id
    if run_id:
        parent = client.get_run(run_id).data.tags.get("mlflow.parentRunId", run_id)
        client.set_tag(parent, "decision", decision)
        client.set_tag(parent, "comment", comment[:500])


def expire_challenger(cfg: dict):
    """A challenger left without a decision is marked as timeout; the champion stays."""
    old = get_alias_version(cfg, CHALLENGER)
    if old is not None:
        tag_decision(cfg, old, "timeout", "no decision before the next retraining, champion kept")
        clear_alias(cfg, CHALLENGER)
    return old


def decide(cfg: dict, version: int, approve: bool, comment: str) -> dict:
    """Human decision on the current challenger: approve moves the champion alias, reject keeps it."""
    if not comment.strip():
        raise ValueError("comment is required: explain the decision with numbers")
    challenger = get_alias_version(cfg, CHALLENGER)
    if challenger != version:
        raise ValueError(f"version {version} is not the current challenger ({challenger})")
    old = get_alias_version(cfg, CHAMPION)
    if approve:
        MlflowClient().set_registered_model_alias(cfg["env"]["model_name"], CHAMPION, version)
    clear_alias(cfg, CHALLENGER)
    decision = "approved" if approve else "rejected"
    tag_decision(cfg, version, decision, comment)
    return {"version": version, "decision": decision, "old_champion": old,
            "champion": version if approve else old}
