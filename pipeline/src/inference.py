"""Batch inference on the lakehouse: bronze strings -> types + DQX -> silver or quarantine -> champion -> gold and ops."""
import json
import math
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow import MlflowClient
from pyspark.sql import functions as F

from src.data_prep import data_columns
from src.lakehouse import (add_check_constraints, delete_rows, get_spark, ingest_files, merge_table,
                           read_table, table_exists, table_name, to_pandas, write_table)
from src.logger import get_logger
from src.ml import score, split_xy
from src.monitoring import degradation, psi
from src.quality import check_batch, domain_constraints, load_checks
from src.registry import (BASELINE, CHALLENGER, CHAMPION, clear_alias, get_alias_version, load_champion,
                          setup_mlflow)

log = get_logger("lab6.inference")


def now():
    return datetime.now(timezone.utc)


def ingest_batches(cfg: dict) -> int:
    """Auto Loader: new batch files from the landing folder into bronze_batches."""
    return ingest_files(cfg, cfg["paths"]["batches_landing"], "bronze_batches", "bronze_batches",
                        cfg["lakehouse"]["batch_id_pattern"])


def next_batch(cfg: dict):
    """First batch that arrived in bronze but has no status in ops_batch_status yet."""
    if not table_exists(cfg, "bronze_batches"):
        raise RuntimeError("bronze_batches does not exist: run ingest_batches first")
    spark = get_spark()
    arrived = {r["batch_id"] for r in
               spark.sql(f"SELECT DISTINCT batch_id FROM {table_name(cfg, 'bronze_batches')}").collect()}
    done = set()
    if table_exists(cfg, "ops_batch_status"):
        done = {r["batch_id"] for r in
                spark.sql(f"SELECT batch_id FROM {table_name(cfg, 'ops_batch_status')}").collect()}
    pending = sorted(arrived - done)
    return pending[0] if pending else None


def count_rows(cfg: dict, key: str, b: int) -> int:
    if not table_exists(cfg, key):
        return 0
    return int(get_spark().sql(f"SELECT COUNT(*) AS n FROM {table_name(cfg, key)} WHERE batch_id = {int(b)}")
               .collect()[0]["n"])


def reconcile(cfg: dict, b: int, n_bronze: int) -> tuple[int, int]:
    """Row balance: every bronze row is either in silver or in quarantine, otherwise rows were lost."""
    n_silver, n_quarantine = count_rows(cfg, "silver_batches", b), count_rows(cfg, "silver_quarantine", b)
    if n_bronze != n_silver + n_quarantine:
        raise RuntimeError(f"reconciliation failed for batch {b}: bronze {n_bronze} != "
                           f"silver {n_silver} + quarantine {n_quarantine}")
    log.info("Batch %d reconciliation ok: bronze %d = silver %d + quarantine %d", b, n_bronze, n_silver, n_quarantine)
    return n_silver, n_quarantine


def rows_change(cfg: dict, b: int, n_rows: int) -> float:
    """Volume: change of the row count relative to the previous batch."""
    if b <= 1 or not table_exists(cfg, "ops_batch_status"):
        return float("nan")
    rows = get_spark().sql(f"SELECT n_rows FROM {table_name(cfg, 'ops_batch_status')} "
                           f"WHERE batch_id = {int(b) - 1}").collect()
    if not rows or not rows[0]["n_rows"]:
        return float("nan")
    return (n_rows - rows[0]["n_rows"]) / rows[0]["n_rows"]


def drift_columns(cfg):
    skip = set(cfg["monitoring"]["no_drift_cols"])
    cols = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    return [c for c in cols if c not in skip]


def monitor_batch(cfg, ref, cur, current, ref_score):
    mon = cfg["monitoring"]
    metric = cfg["training"]["metric"]
    psis = {c: float(psi(ref[c], cur[c], mon["psi_bins"])) for c in drift_columns(cfg)}
    top = max(psis, key=psis.get)
    deg = float(degradation(current, ref_score, metric))
    reasons = []
    if psis[top] > mon["psi_threshold"]:
        reasons.append(f"psi {top}={psis[top]:.3f} > {mon['psi_threshold']}")
    if deg > mon["degradation"]:
        reasons.append(f"degradation {deg:.1%} > {mon['degradation']:.0%}")
    return {metric: current, "ref_score": ref_score, "degradation": deg, "max_psi": psis[top],
            "top_feature": top, "alert": bool(reasons), "reasons": reasons, "psi": psis}


def report_markdown(b, status, version, result=None, problems=None):
    lines = [f"# Batch {b}", "", f"- status: **{status}**", f"- model version: {version}"]
    if problems:
        lines += ["", "## Validation problems", ""] + [f"- {p}" for p in problems]
    if result:
        lines += [
            f"- alert: **{result['alert']}**",
            f"- degradation: {result['degradation']:.1%}",
            f"- max PSI: {result['max_psi']:.3f} ({result['top_feature']})",
            "", "## PSI by feature", "", "| feature | PSI |", "|---|---|",
        ]
        lines += [f"| {c} | {v:.3f} |" for c, v in sorted(result["psi"].items(), key=lambda x: -x[1])]
        if result["reasons"]:
            lines += ["", "## Alert reasons", ""] + [f"- {r}" for r in result["reasons"]]
    return "\n".join(lines)


def log_monitoring_run(cfg, b, status, version, mode, run_id, volume, result=None, problems=None):
    setup_mlflow()
    mlflow.set_experiment(cfg["env"]["monitoring_experiment"])
    metric = cfg["training"]["metric"]
    with mlflow.start_run(run_name=f"batch-{b}"):
        mlflow.set_tags({"status": status, "mode": mode, "job_run_id": run_id})
        mlflow.log_params({"batch": b, "model_version": version or "none"})
        mlflow.log_metrics({k: v for k, v in volume.items() if not (isinstance(v, float) and math.isnan(v))})
        if result:
            mlflow.log_metrics({
                metric: result[metric],
                "degradation": result["degradation"],
                "max_psi": result["max_psi"],
                "alert": int(result["alert"]),
                **{f"psi_{c}": v for c, v in result["psi"].items()},
            })
        mlflow.log_text(report_markdown(b, status, version, result, problems), "report.md")


def write_status(cfg, b, status, mode, run_id, checked, n_silver, n_quarantine, reasons, version):
    merge_table(cfg, "ops_batch_status", pd.DataFrame([{
        "batch_id": int(b), "status": status, "reasons": "; ".join(reasons),
        "n_rows": int(checked["n_rows"]), "n_invalid": int(checked["n_invalid"]),
        "n_type_errors": int(checked.get("n_type_errors", 0)), "n_rescued": int(checked.get("n_rescued", 0)),
        "n_written": int(n_silver), "n_quarantined": int(n_quarantine),
        "model_version": str(version) if version else "none",
        "mode": mode, "job_run_id": run_id, "processed_at": now(),
    }]), ["batch_id"])


def quarantine_rows(cfg, b, frames, batch_reason: str, run_id: str) -> None:
    """Rows go to silver_quarantine with the original raw record, DQX errors and type errors."""
    delete_rows(cfg, "silver_quarantine", f"batch_id = {int(b)}")
    for frame in frames:
        if frame is None or frame.count() == 0:
            continue
        cols = frame.columns
        record_cols = [c for c in cols if not c.startswith("_") or c in ("_source_file",)]
        record = F.col("_raw_record") if "_raw_record" in cols else F.to_json(F.struct(*record_cols))
        errors = F.to_json(F.col("_errors")) if "_errors" in cols else F.lit(None).cast("string")
        type_errors = F.to_json(F.col("_type_errors")) if "_type_errors" in cols else F.lit(None).cast("string")
        rows = frame.select(
            F.lit(int(b)).alias("batch_id"),
            record.alias("record"),
            errors.alias("errors"),
            type_errors.alias("type_errors"),
            F.lit(batch_reason).alias("batch_reason"),
            F.lit(run_id).alias("job_run_id"),
            F.current_timestamp().alias("quarantined_at"),
        )
        write_table(cfg, "silver_quarantine", rows, mode="append")


def process_batch(cfg, batch_id=0, mode="scheduled", run_id="manual"):
    b = int(batch_id) or next_batch(cfg)
    if b is None:
        log.info("No new batches in bronze, nothing to do")
        return {"batch": 0, "status": "done"}

    bronze = read_table(cfg, "bronze_batches", where=f"batch_id = {b}", as_pandas=False)
    keep = [c for c in data_columns(cfg) + ["batch_id", "_source_file", "_rescued_data"] if c in bronze.columns]
    checked = check_batch(cfg, bronze.select(*keep), load_checks(cfg))
    if checked["n_rows"] == 0:
        raise ValueError(f"batch {b} is not in bronze_batches")
    volume = {"n_rows": checked["n_rows"], "n_invalid": checked["n_invalid"],
              "rows_change": rows_change(cfg, b, checked["n_rows"])}
    log.info("Batch %d: %d rows (%s vs previous batch), %d invalid by DQX, %d type errors, %d rescued, status %s",
             b, checked["n_rows"], "n/a" if math.isnan(volume["rows_change"]) else f"{volume['rows_change']:+.0%}",
             checked["n_invalid"], checked.get("n_type_errors", 0), checked.get("n_rescued", 0), checked["status"])

    if checked["status"] == "quarantined":
        reasons = checked["reasons"]
        delete_rows(cfg, "silver_batches", f"batch_id = {b}")
        quarantine_rows(cfg, b, [checked["invalid"], checked["valid"]], "; ".join(reasons), run_id)
        n_silver, n_quarantine = reconcile(cfg, b, checked["n_rows"])
        write_status(cfg, b, "quarantined", mode, run_id, checked, n_silver, n_quarantine, reasons, None)
        log.warning("Batch %d quarantined: %s", b, "; ".join(reasons))
        log_monitoring_run(cfg, b, "quarantined", None, mode, run_id, volume, problems=reasons)
        return {"batch": b, "status": "quarantined", "alert": False, "reasons": reasons, **volume}

    valid = (checked["valid"].select(*data_columns(cfg), "batch_id", "_source_file")
             .withColumn("job_run_id", F.lit(run_id)))
    created = not table_exists(cfg, "silver_batches")
    write_table(cfg, "silver_batches", valid, replace_where=f"batch_id = {b}")
    if created:
        add_check_constraints(cfg, "silver_batches", domain_constraints(cfg))
    quarantine_rows(cfg, b, [checked["invalid"]], "", run_id)
    n_silver, n_quarantine = reconcile(cfg, b, checked["n_rows"])
    df = to_pandas(read_table(cfg, "silver_batches", where=f"batch_id = {b}", as_pandas=False)
                   .select(*data_columns(cfg)))

    model, version, tags = load_champion(cfg)
    if model is None:
        raise RuntimeError("no champion model in the registry")
    metric = cfg["training"]["metric"]
    target = cfg["data"]["target"]
    X, y = split_xy(df, target)
    pred = model.predict(X)
    current = float(score(model, X, y, metric))

    write_table(cfg, "gold_predictions",
                X.assign(prediction=pred, batch_id=b, predicted_at=now()),
                replace_where=f"batch_id = {b}")

    ref = read_table(cfg, "silver_reference")[data_columns(cfg)]
    result = monitor_batch(cfg, ref, df, current, float(tags["val_score"]))
    log.info("Batch %d: model v%s, %s=%.2f, degradation=%.1f%%, max_psi=%.3f (%s), alert=%s",
             b, version, metric, result[metric], 100 * result["degradation"],
             result["max_psi"], result["top_feature"], result["alert"])
    for reason in result["reasons"]:
        log.warning("Batch %d alert: %s", b, reason)

    write_table(cfg, "ops_monitoring", pd.DataFrame([{
        "batch_id": b, "mode": mode, "model_version": str(version), metric: result[metric],
        "degradation": result["degradation"], "max_psi": result["max_psi"],
        "top_feature": result["top_feature"], "alert": result["alert"],
        "reasons": "; ".join(result["reasons"]), "psi": json.dumps(result["psi"]),
        "n_rows": int(volume["n_rows"]), "n_invalid": int(volume["n_invalid"]),
        "rows_change": float(volume["rows_change"]), "job_run_id": run_id, "processed_at": now(),
    }]), mode="append")
    write_status(cfg, b, "processed", mode, run_id, checked, n_silver, n_quarantine, [], version)
    log_monitoring_run(cfg, b, "processed", version, mode, run_id, volume, result=result)
    return {"batch": b, "status": "processed", "model_version": version, **volume, **result}


def reset(cfg):
    """Day 0: champion back to the baseline model, silver, gold and batch statuses emptied (bronze is kept)."""
    setup_mlflow()
    base = get_alias_version(cfg, BASELINE)
    if base is None:
        raise RuntimeError("no baseline model: run the training job with upto_batch = 0")
    MlflowClient().set_registered_model_alias(cfg["env"]["model_name"], CHAMPION, base)
    clear_alias(cfg, CHALLENGER)
    for key in ("silver_batches", "silver_quarantine", "ops_batch_status", "gold_predictions"):
        delete_rows(cfg, key)
    log.info("Reset to day 0: champion v%s (baseline), silver, gold and batch statuses emptied", base)


def run_simulation(cfg, mode="static"):
    ingest_batches(cfg)
    reset(cfg)
    rows = []
    for _ in range(cfg["data"]["n_batches"]):
        r = process_batch(cfg, mode=mode, run_id="simulation")
        rows.append({
            "batch": r["batch"],
            "status": r["status"],
            "model_version": r.get("model_version"),
            "mae": r.get(cfg["training"]["metric"]),
            "degradation": r.get("degradation"),
            "max_psi": r.get("max_psi"),
            "top_feature": r.get("top_feature"),
            "alert": r.get("alert"),
            "reasons": "; ".join(r.get("reasons", [])),
        })
    return pd.DataFrame(rows)
