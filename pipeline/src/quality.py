"""Data quality with DQX: rules generated from the reference profile, batches split into valid rows and quarantine."""
import json
from pathlib import Path

import yaml
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.profiler.generator import DQGenerator
from databricks.labs.dqx.profiler.profiler import DQProfiler
from databricks.sdk import WorkspaceClient
from pyspark.sql import functions as F

from src.config import ROOT
from src.logger import get_logger

log = get_logger("lab6.quality")


class DataValidationError(Exception):
    """Raised when data do not pass the quality rules."""


def feature_columns(cfg: dict) -> list[str]:
    return cfg["features"]["numeric"] + cfg["features"]["categorical"]


def checks_path(cfg: dict) -> Path:
    return ROOT / cfg["quality"]["checks_path"]


def _column(check: dict):
    args = check.get("check", {}).get("arguments", {})
    return args.get("column", args.get("col_name"))


def generate_checks(cfg: dict, reference_sdf) -> list[dict]:
    """Profile the reference data with DQX, generate rules and widen numeric ranges by the margin."""
    ws = WorkspaceClient()
    _, profiles = DQProfiler(ws).profile(reference_sdf.select(*feature_columns(cfg)),
                                         options=cfg["quality"]["profile_options"])
    checks = DQGenerator(ws).generate_dq_rules(profiles)
    checks = json.loads(json.dumps(checks, default=float))

    margin = cfg["validation"]["range_margin"]
    result = []
    for check in checks:
        if _column(check) not in feature_columns(cfg):
            continue
        body = check["check"]
        if body["function"] == "is_in_range":
            args = body["arguments"]
            lo, hi = float(args["min_limit"]), float(args["max_limit"])
            pad = margin * (hi - lo)
            args["min_limit"], args["max_limit"] = round(lo - pad, 3), round(hi + pad, 3)
        result.append(check)
    log.info("DQX generated %d rules for %s", len(result), feature_columns(cfg))
    return result


def save_checks(cfg: dict, checks: list[dict]) -> Path:
    path = checks_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(checks, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def load_checks(cfg: dict) -> list[dict]:
    return yaml.safe_load(checks_path(cfg).read_text(encoding="utf-8"))


def missing_columns(cfg: dict, sdf) -> list[str]:
    return sorted(set(feature_columns(cfg)) - set(sdf.columns))


def split_rows(sdf, checks: list[dict]):
    """Apply DQX rules: valid rows and quarantined rows with the _errors / _warnings columns."""
    return DQEngine(WorkspaceClient()).apply_checks_by_metadata_and_split(sdf, checks)


def cast_to_contract(cfg: dict, sdf, with_errors: bool = False):
    """Bronze keeps raw strings; silver gets the types from the data contract (data.types) via try_cast."""
    types = cfg["data"]["types"]
    data = [c for c in cfg["data"]["columns"] if c in sdf.columns]
    exprs, flags = [], []
    for c in sdf.columns:
        if c in types:
            casted = F.expr(f"try_cast(`{c}` AS {types[c]})")
            exprs.append(casted.alias(c))
            flags.append(F.when(F.col(c).isNotNull() & casted.isNull(), F.lit(c)))
        else:
            exprs.append(F.col(c))
    if with_errors:
        exprs.append(F.to_json(F.struct(*[F.col(c).cast("string").alias(c) for c in data])).alias("_raw_record"))
        errors = F.array_compact(F.array(*flags)) if flags else F.array().cast("array<string>")
        exprs.append(errors.alias("_type_errors"))
    return sdf.select(*exprs)


def check_batch(cfg: dict, sdf, checks: list[dict]) -> dict:
    """Decide on the whole batch: missing columns, type mismatch, rescued data or too many invalid rows."""
    n_rows = sdf.count()
    missing = missing_columns(cfg, sdf)
    if missing:
        return {"status": "quarantined", "reasons": [f"missing columns: {missing}"], "valid": None,
                "invalid": sdf, "n_rows": n_rows, "n_invalid": n_rows, "n_rescued": 0, "n_type_errors": 0}
    typed = cast_to_contract(cfg, sdf, with_errors=True)
    n_type = typed.where(F.size("_type_errors") > 0).count()
    bad_cols = sorted({r["c"] for r in typed.select(F.explode("_type_errors").alias("c")).distinct().collect()})
    n_rescued = (typed.where(F.col("_rescued_data").isNotNull()).count()
                 if "_rescued_data" in typed.columns else 0)
    valid, invalid = split_rows(typed, checks)
    n_invalid = invalid.count()
    share = n_invalid / n_rows if n_rows else 1.0
    limit = cfg["validation"]["max_invalid_share"]
    reasons = []
    if n_type:
        reasons.append(f"type mismatch: {n_type} rows ({', '.join(bad_cols)})")
    if n_rescued:
        reasons.append(f"schema mismatch: {n_rescued} rows with rescued data")
    if share > limit:
        reasons.append(f"{share:.0%} invalid rows > {limit:.0%}")
    return {"status": "quarantined" if reasons else "valid", "reasons": reasons, "valid": valid,
            "invalid": invalid, "n_rows": n_rows, "n_invalid": n_invalid, "n_rescued": n_rescued,
            "n_type_errors": n_type}


def domain_constraints(cfg: dict) -> dict[str, str]:
    """Hard CHECK constraints from valid_ranges: values that are physically impossible."""
    out = {}
    for col, (lo, hi) in cfg["validation"]["valid_ranges"].items():
        parts = ([f"{col} >= {lo}"] if lo is not None else []) + ([f"{col} <= {hi}"] if hi is not None else [])
        if parts:
            out[f"{col}_valid_range"] = " AND ".join(parts)
    return out
