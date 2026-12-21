import argparse
import json
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from databricks.sdk.runtime import dbutils
from mlflow import MlflowClient

from src.config import load_config
from src.logger import get_logger
from src.ml import dummy_model, is_better, score, skill, split_xy
from src.registry import (BASELINE, CHALLENGER, data_version, expire_challenger, load_champion,
                          log_training_run, register_version, setup_mlflow)


def load_results(run_dir: Path) -> list[dict]:
    """Read the result and the fitted model of every candidate."""
    results = []
    for path in sorted((run_dir / "candidates").glob("*.json"), key=lambda p: int(p.stem)):
        r = json.loads(path.read_text(encoding="utf-8"))
        r["model"] = joblib.load(path.with_suffix(".joblib"))
        results.append(r)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--upto-batch", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.target)
    log = get_logger(level=cfg["logging"]["level"])
    tr = cfg["training"]
    metric, target = tr["metric"], cfg["data"]["target"]
    run_dir = Path(args.run_dir)

    train = pd.read_csv(run_dir / "train.csv")
    valid = pd.read_csv(run_dir / "valid.csv")
    X_valid, y_valid = split_xy(valid, target)
    base = score(dummy_model().fit(*split_xy(train, target)), X_valid, y_valid, metric)
    dv = data_version(train, valid)
    versions_file = run_dir / "data_versions.json"
    table_versions = json.loads(versions_file.read_text()) if versions_file.exists() else {}

    results = load_results(run_dir)
    for r in results:
        r["skill"] = skill(r["score"], base, metric)
    best = results[0]
    for r in results[1:]:
        if is_better(r["score"], best["score"], 0.0, metric):
            best = r

    setup_mlflow()
    champion, old_version, _ = load_champion(cfg)
    champ_score = score(champion, X_valid, y_valid, metric) if champion is not None else None
    passed = best["skill"] >= tr["gate"] and (
        champion is None or is_better(best["score"], champ_score, tr["margin"], metric))
    manual = passed and champion is not None and tr["approval"] == "manual"
    decision = "pending" if manual else "auto"
    promoted = passed and not manual

    params = {"upto_batch": args.upto_batch, "n_train": len(train), "n_valid": len(valid),
              "candidates": len(results), "decision": decision, "data_version": dv, **table_versions}
    metrics = {f"dummy_{metric}": base, f"best_{metric}": best["score"], "promoted": int(promoted)}
    if champ_score is not None:
        metrics[f"champion_{metric}"] = champ_score
    model_uri = log_training_run(cfg, f"train-upto-{args.upto_batch}", params, metrics,
                                 results, best, X_valid)

    new_version = None
    if manual:
        expired = expire_challenger(cfg)
        if expired:
            log.warning("Challenger v%s got no decision, marked as timeout", expired)
        new_version = register_version(
            cfg, model_uri, best, args.upto_batch, alias=CHALLENGER,
            extra_tags={"data_version": dv, "decision": "pending",
                        "champion_version": old_version, f"champion_{metric}": round(champ_score, 2)})
        log.warning("Challenger v%s waits for approval: %s %.2f vs champion v%s %.2f on batch %d. "
                    "Run job promote-v4 with version=%s", new_version, metric.upper(), best["score"],
                    old_version, champ_score, args.upto_batch, new_version)
    elif passed:
        new_version = register_version(cfg, model_uri, best, args.upto_batch,
                                       extra_tags={"data_version": dv})
        if args.upto_batch == 0:
            MlflowClient().set_registered_model_alias(cfg["env"]["model_name"], BASELINE, new_version)
            log.info("Alias %s -> v%s", BASELINE, new_version)

    rows = [{"family": r["family"], "params": json.dumps(r["params"]), metric: round(r["score"], 2),
             "skill": round(r["skill"], 3), "fit_s": round(r["fit_seconds"], 2)} for r in results]
    pd.DataFrame(rows).to_csv(run_dir / "grid_results.csv", index=False)

    dbutils.jobs.taskValues.set(key="promoted", value=promoted)
    dbutils.jobs.taskValues.set(key="pending", value=manual)
    dbutils.jobs.taskValues.set(key="version", value=new_version)
    log.info("Data version %s | Dummy %s: %.2f | best: %s %s %.2f (skill %.3f)", dv, metric.upper(),
             base, best["family"], best["params"], best["score"], best["skill"])
    log.info("Champion: version %s, %s %s | gate passed: %s | decision: %s | new version: %s",
             old_version, metric.upper(), f"{champ_score:.2f}" if champ_score else "-",
             passed, decision, new_version)


if __name__ == "__main__":
    main()
