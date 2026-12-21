import argparse
import json
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from databricks.sdk.runtime import dbutils
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.data_prep import data_columns
from src.lakehouse import read_table, table_exists, table_version
from src.logger import get_logger
from src.ml import make_grid
from src.registry import load_champion, setup_mlflow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--reference-path", default="")
    parser.add_argument("--upto-batch", type=int, default=0)
    parser.add_argument("--search", default="true")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    cfg = load_config(args.target)
    log = get_logger(level=cfg["logging"]["level"])
    seed = cfg["project"]["seed"]
    cols = data_columns(cfg)

    if args.reference_path:
        ref = pd.read_csv(args.reference_path)[cols]
        versions = {"reference_path": args.reference_path}
    else:
        ref = read_table(cfg, "silver_reference")[cols]
        versions = {"reference_version": table_version(cfg, "silver_reference")}

    if args.upto_batch == 0:
        train, valid = train_test_split(ref, test_size=0.25, random_state=seed)
    else:
        if not table_exists(cfg, "silver_batches"):
            raise ValueError("silver_batches does not exist yet: process batches first")
        batches = read_table(cfg, "silver_batches", where=f"batch_id <= {args.upto_batch}")
        batches = batches.sort_values("batch_id", kind="stable")
        valid = batches[batches["batch_id"] == args.upto_batch][cols]
        if valid.empty:
            raise ValueError(f"batch {args.upto_batch} is not in silver_batches (quarantined or not processed)")
        olds = batches[batches["batch_id"] < args.upto_batch][cols]
        train = pd.concat([ref, olds], ignore_index=True)
        versions["batches_version"] = table_version(cfg, "silver_batches")

    run_dir = Path(cfg["paths"]["volume_root"]) / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(run_dir / "train.csv", index=False)
    valid.to_csv(run_dir / "valid.csv", index=False)
    (run_dir / "data_versions.json").write_text(json.dumps(versions), encoding="utf-8")

    setup_mlflow()
    _, version, tags = load_champion(cfg)
    if args.search == "true" or version is None:
        grid = make_grid(cfg)
    else:
        grid = [{"family": tags["family"], "params": json.loads(tags["params"])}]
    candidates = [{"index": i, **g} for i, g in enumerate(grid)]

    dbutils.jobs.taskValues.set(key="run_dir", value=str(run_dir))
    dbutils.jobs.taskValues.set(key="candidates", value=candidates)
    log.info("upto_batch=%d | train: %d rows | valid: %d rows | data versions %s",
             args.upto_batch, len(train), len(valid), versions)
    log.info("Champion version: %s | candidates: %d", version, len(candidates))


if __name__ == "__main__":
    main()
