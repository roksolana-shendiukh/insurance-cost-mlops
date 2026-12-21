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

from src.config import load_config
from src.logger import get_logger
from src.ml import train_candidate


def restore_int(value):
    """Task values turn integers into floats (8 -> 8.0); convert them back."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.target)
    log = get_logger(level=cfg["logging"]["level"])
    candidate = json.loads(args.candidate)
    index = int(candidate["index"])
    params = {k: restore_int(v) for k, v in candidate["params"].items()}
    run_dir = Path(args.run_dir)

    train = pd.read_csv(run_dir / "train.csv")
    valid = pd.read_csv(run_dir / "valid.csv")
    r = train_candidate(candidate["family"], params, train, valid, cfg)

    out_dir = run_dir / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(r["model"], out_dir / f"{index}.joblib")
    result = {k: r[k] for k in ("family", "params", "score", "fit_seconds")}
    (out_dir / f"{index}.json").write_text(json.dumps(result), encoding="utf-8")

    log.info("Candidate %d %s %s: %s %.2f | fit %.2f s", index, r["family"], params,
             cfg["training"]["metric"].upper(), r["score"], r["fit_seconds"])


if __name__ == "__main__":
    main()
