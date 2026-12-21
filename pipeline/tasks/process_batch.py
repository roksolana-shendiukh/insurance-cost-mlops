"""Job task: process one batch (validate, predict with champion, monitor)."""
import argparse
import sys
from pathlib import Path

try:
    TASK_FILE = Path(__file__).resolve()
except NameError:
    TASK_FILE = Path(sys.argv[0]).resolve()
sys.path.insert(0, str(TASK_FILE.parents[1]))

from databricks.sdk.runtime import dbutils  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import process_batch  # noqa: E402
from src.logger import get_logger  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--batch-id", default="0")
    parser.add_argument("--mode", default="scheduled")
    parser.add_argument("--auto-retrain", default="false")
    parser.add_argument("--run-id", default="manual")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.target)
    log = get_logger("lab6.process_batch", cfg["logging"]["level"])
    batch_id = int(args.batch_id or 0)
    auto_retrain = args.auto_retrain.strip().lower() == "true"
    log.info("Target %s, batch_id %s (0 = next from state), mode %s, auto_retrain %s",
             args.target, batch_id, args.mode, auto_retrain)

    result = process_batch(cfg, batch_id=batch_id, mode=args.mode, run_id=args.run_id)
    alert = bool(result.get("alert", False))
    retrain = auto_retrain and result["status"] == "processed" and alert

    dbutils.jobs.taskValues.set(key="batch", value=result["batch"])
    dbutils.jobs.taskValues.set(key="upto_batch", value=str(result["batch"]))
    dbutils.jobs.taskValues.set(key="status", value=result["status"])
    dbutils.jobs.taskValues.set(key="alert", value=alert)
    dbutils.jobs.taskValues.set(key="retrain", value="true" if retrain else "false")
    log.info("Batch %s finished with status %s, alert %s, retrain %s",
             result["batch"], result["status"], alert, retrain)


if __name__ == "__main__":
    main()
