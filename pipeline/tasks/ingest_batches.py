"""Job task: Auto Loader picks up new batch files from the landing folder into bronze_batches."""
import argparse
import sys
from pathlib import Path

try:
    TASK_FILE = Path(__file__).resolve()
except NameError:
    TASK_FILE = Path(sys.argv[0]).resolve()
sys.path.insert(0, str(TASK_FILE.parents[1]))

from src.config import load_config  # noqa: E402
from src.inference import ingest_batches  # noqa: E402
from src.logger import get_logger  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    args = parser.parse_args()
    cfg = load_config(args.target)
    log = get_logger("lab6.ingest_batches", cfg["logging"]["level"])
    rows = ingest_batches(cfg)
    log.info("Ingested %d new rows into %s", rows, cfg["tables"]["bronze_batches"])


if __name__ == "__main__":
    main()
