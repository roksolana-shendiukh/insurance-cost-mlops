"""Job task: human decision on the challenger (approve or reject with a comment)."""
import argparse
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.logger import get_logger
from src.registry import decide, setup_mlflow


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--version", required=True)
    parser.add_argument("--approve", default="false")
    parser.add_argument("--comment", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.target)
    log = get_logger("lab6.promote", cfg["logging"]["level"])
    if not args.version.strip():
        raise ValueError("parameter version is empty: take it from the training log")
    version = int(args.version)
    approve = args.approve.strip().lower() in ("true", "1", "yes", "approve")
    log.info("Decision on challenger v%s: approve=%s, comment: %s", version, approve, args.comment)

    setup_mlflow()
    result = decide(cfg, version, approve, args.comment)
    log.info("Decision %s: champion v%s -> v%s",
             result["decision"], result["old_champion"], result["champion"])


if __name__ == "__main__":
    main()
