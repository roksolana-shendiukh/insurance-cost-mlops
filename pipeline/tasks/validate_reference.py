import argparse
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config
from src.lakehouse import get_spark, read_table, table_name
from src.logger import get_logger
from src.quality import DataValidationError, check_batch, load_checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    parser.add_argument("--reference-path", default="")
    args = parser.parse_args()

    cfg = load_config(args.target)
    log = get_logger(level=cfg["logging"]["level"])
    if args.reference_path:
        source = args.reference_path
        sdf = get_spark().createDataFrame(pd.read_csv(source))
    else:
        source = table_name(cfg, "silver_reference")
        sdf = read_table(cfg, "silver_reference", as_pandas=False)

    result = check_batch(cfg, sdf, load_checks(cfg))
    log.info("%s: %d rows, %d invalid by DQX rules", source, result["n_rows"], result["n_invalid"])
    if result["status"] != "valid":
        for reason in result["reasons"]:
            log.error("Validation problem: %s", reason)
        raise DataValidationError(f"{source}: " + "; ".join(result["reasons"]))
    log.info("Validation passed")


if __name__ == "__main__":
    main()
