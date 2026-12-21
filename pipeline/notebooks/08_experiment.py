# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Step 8 - Experiment E3
# MAGIC Fixed 1 s retry delay vs exponential_backoff(1) with jitter 0.5 against a source that recovers after 5 s.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

from IPython.display import Image, display

from src.config import load_config
from src.experiment import run_e3
from src.logger import get_logger
from src.plots import plot_experiment

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger("lab6.experiment_nb", cfg["logging"]["level"])
FIGURES = Path(cfg["paths"]["figures"])
REPORTS = FIGURES.parent

# COMMAND ----------

runs, calls, summary = run_e3(cfg)
runs.to_csv(REPORTS / "e3_runs.csv", index=False)
summary.to_csv(REPORTS / "e3_summary.csv")
log.info("Saved e3_runs.csv and e3_summary.csv")

# COMMAND ----------

peak = calls.assign(sec=calls["t"].round(1)).groupby(["setting", "sec"]).size().groupby("setting").max()
log.info("Peak calls to the source within 0.1 s:\n%s", peak.to_string())

fig_path = plot_experiment(runs, calls, cfg, FIGURES / "08_experiment.png")
display(Image(filename=str(fig_path)))
