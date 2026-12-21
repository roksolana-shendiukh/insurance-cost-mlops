# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "-r ../requirements.txt",
# ]
# ///
# MAGIC %md
# MAGIC # Step 7 - Static monitoring simulation
# MAGIC Reset the system to day 0 and process all batches with the initial champion, without retraining.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

import mlflow
import pandas as pd
from IPython.display import Image, display

from src.config import load_config
from src.inference import run_simulation
from src.logger import get_logger
from src.plots import plot_monitoring
from src.registry import load_champion, setup_mlflow

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger("lab6.monitoring_nb", cfg["logging"]["level"])
FIGURES = Path(cfg["paths"]["figures"])
REPORTS = FIGURES.parent
log.info("Target %s, reports dir %s", cfg["target"], REPORTS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run all batches with the initial champion

# COMMAND ----------

sim = run_simulation(cfg, mode="static")
log.info("Static simulation:\n%s", sim.to_string(index=False))

# COMMAND ----------

out_csv = REPORTS / "monitoring_static.csv"
sim.to_csv(out_csv, index=False)
log.info("Saved %s", out_csv)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Graph 06

# COMMAND ----------

_, version, tags = load_champion(cfg)
ref_score = float(tags["val_score"])
fig_path = plot_monitoring(sim, ref_score, cfg, FIGURES / "06_monitoring.png")
log.info("Champion v%s, reference %s=%.2f, figure %s", version, cfg["training"]["metric"], ref_score, fig_path)
display(Image(filename=str(fig_path)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## PSI by feature and first alert

# COMMAND ----------

setup_mlflow()
runs = mlflow.search_runs(
    experiment_names=[cfg["env"]["monitoring_experiment"]],
    filter_string="tags.mode = 'static' and tags.status = 'processed'",
    order_by=["start_time DESC"],
    max_results=cfg["data"]["n_batches"],
)
psi_cols = [c for c in runs.columns if c.startswith("metrics.psi_")]
psi_table = (
    runs.assign(batch=runs["params.batch"].astype(int))
    .set_index("batch")[psi_cols]
    .rename(columns=lambda c: c.replace("metrics.psi_", ""))
    .sort_index()
    .round(3)
)
log.info("PSI by feature:\n%s", psi_table.to_string())

first = sim[sim["alert"] == True].head(1)
if len(first):
    row = first.iloc[0]
    log.info("First alert: batch %d (%s)", row["batch"], row["reasons"])
psi_first = sim[sim["max_psi"] > cfg["monitoring"]["psi_threshold"]].head(1)
if len(psi_first):
    log.info("First PSI alert: batch %d (%s)", psi_first.iloc[0]["batch"], psi_first.iloc[0]["top_feature"])
