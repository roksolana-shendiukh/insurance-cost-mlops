# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ### 04. Training Report

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Setup

# COMMAND ----------

import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

sys.path.insert(0, str(Path.cwd().parent))

from src.config import load_config
from src.logger import get_logger
from src.plots import plot_grid_search, set_style
from src.registry import CHAMPION, setup_mlflow

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger(level=cfg["logging"]["level"])
set_style()
setup_mlflow()

METRIC = cfg["training"]["metric"]
FIG_DIR = Path(cfg["paths"]["figures"])
REPORTS_DIR = FIG_DIR.parent

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.1 Candidates

# COMMAND ----------

runs_root = Path(cfg["paths"]["volume_root"]) / "runs"
latest = max((p for p in runs_root.iterdir() if (p / "grid_results.csv").exists()),
             key=lambda p: (p / "grid_results.csv").stat().st_mtime)
grid = pd.read_csv(latest / "grid_results.csv")
grid.to_csv(REPORTS_DIR / "grid_results.csv", index=False)
log.info("Candidates from run %s saved to %s", latest.name, REPORTS_DIR / "grid_results.csv")
display(grid)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.2 MLflow Runs

# COMMAND ----------

runs = mlflow.search_runs(experiment_names=[cfg["env"]["experiment"]])
columns = [c for c in runs.columns if c.startswith(("run_id", "tags.mlflow.runName", "tags.mlflow.parentRunId",
                                                     "start_time", "params.", "metrics."))]
runs[columns].to_csv(REPORTS_DIR / "mlflow_runs.csv", index=False)
log.info("MLflow runs: %d saved to %s", len(runs), REPORTS_DIR / "mlflow_runs.csv")

parent = runs[(runs["tags.mlflow.runName"] == "train-upto-0")
              & runs["tags.mlflow.parentRunId"].isna()].iloc[0]
dummy_value = parent[f"metrics.dummy_{METRIC}"]
log.info("Dummy %s: %.2f | best %s: %.2f | promoted: %s", METRIC.upper(), dummy_value,
         METRIC.upper(), parent[f"metrics.best_{METRIC}"], bool(parent["metrics.promoted"]))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.3 Model Registry

# COMMAND ----------

name = cfg["env"]["model_name"]
mv = MlflowClient().get_model_version_by_alias(name, CHAMPION)
log.info("Champion: %s version %s | tags: %s", name, mv.version, dict(mv.tags))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.4 Grid Search Plot

# COMMAND ----------

short = {"n_estimators": "trees", "max_depth": "depth", "alpha": "alpha"}
grid["label"] = grid["params"].map(
    lambda p: "\n".join(f"{short.get(k, k)}={v}" for k, v in json.loads(p).items()))
plot_grid_search(grid, METRIC, dummy_value, "Candidates on validation data",
                 save_as=FIG_DIR / "02_grid_search.png")
