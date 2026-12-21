# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Step 8 - Retraining with human approval
# MAGIC Collect the retraining demo from MLflow: monitoring per batch, training runs, human decisions and graph 07.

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
from mlflow import MlflowClient

from src.config import load_config
from src.logger import get_logger
from src.plots import plot_retrain
from src.registry import setup_mlflow

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger("lab6.retrain_nb", cfg["logging"]["level"])
metric = cfg["training"]["metric"]
FIGURES = Path(cfg["paths"]["figures"])
REPORTS = FIGURES.parent
setup_mlflow()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Monitoring runs in retrain mode

# COMMAND ----------

mon = mlflow.search_runs(
    experiment_names=[cfg["env"]["monitoring_experiment"]],
    filter_string="tags.mode = 'retrain' and tags.status = 'processed'",
)
mon["batch"] = mon["params.batch"].astype(int)
mon = mon.sort_values("start_time").groupby("batch").tail(1).sort_values("batch")
demo_start = mon["start_time"].min()
log.info("Retrain demo started at %s, %d batches", demo_start, len(mon))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Training runs and human decisions

# COMMAND ----------

train = mlflow.search_runs(experiment_names=[cfg["env"]["experiment"]])
train.to_csv(REPORTS / "mlflow_runs.csv", index=False)
log.info("Saved %d training runs to mlflow_runs.csv", len(train))

parents = train[train["tags.mlflow.runName"].fillna("").str.startswith("train-upto-")]
if "tags.mlflow.parentRunId" in parents:
    parents = parents[parents["tags.mlflow.parentRunId"].isna()]
parents = parents[parents["start_time"] >= demo_start].copy()
parents["batch"] = parents["params.upto_batch"].astype(int)
parents = parents.sort_values("start_time").groupby("batch").tail(1)
parents["gate_passed"] = (parents["params.decision"] == "pending") | (parents["metrics.promoted"] == 1)

client = MlflowClient()
name = cfg["env"]["model_name"]
rows = []
for mv in client.search_model_versions(f"name='{name}'"):
    if mv.creation_timestamp < demo_start.timestamp() * 1000:
        continue
    tags = client.get_model_version(name, mv.version).tags
    rows.append({"batch": int(tags["upto_batch"]), "challenger_version": int(mv.version),
                 "decision": tags.get("decision"), "comment": tags.get("comment", "")})
decisions = pd.DataFrame(rows, columns=["batch", "challenger_version", "decision", "comment"])

# COMMAND ----------

retrain = (
    mon[["batch", "params.model_version", "metrics.mae", "metrics.degradation",
         "metrics.max_psi", "metrics.alert"]]
    .rename(columns={"params.model_version": "model_version", "metrics.mae": "mae",
                     "metrics.degradation": "degradation", "metrics.max_psi": "max_psi",
                     "metrics.alert": "alert"})
    .merge(parents[["batch", f"metrics.best_{metric}", f"metrics.champion_{metric}", "gate_passed"]]
           .rename(columns={f"metrics.best_{metric}": f"candidate_{metric}",
                            f"metrics.champion_{metric}": f"champion_{metric}"}),
           on="batch", how="left")
    .merge(decisions, on="batch", how="left")
)
retrain["model_version"] = retrain["model_version"].astype(int)
retrain.to_csv(REPORTS / "monitoring_retrain.csv", index=False)
log.info("monitoring_retrain:\n%s", retrain.drop(columns=["comment"]).round(3).to_string(index=False))
log.info("Human decisions:\n%s", retrain.loc[retrain["decision"].notna(),
         ["batch", "challenger_version", f"candidate_{metric}", f"champion_{metric}", "decision", "comment"]]
         .round(2).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Graph 07 and effect of the first replacement

# COMMAND ----------

static = pd.read_csv(REPORTS / "monitoring_static.csv")
fig_path = plot_retrain(static, retrain, cfg, FIGURES / "07_retrain_effect.png")
display(Image(filename=str(fig_path)))

approved = retrain.loc[retrain["decision"] == "approved", "batch"]
if len(approved):
    first = int(approved.min())
    after_static = static.loc[static["batch"] > first, "mae"].mean()
    after_retrain = retrain.loc[retrain["batch"] > first, "mae"].mean()
    log.info("After the first replacement (batches > %d): mean %s %.2f without retraining, %.2f with "
             "retraining (%+.1f%%)", first, metric.upper(), after_static, after_retrain,
             100 * (after_retrain / after_static - 1))
log.info("Champion changes: %d", int((retrain["decision"] == "approved").sum()))
