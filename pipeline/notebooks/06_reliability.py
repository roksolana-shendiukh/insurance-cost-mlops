# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ### 06. Pipeline Reliability

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Setup

# COMMAND ----------

import sys
from pathlib import Path

from databricks.sdk import WorkspaceClient

sys.path.insert(0, str(Path.cwd().parent))

from src.config import load_config
from src.logger import get_logger
from src.plots import plot_cache, plot_gantt, plot_retries, set_style
from src.reliability import (cache_experiment, chaos_experiment, job_run_timeline, latest_run_id,
                             theory_success)

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger(level=cfg["logging"]["level"])
set_style()

REL = cfg["reliability"]
FIG_DIR = Path(cfg["paths"]["figures"])
REPORTS_DIR = FIG_DIR.parent

# COMMAND ----------

# MAGIC %md
# MAGIC #### 6.1 Chaos Experiment (Retries)

# COMMAND ----------

chaos = chaos_experiment(cfg)
chaos.to_csv(REPORTS_DIR / "chaos_runs.csv", index=False)

summary = chaos.groupby("retries").agg(success=("ok", "mean"), attempts=("attempts", "mean"),
                                       seconds=("seconds", "mean")).reset_index()
summary["theory"] = [theory_success(REL["fail_rate"], r, REL["k_steps"]) for r in summary["retries"]]
log.info("Chaos runs: %d | failed: %d", len(chaos), (~chaos["ok"]).sum())
display(summary.round(3))

plot_retries(summary, REL["runs_per_setting"],
             f"Retries: {REL['k_steps']} flaky steps, fail rate {REL['fail_rate']}",
             save_as=FIG_DIR / "03_retries.png")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 6.2 Cache Experiment

# COMMAND ----------

cache = cache_experiment(cfg)
cache.to_csv(REPORTS_DIR / "cache_runs.csv", index=False)
cold, best = cache["seconds"].iloc[0], cache["seconds"].iloc[1:3].min()
log.info("Speedup of a cached run: %.1fx (%.2f s -> %.2f s)", cold / best, cold, best)
display(cache.round(2))

plot_cache(cache, "Training run time with and without cache", save_as=FIG_DIR / "04_cache.png")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 6.3 Gantt Chart of the Training Job

# COMMAND ----------

w = WorkspaceClient()
run_id = latest_run_id(w, cfg["env"]["job_prefix"] + "training-v4")
timeline = job_run_timeline(w, run_id)

events = sorted([(s, 1) for s in timeline["start_s"]] +
                [(s + d, -1) for s, d in zip(timeline["start_s"], timeline["duration_s"])])
running, max_parallel = 0, 0
for _, step in events:
    running += step
    max_parallel = max(max_parallel, running)
log.info("Run %d: %d tasks and iterations, up to %d at the same time, total %.0f s",
         run_id, len(timeline), max_parallel, (timeline["start_s"] + timeline["duration_s"]).max())
display(timeline.round(1))

plot_gantt(timeline, f"Training job run {run_id}", save_as=FIG_DIR / "05_gantt.png")
