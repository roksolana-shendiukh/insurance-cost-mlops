# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ### 02. Data Preparation: bronze and silver layers, quality rules

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Setup

# COMMAND ----------

import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.cwd().parent))

from src.config import load_config
from src.data_prep import clean_raw, inject_drift, split_reference_batches, write_landing_batches
from src.lakehouse import add_check_constraints, ingest_files, read_table, table_name, to_pandas, write_table
from src.logger import get_logger
from src.plots import plot_data_profile, set_style
from src.quality import cast_to_contract, check_batch, domain_constraints, generate_checks, save_checks

dbutils.widgets.dropdown("target", "dev", ["dev", "prod"])
cfg = load_config(dbutils.widgets.get("target"))
log = get_logger(level=cfg["logging"]["level"])
set_style()

TARGET = cfg["data"]["target"]
DRIFT = cfg["drift"]
FIG_DIR = Path(cfg["paths"]["figures"])
log.info("Target: %s | Volume: %s | DQX %s", cfg["target"], cfg["paths"]["volume_root"],
         version("databricks-labs-dqx"))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.1 Bronze: ingest the raw file with Auto Loader

# COMMAND ----------

new_rows = ingest_files(cfg, cfg["paths"]["raw_dir"], "bronze_raw", "bronze_raw")
bronze = read_table(cfg, "bronze_raw", as_pandas=False)
log.info("%s: %d rows (%d new), columns %s", table_name(cfg, "bronze_raw"), bronze.count(), new_rows,
         [f"{f.name}: {f.dataType.simpleString()}" for f in bronze.schema.fields])

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.2 Silver: clean data

# COMMAND ----------

df = clean_raw(to_pandas(cast_to_contract(cfg, bronze)), cfg)
write_table(cfg, "silver_clean", df)
log.info("%s: %d rows after cleaning", table_name(cfg, "silver_clean"), len(df))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.3 Reference data (silver) and incoming batches (landing)

# COMMAND ----------

reference, batches = split_reference_batches(df, cfg)
batches = [inject_drift(batch, b, cfg) for b, batch in enumerate(batches, start=1)]

write_table(cfg, "silver_reference", reference)
paths = write_landing_batches(batches, cfg)
log.info("%s: %d rows | %d batch files in %s", table_name(cfg, "silver_reference"), len(reference),
         len(paths), cfg["paths"]["batches_landing"])

parts = {"reference": reference} | {f"batch_{b:02d}": batch for b, batch in enumerate(batches, start=1)}
summary = pd.DataFrame({
    "part": list(parts),
    "rows": [len(p) for p in parts.values()],
    "smoker_share": [(p[DRIFT["feature"]] == DRIFT["value"]).mean() for p in parts.values()],
    "charges_mean": [p[TARGET].mean() for p in parts.values()],
}).round(3)
display(summary)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.4 Data quality rules (DQX) and constraints

# COMMAND ----------

ref_sdf = read_table(cfg, "silver_reference", as_pandas=False)
checks = generate_checks(cfg, ref_sdf)
checks_file = save_checks(cfg, checks)
log.info("DQX rules saved to %s:\n%s", checks_file, checks_file.read_text())

constraints = domain_constraints(cfg)
add_check_constraints(cfg, "silver_reference", constraints)
log.info("CHECK constraints on %s: %s", table_name(cfg, "silver_reference"), constraints)

result = check_batch(cfg, ref_sdf, checks)
log.info("Reference against its own rules: status %s, %d of %d rows invalid",
         result["status"], result["n_invalid"], result["n_rows"])

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.5 Data profile

# COMMAND ----------

profile_parts = {"ref": reference} | {str(b): batch for b, batch in enumerate(batches, start=1)}
plot_data_profile(profile_parts, TARGET, DRIFT["feature"], DRIFT["value"],
                  "Data profile: reference data and batches",
                  save_as=FIG_DIR / "01_data_profile.png")
