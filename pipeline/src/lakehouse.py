"""Delta Lake helpers: Spark session, Auto Loader ingestion, table reads and idempotent writes."""
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.logger import get_logger

log = get_logger("lab6.lakehouse")


def get_spark() -> SparkSession:
    return SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()


def table_name(cfg: dict, key: str) -> str:
    return cfg["tables"][key]


def table_exists(cfg: dict, key: str) -> bool:
    return get_spark().catalog.tableExists(table_name(cfg, key))


def read_table(cfg: dict, key: str, where: str | None = None, version: int | None = None,
               columns: list[str] | None = None, as_pandas: bool = True):
    """Read a Delta table, optionally at an older version (time travel)."""
    name = table_name(cfg, key)
    sql = f"SELECT * FROM {name}" + (f" VERSION AS OF {int(version)}" if version is not None else "")
    sdf = get_spark().sql(sql)
    if where:
        sdf = sdf.where(where)
    if columns:
        sdf = sdf.select(*columns)
    if not as_pandas:
        return sdf
    pdf = sdf.toPandas()
    return pdf.astype({c: "int64" for c in pdf.select_dtypes("int32").columns})


def write_table(cfg: dict, key: str, data, mode: str = "overwrite", replace_where: str | None = None) -> None:
    """Write pandas or Spark data; replace_where overwrites only the matching rows (idempotent)."""
    spark = get_spark()
    name = table_name(cfg, key)
    sdf = spark.createDataFrame(data) if isinstance(data, pd.DataFrame) else data
    writer = sdf.write.format("delta").mode(mode)
    if replace_where and spark.catalog.tableExists(name):
        writer = writer.option("replaceWhere", replace_where).option("mergeSchema", "true")
    elif mode == "append":
        writer = writer.option("mergeSchema", "true")
    elif mode == "overwrite":
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(name)
    log.info("%s %s%s", mode, name, f" where {replace_where}" if replace_where else "")


def merge_table(cfg: dict, key: str, data, keys: list[str]) -> None:
    """Upsert rows by key columns: a repeated run updates rows instead of duplicating them."""
    spark = get_spark()
    name = table_name(cfg, key)
    sdf = spark.createDataFrame(data) if isinstance(data, pd.DataFrame) else data
    if not spark.catalog.tableExists(name):
        sdf.write.format("delta").saveAsTable(name)
        log.info("created %s", name)
        return
    view = f"updates_{key}"
    sdf.createOrReplaceTempView(view)
    on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    spark.sql(f"MERGE WITH SCHEMA EVOLUTION INTO {name} t USING {view} s ON {on} "
              "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *")
    log.info("merged into %s on %s", name, keys)


def delete_rows(cfg: dict, key: str, where: str | None = None) -> None:
    if table_exists(cfg, key):
        get_spark().sql(f"DELETE FROM {table_name(cfg, key)}" + (f" WHERE {where}" if where else ""))


def table_version(cfg: dict, key: str) -> int:
    """Current Delta version of the table, used as the data version in MLflow."""
    row = get_spark().sql(f"DESCRIBE HISTORY {table_name(cfg, key)} LIMIT 1").collect()[0]
    return int(row["version"])


def add_check_constraints(cfg: dict, key: str, checks: dict[str, str]) -> None:
    """Add CHECK constraints: Delta then rejects any write that breaks them."""
    spark = get_spark()
    name = table_name(cfg, key)
    for cname, expr in checks.items():
        spark.sql(f"ALTER TABLE {name} DROP CONSTRAINT IF EXISTS {cname}")
        spark.sql(f"ALTER TABLE {name} ADD CONSTRAINT {cname} CHECK ({expr})")
    log.info("%s: %d CHECK constraints", name, len(checks))


def ingest_files(cfg: dict, source_dir: str, key: str, checkpoint: str, batch_id_pattern: str | None = None) -> int:
    """Auto Loader: load only new CSV files from a Volume folder into a bronze table (exactly once)."""
    spark = get_spark()
    name = table_name(cfg, key)
    files = sorted(f.name for f in Path(source_dir).glob("*.csv"))
    if spark.catalog.tableExists(name):
        done = {r["f"].rsplit("/", 1)[-1]
                for r in spark.sql(f"SELECT DISTINCT _source_file AS f FROM {name}").collect()}
        new_files = [f for f in files if f not in done]
        if not new_files:
            log.info("Auto Loader %s: no new files (%d already in %s), skipped", source_dir, len(files), name)
            return 0
        log.info("Auto Loader %s: %d new files %s", source_dir, len(new_files), new_files)
    before = spark.sql(f"SELECT COUNT(*) AS n FROM {name}").collect()[0]["n"] if spark.catalog.tableExists(name) else 0
    ckpt = f"{cfg['paths']['checkpoints']}/{checkpoint}"
    stream = (spark.readStream.format("cloudFiles")
              .option("cloudFiles.format", "csv")
              .option("header", "true")
              .option("cloudFiles.inferColumnTypes", "false")
              .option("cloudFiles.schemaLocation", f"{ckpt}/schema")
              .load(source_dir)
              .withColumn("_source_file", F.col("_metadata.file_path"))
              .withColumn("_ingested_at", F.current_timestamp()))
    if batch_id_pattern:
        stream = stream.withColumn("batch_id",
                                   F.regexp_extract("_source_file", batch_id_pattern, 1).cast("int"))
    query = (stream.writeStream
             .option("checkpointLocation", ckpt)
             .trigger(availableNow=True)
             .toTable(table_name(cfg, key)))
    deadline = time.monotonic() + cfg["lakehouse"]["ingest_timeout_seconds"]
    while query.isActive and time.monotonic() < deadline:
        time.sleep(2)
    if query.isActive:
        log.warning("Auto Loader %s did not finish in time, stopping the query", source_dir)
        query.stop()
    rows = spark.sql(f"SELECT COUNT(*) AS n FROM {name}").collect()[0]["n"] - before
    log.info("Auto Loader %s -> %s: %d new rows", source_dir, table_name(cfg, key), rows)
    return rows


def to_pandas(sdf) -> pd.DataFrame:
    """Spark to pandas with int64 integers, the same as pandas reads from CSV."""
    pdf = sdf.toPandas()
    return pdf.astype({c: "int64" for c in pdf.select_dtypes("int32").columns})
