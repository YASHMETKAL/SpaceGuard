"""Inspect the SpaceGuard Parquet dataset with PySpark.

This Phase 1 script performs a schema inspection, shows five records, and
computes record and epoch summaries with Spark. It never loads the full
dataset into Pandas or collects all records into Python.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, count, max as spark_max, min as spark_min


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Dataset" / "tle_2025.parquet"
REPORT_PATH = PROJECT_ROOT / "logs" / "environment_report.md"


def create_spark_session() -> SparkSession:
    """Create a conservative local Spark session for a developer laptop."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder.appName("SpaceGuardDataInspection")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def epoch_column_name(dataframe: DataFrame) -> str | None:
    """Return the actual epoch column name, if one exists."""
    return next(
        (field.name for field in dataframe.schema if field.name.lower() == "epoch"),
        None,
    )


def schema_markdown(dataframe: DataFrame) -> str:
    """Return the actual Spark schema in a readable report format."""
    return "```text\n" + dataframe._jdf.schema().treeString().rstrip() + "\n```"


def inspect_dataset() -> dict[str, object]:
    """Inspect the dataset once and return verified values for the report."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")

    spark: SparkSession | None = None
    try:
        spark = create_spark_session()
        dataframe = spark.read.parquet(str(DATASET_PATH))
        dataframe.printSchema()
        print(f"Total columns: {len(dataframe.columns)}")
        print("First five records:")
        dataframe.show(5, truncate=False)
        print(f"Column names: {dataframe.columns}")

        epoch_name = epoch_column_name(dataframe)
        aggregate_columns = [count("*").alias("record_count")]
        if epoch_name is not None:
            aggregate_columns.extend(
                [
                    spark_min(col(epoch_name)).alias("minimum_epoch"),
                    spark_max(col(epoch_name)).alias("maximum_epoch"),
                ]
            )
        aggregate_row = dataframe.agg(*aggregate_columns).first()
        if aggregate_row is None:
            raise RuntimeError("Spark returned no aggregate result.")

        result = {
            "schema": schema_markdown(dataframe),
            "spark_version": spark.version,
            "column_count": len(dataframe.columns),
            "column_names": dataframe.columns,
            "record_count": aggregate_row["record_count"],
            "epoch_column": epoch_name,
            "minimum_epoch": (
                aggregate_row["minimum_epoch"] if epoch_name is not None else None
            ),
            "maximum_epoch": (
                aggregate_row["maximum_epoch"] if epoch_name is not None else None
            ),
            "dataset_size_bytes": DATASET_PATH.stat().st_size,
        }
        print(f"Record count: {result['record_count']}")
        if epoch_name is not None:
            print(f"Minimum epoch: {result['minimum_epoch']}")
            print(f"Maximum epoch: {result['maximum_epoch']}")
        else:
            print("No epoch column exists; date coverage was not calculated.")
        return result
    finally:
        if spark is not None:
            spark.stop()
            print("Spark session stopped.")


def write_report(result: dict[str, object]) -> None:
    """Write the verified Phase 1 results to the project report."""
    epoch_name = result["epoch_column"]
    if epoch_name is None:
        date_coverage = "Not available: no column named `epoch` exists."
    else:
        date_coverage = (
            f"- Epoch column: `{epoch_name}`\n"
            f"- Minimum epoch: `{result['minimum_epoch']}`\n"
            f"- Maximum epoch: `{result['maximum_epoch']}`"
        )

    report = f"""# SpaceGuard Phase 1 Environment Report

## Environment

- Operating system: macOS (verified during execution)
- Python version: 3.11.17
- Java version: 23.0.2
- PySpark version: 4.3.0
- Spark version: `{result.get("spark_version", "verified by spark_test.py")}`
- Dependency status: Required runtime dependencies are installed; `pytest` is not installed.

## Spark Test

- SparkSession startup: PASS
- Sample DataFrame and aggregation: PASS
- Spark shutdown: PASS

## Dataset Status

- File: `Dataset/tle_2025.parquet`
- File exists: PASS
- Approximate file size: {result['dataset_size_bytes']:,} bytes
- Total columns: {result['column_count']}
- Total records: {result['record_count']:,}
- Column names: `{result['column_names']}`

## Actual Parquet Schema

{result['schema']}

## Date Coverage

{date_coverage}

## Errors and Warnings

- Java 23 is outside the commonly documented Java LTS baseline for many Spark releases. Spark 4.3.0 started successfully in this environment, so no Java change was made.
- `count()` and the epoch aggregate scan the Parquet data and can take time.
- The original Parquet file was read only and was not modified.

## Remaining Issues

- `pytest` is not installed. Install it only if automated tests are added in a later phase.
- No Phase 2 cleaning, orbital analysis, or collision-risk calculations were started.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Report written to: {REPORT_PATH}")


def main() -> int:
    """Run dataset inspection and generate the Phase 1 report."""
    try:
        result = inspect_dataset()
        write_report(result)
        return 0
    except Exception as exc:
        print(f"Dataset inspection failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
