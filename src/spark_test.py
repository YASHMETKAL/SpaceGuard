"""Phase 1 validation for a local PySpark installation.

This script starts a small local Spark session, runs a sample DataFrame
aggregation, and stops Spark cleanly. It does not read the project dataset.
"""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, count


def create_spark_session() -> SparkSession:
    """Create a conservative local Spark session for a developer laptop."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder.appName("SpaceGuardSparkTest")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def main() -> int:
    """Run the Spark startup, DataFrame, and aggregation checks."""
    spark: SparkSession | None = None
    try:
        spark = create_spark_session()
        print(f"Spark version: {spark.version}")

        sample_data = [
            ("debris-a", 1.5),
            ("debris-b", 2.0),
            ("debris-c", 3.5),
        ]
        sample_df = spark.createDataFrame(sample_data, ["object_id", "risk_score"])

        print("Sample DataFrame:")
        sample_df.show()

        summary_df = sample_df.agg(
            count("*").alias("record_count"),
            avg("risk_score").alias("average_risk_score"),
        )
        print("Sample aggregation:")
        summary_df.show()
        print("Spark test completed successfully.")
        return 0
    except Exception as exc:
        print(f"Spark test failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if spark is not None:
            spark.stop()
            print("Spark session stopped.")


if __name__ == "__main__":
    raise SystemExit(main())