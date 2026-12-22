"""Phase 3 evidence gathering for duplicate and suspicious orbital records.

This script does not modify the source dataset or remove rows. It uses Spark
to classify repeated keys, inspect duplicate multiplicity, and export only
small summaries and representative examples for the cleaning-policy decision.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col,
    count,
    countDistinct,
    lit,
    max as spark_max,
    min as spark_min,
    struct,
    sum as spark_sum,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Dataset" / "tle_2025.parquet"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"

ORBITAL_COLUMNS = [
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "mean_motion_dot",
    "bstar",
    "altitude_km",
]


def create_spark_session() -> SparkSession:
    """Create a local Spark session without a large heap allocation."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder.appName("SpaceGuardPhase3Investigation")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def write_rows(filename: str, header: list[str], rows: list[list[Any]]) -> None:
    """Write a small collected aggregate or representative sample."""
    with (OUTPUT_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def investigate(dataframe: DataFrame) -> dict[str, Any]:
    """Run duplicate and suspicious-value investigations with Spark."""
    total_records = dataframe.count()
    all_columns = dataframe.columns

    exact_groups = dataframe.groupBy(*all_columns).count().persist(
        StorageLevel.DISK_ONLY
    )
    exact_summary = exact_groups.agg(
        count("*").alias("distinct_complete_rows"),
        spark_sum(col("count") - 1).alias("exact_duplicate_extra_records"),
        spark_max("count").alias("maximum_exact_multiplicity"),
    ).first()
    if exact_summary is None:
        raise RuntimeError("Exact duplicate summary returned no result.")

    multiplicity_rows = [
        [int(row["count"]), int(row["groups"])]
        for row in (
            exact_groups.groupBy("count")
            .agg(count("*").alias("groups"))
            .orderBy("count")
            .collect()
        )
    ]
    write_rows(
        "exact_duplicate_multiplicity.csv",
        ["multiplicity", "distinct_complete_row_groups"],
        multiplicity_rows,
    )
    exact_groups.unpersist()

    key_groups = dataframe.groupBy("norad_id", "epoch").agg(
        count("*").alias("records_in_group"),
        countDistinct(struct(*[col(name) for name in ORBITAL_COLUMNS])).alias(
            "distinct_orbital_measurements"
        ),
    ).persist(StorageLevel.DISK_ONLY)
    repeated = key_groups.filter(col("records_in_group") > 1)
    repeated_summary = repeated.agg(
        count("*").alias("repeated_key_groups"),
        spark_sum(col("records_in_group") - 1).alias("repeated_key_extra_records"),
        spark_sum(
            (col("records_in_group") == 2).cast("long")
        ).alias("groups_with_exactly_two_records"),
        spark_sum(
            (col("records_in_group") > 2).cast("long")
        ).alias("groups_with_more_than_two_records"),
        spark_sum(
            (col("distinct_orbital_measurements") == 1).cast("long")
        ).alias("groups_with_identical_orbital_values"),
        spark_sum(
            (col("distinct_orbital_measurements") > 1).cast("long")
        ).alias("groups_with_differing_orbital_values"),
    ).first()
    if repeated_summary is None:
        raise RuntimeError("Repeated-key summary returned no result.")

    key_multiplicity_rows = [
        [int(row["records_in_group"]), int(row["groups"])]
        for row in (
            repeated.groupBy("records_in_group")
            .agg(count("*").alias("groups"))
            .orderBy("records_in_group")
            .collect()
        )
    ]
    write_rows(
        "norad_epoch_multiplicity.csv",
        ["records_in_group", "repeated_key_groups"],
        key_multiplicity_rows,
    )

    differing_examples = (
        repeated.filter(col("distinct_orbital_measurements") > 1)
        .orderBy(col("records_in_group").desc())
        .limit(10)
        .collect()
    )
    write_rows(
        "repeated_key_group_examples.csv",
        ["norad_id", "epoch", "records_in_group", "distinct_orbital_measurements"],
        [
            [
                row["norad_id"],
                row["epoch"],
                row["records_in_group"],
                row["distinct_orbital_measurements"],
            ]
            for row in differing_examples
        ],
    )

    negative_altitude = dataframe.filter(col("altitude_km") < 0).orderBy("epoch")
    negative_rows = negative_altitude.select(
        "norad_id",
        "epoch",
        "altitude_km",
        "inclination",
        "eccentricity",
        "mean_motion",
        "mean_motion_dot",
        "bstar",
        "intl_designator",
    ).collect()
    write_rows(
        "suspicious_altitude_records.csv",
        [
            "norad_id",
            "epoch",
            "altitude_km",
            "inclination",
            "eccentricity",
            "mean_motion",
            "mean_motion_dot",
            "bstar",
            "intl_designator",
        ],
        [[row[index] for index in range(9)] for row in negative_rows],
    )

    high_altitude = dataframe.filter(col("altitude_km") > 100_000)
    high_summary = high_altitude.agg(
        count("*").alias("records"),
        spark_min("altitude_km").alias("minimum"),
        spark_max("altitude_km").alias("maximum"),
    ).first()
    high_examples = high_altitude.orderBy(col("altitude_km").desc()).limit(20).collect()
    write_rows(
        "extreme_altitude_examples.csv",
        [
            "norad_id",
            "epoch",
            "altitude_km",
            "inclination",
            "eccentricity",
            "mean_motion",
            "mean_motion_dot",
            "bstar",
        ],
        [
            [
                row["norad_id"],
                row["epoch"],
                row["altitude_km"],
                row["inclination"],
                row["eccentricity"],
                row["mean_motion"],
                row["mean_motion_dot"],
                row["bstar"],
            ]
            for row in high_examples
        ],
    )

    key_groups.unpersist()
    return {
        "total_records": total_records,
        "distinct_complete_rows": int(exact_summary["distinct_complete_rows"]),
        "exact_duplicate_extra_records": int(
            exact_summary["exact_duplicate_extra_records"]
        ),
        "maximum_exact_multiplicity": int(exact_summary["maximum_exact_multiplicity"]),
        "repeated_key_groups": int(repeated_summary["repeated_key_groups"] or 0),
        "repeated_key_extra_records": int(
            repeated_summary["repeated_key_extra_records"] or 0
        ),
        "groups_with_exactly_two_records": int(
            repeated_summary["groups_with_exactly_two_records"] or 0
        ),
        "groups_with_more_than_two_records": int(
            repeated_summary["groups_with_more_than_two_records"] or 0
        ),
        "groups_with_identical_orbital_values": int(
            repeated_summary["groups_with_identical_orbital_values"] or 0
        ),
        "groups_with_differing_orbital_values": int(
            repeated_summary["groups_with_differing_orbital_values"] or 0
        ),
        "negative_altitude_records": len(negative_rows),
        "high_altitude_summary": (
            {
                "records": int(high_summary["records"]),
                "minimum": high_summary["minimum"],
                "maximum": high_summary["maximum"],
            }
            if high_summary is not None
            else {"records": 0, "minimum": None, "maximum": None}
        ),
    }


def main() -> int:
    """Execute the non-destructive Phase 3 investigation."""
    if not DATASET_PATH.is_file():
        print(f"Dataset does not exist: {DATASET_PATH}", file=sys.stderr)
        return 1
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    spark = create_spark_session()
    started = time.perf_counter()
    dataframe = None
    try:
        dataframe = spark.read.parquet(str(DATASET_PATH))
        result = investigate(dataframe)
        result["elapsed_seconds"] = time.perf_counter() - started
        print(result)
        return 0
    except Exception as exc:
        print(f"Phase 3 investigation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if dataframe is not None:
            dataframe.unpersist()
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
