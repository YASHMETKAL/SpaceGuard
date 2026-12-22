"""Phase 5 Track A preflight for orbital-similarity candidate screening.

This module validates the Phase 3 cleaned Parquet dataset, derives screening
features, and estimates observation-pair volume from hierarchical block counts.
It intentionally stops before any observation-level self-join or candidate
generation.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DecimalType
from pyspark.sql.functions import (
    abs as spark_abs,
    col,
    count,
    countDistinct,
    datediff,
    floor,
    isnan,
    lit,
    max as spark_max,
    min as spark_min,
    pmod,
    sum as spark_sum,
    when,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "Dataset" / "processed" / "cleaned_tle"
OUTPUT_DIR = PROJECT_ROOT / "visualizations" / "similarity_analysis"
REPORT_PATH = PROJECT_ROOT / "logs" / "similarity_preflight_report.md"

EXPECTED_RECORDS = 17_773_054
EXPECTED_NORAD_IDS = 31_711
PILOT_LIMIT = 50_000_000
NUMERIC_COMPARISON_DECIMAL_TYPE = DecimalType(20, 15)
NUMERIC_COMPARISON_QUANTUM = Decimal("0.000000000000001")

ORBITAL_COLUMNS = [
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "altitude_km",
]
REQUIRED_COLUMNS = ["norad_id", "epoch", *ORBITAL_COLUMNS]
FLAG_COLUMNS = [
    "is_negative_altitude",
    "is_extreme_altitude",
    "is_invalid_inclination",
    "is_invalid_raan",
    "is_invalid_eccentricity",
    "is_invalid_arg_perigee",
    "is_invalid_mean_anomaly",
    "is_invalid_mean_motion",
    "has_duplicate_norad_epoch",
]

THRESHOLDS: dict[str, Any] = {
    "epoch_window_days": 1,
    "inclination_difference_degrees": 2,
    "raan_circular_difference_degrees": 5,
    "eccentricity_difference": 0.02,
    "arg_perigee_circular_difference_degrees": 5,
    "mean_anomaly_circular_difference_degrees": 10,
    "mean_motion_difference_revolutions_per_day": 0.05,
    "period_difference_minutes": 0.40,
    "altitude_difference_km": 50,
    "blocking_epoch_bin_days": 1,
    "blocking_mean_motion_bin_revolutions_per_day": 0.05,
    "preflight_mean_motion_bin_revolutions_per_day": 0.10,
    "blocking_inclination_bin_degrees": 2.0,
    "blocking_eccentricity_bin": 0.02,
    "blocking_raan_bin_degrees": 5.0,
    "blocking_arg_perigee_bin_degrees": 5.0,
    "blocking_mean_anomaly_bin_degrees": 10.0,
    "numeric_comparison_decimal_precision": 20,
    "numeric_comparison_decimal_scale": 15,
    "numeric_comparison_rounding": "HALF_UP",
    "numeric_comparison_quantum": "0.000000000000001",
    "pilot_limit_observation_pairs": PILOT_LIMIT,
}


def create_spark_session() -> SparkSession:
    """Create the conservative local Spark session used by prior phases."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("SpaceGuardPhase5Preflight")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def write_json(filename: str, payload: dict[str, Any]) -> None:
    """Write a small JSON result."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / filename).write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )


def write_csv(filename: str, headers: list[str], rows: list[list[Any]]) -> None:
    """Write a small aggregated CSV result."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def circular_difference(left: Any, right: Any) -> Any:
    """Return the smallest angular difference after normalizing both inputs."""
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    full_circle = lit(Decimal("360")).cast(decimal_type)
    half_circle = lit(Decimal("180")).cast(decimal_type)
    left_decimal, right_decimal = left.cast(decimal_type), right.cast(decimal_type)
    left_normalized = pmod(left_decimal, full_circle)
    right_normalized = pmod(right_decimal, full_circle)
    direct = spark_abs(left_normalized - right_normalized)
    return when(direct <= half_circle, direct).otherwise(full_circle - direct)


def validate_schema(dataframe: DataFrame) -> dict[str, Any]:
    """Validate schema names, types, row count, NORAD count, and nulls."""
    missing = sorted(set(REQUIRED_COLUMNS + FLAG_COLUMNS) - set(dataframe.columns))
    if missing:
        raise RuntimeError(f"Cleaned dataset is missing required columns: {missing}")

    fields = {field.name: field.dataType.simpleString() for field in dataframe.schema}
    bad_flags = {
        name: fields[name]
        for name in FLAG_COLUMNS
        if fields[name] != "boolean"
    }
    if bad_flags:
        raise RuntimeError(f"Quality flags are not Boolean: {bad_flags}")

    row = dataframe.agg(
        count("*").alias("record_count"),
        countDistinct("norad_id").alias("unique_norad_ids"),
        spark_sum(
            when(col("epoch").isNull(), 1).otherwise(0)
        ).alias("null_epoch_count"),
        *[
            spark_sum(when(col(name).isNull(), 1).otherwise(0)).alias(
                f"null_{name}_count"
            )
            for name in ORBITAL_COLUMNS
        ],
        *[
            spark_sum(when(isnan(col(name)), 1).otherwise(0)).alias(
                f"nan_{name}_count"
            )
            for name in ORBITAL_COLUMNS
        ],
    ).first()
    if row is None:
        raise RuntimeError("Dataset validation returned no aggregate row.")

    result = {
        "input_path": str(CLEANED_PATH),
        "schema": fields,
        "required_columns_present": True,
        "quality_flags_boolean": True,
        "record_count": int(row["record_count"]),
        "expected_record_count": EXPECTED_RECORDS,
        "unique_norad_ids": int(row["unique_norad_ids"]),
        "expected_unique_norad_ids": EXPECTED_NORAD_IDS,
        "null_epoch_count": int(row["null_epoch_count"] or 0),
        "null_orbital_field_counts": {
            name: int(row[f"null_{name}_count"] or 0)
            for name in ORBITAL_COLUMNS
        },
        "nan_orbital_field_counts": {
            name: int(row[f"nan_{name}_count"] or 0)
            for name in ORBITAL_COLUMNS
        },
    }
    if result["record_count"] != EXPECTED_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_RECORDS:,} records, found "
            f"{result['record_count']:,}."
        )
    if result["unique_norad_ids"] != EXPECTED_NORAD_IDS:
        raise RuntimeError(
            f"Expected {EXPECTED_NORAD_IDS:,} NORAD IDs, found "
            f"{result['unique_norad_ids']:,}."
        )
    if (
        result["null_epoch_count"]
        or any(result["null_orbital_field_counts"].values())
        or any(result["nan_orbital_field_counts"].values())
    ):
        raise RuntimeError(f"Required fields contain nulls: {result}")
    return result


def derive_features(dataframe: DataFrame) -> DataFrame:
    """Derive period, epoch, normalized angles, and hierarchical block keys."""
    result = dataframe.select(*REQUIRED_COLUMNS, *FLAG_COLUMNS)
    result = result.withColumn("period_minutes", lit(1440.0) / col("mean_motion"))
    result = result.withColumn("epoch_day", col("epoch").cast("date"))
    for name in ("raan", "arg_perigee", "mean_anomaly"):
        result = result.withColumn(f"{name}_normalized", pmod(col(name), lit(360.0)))
    result = result.withColumn(
        "motion_block",
        floor(col("mean_motion") / lit(THRESHOLDS["preflight_mean_motion_bin_revolutions_per_day"])),
    )
    result = result.withColumn(
        "epoch_block",
        datediff(col("epoch_day"), lit("1970-01-01")),
    )
    return result


def strict_view(dataframe: DataFrame) -> DataFrame:
    """Retain valid orbital records without deduplicating repeated observations."""
    valid_flags = [
        ~col(name)
        for name in FLAG_COLUMNS
        if name.startswith("is_invalid_")
    ]
    valid = col("norad_id").isNotNull() & col("epoch").isNotNull()
    for name in ORBITAL_COLUMNS:
        valid = valid & col(name).isNotNull() & ~isnan(col(name))
    for expression in valid_flags:
        valid = valid & expression
    valid = valid & (col("mean_motion") > 0)
    return dataframe.filter(valid)


def validate_angular_difference(spark: SparkSession) -> dict[str, Any]:
    """Validate wrap-around behavior on a tiny driver-safe test table."""
    test = spark.createDataFrame(
        [(359.5, 0.5), (10.0, 350.0), (25.0, 40.0), (-1.0, 359.0), (721.0, 1.0)],
        ["left_angle", "right_angle"],
    )
    values = [
        float(row["difference"])
        for row in test.select(
            circular_difference(col("left_angle"), col("right_angle")).alias(
                "difference"
            )
        ).collect()
    ]
    expected = [1.0, 20.0, 15.0, 0.0, 0.0]
    if any(abs(actual - wanted) > 1e-9 for actual, wanted in zip(values, expected)):
        raise RuntimeError(
            f"Wrap-safe angular difference validation failed: {values}"
        )
    return {
        "passed": True,
        "cases": [
            {"left": 359.5, "right": 0.5, "difference": values[0]},
            {"left": 10.0, "right": 350.0, "difference": values[1]},
            {"left": 25.0, "right": 40.0, "difference": values[2]},
        ],
        "range": "[0, 180] degrees",
    }


def quality_summary(raw: DataFrame, strict: DataFrame) -> list[list[Any]]:
    """Return row-level exclusion and retained quality-flag counts."""
    raw_row = raw.agg(
        count("*").alias("input_records"),
        spark_sum(when(col("is_negative_altitude"), 1).otherwise(0)).alias(
            "negative_altitude_flags"
        ),
        spark_sum(when(col("is_extreme_altitude"), 1).otherwise(0)).alias(
            "extreme_altitude_flags"
        ),
        spark_sum(when(col("has_duplicate_norad_epoch"), 1).otherwise(0)).alias(
            "duplicate_norad_epoch_flags"
        ),
        *[
            spark_sum(when(col(name), 1).otherwise(0)).alias(name)
            for name in FLAG_COLUMNS
            if name.startswith("is_invalid_")
        ],
    ).first()
    strict_count = strict.count()
    if raw_row is None:
        raise RuntimeError("Quality aggregation returned no result.")
    rows = [
        ["input_records", int(raw_row["input_records"])],
        ["strict_analytical_records", strict_count],
        ["excluded_records", int(raw_row["input_records"]) - strict_count],
    ]
    for name in FLAG_COLUMNS:
        if name.startswith("is_invalid_"):
            rows.append([name, int(raw_row[name] or 0)])
    rows.extend(
        [
            ["is_negative_altitude", int(raw_row["negative_altitude_flags"] or 0)],
            ["is_extreme_altitude", int(raw_row["extreme_altitude_flags"] or 0)],
            [
                "has_duplicate_norad_epoch",
                int(raw_row["duplicate_norad_epoch_flags"] or 0),
            ],
        ]
    )
    return rows


def block_preflight(dataframe: DataFrame) -> dict[str, Any]:
    """Estimate pair volume from unique hierarchical primary-block pairs."""
    blocks = dataframe.groupBy("epoch_block", "motion_block").agg(
        count("*").alias("record_count"),
        countDistinct("norad_id").alias("norad_count"),
    )
    block_count = blocks.count()
    largest = [
        {
            "epoch_block": int(row["epoch_block"]),
            "motion_block": int(row["motion_block"]),
            "record_count": int(row["record_count"]),
            "norad_count": int(row["norad_count"]),
        }
        for row in blocks.orderBy(col("record_count").desc()).limit(20).collect()
    ]

    left = blocks.alias("left")
    right = blocks.alias("right")
    compatible = (
        (spark_abs(col("left.epoch_block").cast("int") - col("right.epoch_block").cast("int")) <= 1)
        & (spark_abs(col("left.motion_block") - col("right.motion_block")) <= 1)
    )
    block_pairs = (
        left.join(right, compatible)
        .filter(
            (col("left.epoch_block") < col("right.epoch_block"))
            | (
                (col("left.epoch_block") == col("right.epoch_block"))
                & (col("left.motion_block") <= col("right.motion_block"))
            )
        )
        .select(
            col("left.epoch_block").alias("epoch_a"),
            col("left.motion_block").alias("motion_a"),
            col("right.epoch_block").alias("epoch_b"),
            col("right.motion_block").alias("motion_b"),
            col("left.record_count").alias("records_a"),
            col("right.record_count").alias("records_b"),
        )
    )
    estimate_row = block_pairs.select(
        spark_sum(
            when(
                (col("epoch_a") == col("epoch_b"))
                & (col("motion_a") == col("motion_b")),
                col("records_a") * (col("records_a") - 1) / 2,
            ).otherwise(col("records_a") * col("records_b"))
        ).alias("estimated_observation_pairs"),
        count("*").alias("compatible_block_pairs"),
    ).first()
    if estimate_row is None:
        raise RuntimeError("Block-pair estimation returned no result.")

    altitude_blocks = dataframe.withColumn(
        "altitude_block",
        floor(col("altitude_km") / lit(100.0)),
    ).groupBy("altitude_block").agg(count("*").alias("record_count"))
    altitude_left = altitude_blocks.alias("left")
    altitude_right = altitude_blocks.alias("right")
    altitude_block_pairs = (
        altitude_left.join(
            altitude_right,
            spark_abs(col("left.altitude_block") - col("right.altitude_block"))
            <= 1,
        )
        .filter(col("left.altitude_block") <= col("right.altitude_block"))
        .select(
            col("left.altitude_block").alias("altitude_a"),
            col("right.altitude_block").alias("altitude_b"),
            col("left.record_count").alias("records_a"),
            col("right.record_count").alias("records_b"),
        )
    )
    altitude_estimate_row = altitude_block_pairs.select(
        spark_sum(
            when(
                col("altitude_a") == col("altitude_b"),
                col("records_a") * (col("records_a") - 1) / 2,
            ).otherwise(col("records_a") * col("records_b"))
        ).alias("estimated_altitude_pairs"),
        count("*").alias("compatible_altitude_block_pairs"),
    ).first()
    if altitude_estimate_row is None:
        raise RuntimeError("Altitude block-pair estimation returned no result.")

    object_count = dataframe.select("norad_id").distinct().count()
    object_pair_upper_bound = object_count * (object_count - 1) // 2
    estimated_pairs = int(estimate_row["estimated_observation_pairs"] or 0)
    estimated_altitude_pairs = int(
        altitude_estimate_row["estimated_altitude_pairs"] or 0
    )
    return {
        "primary_block_count": block_count,
        "compatible_block_pairs": int(estimate_row["compatible_block_pairs"]),
        "compatible_altitude_block_pairs": int(
            altitude_estimate_row["compatible_altitude_block_pairs"]
        ),
        "largest_blocks": largest,
        "estimated_observation_pair_upper_bound": estimated_pairs,
        "estimated_altitude_constrained_observation_pair_upper_bound": (
            estimated_altitude_pairs
        ),
        "unique_norad_ids_in_strict_view": object_count,
        "estimated_object_pair_upper_bound": object_pair_upper_bound,
        "pilot_limit": PILOT_LIMIT,
        "pilot_limit_exceeded": estimated_pairs > PILOT_LIMIT,
        "estimate_is_conservative": True,
        "estimate_basis": (
            "Unique primary (epoch_day, mean_motion_bin) block pairs with "
            "same/adjacent epoch and motion blocks. Same-block pairs use "
            "n*(n-1)/2; distinct block pairs use n_left*n_right. "
            "No observation-level self-join was executed."
        ),
    }


def write_report(
    validation: dict[str, Any],
    quality_rows: list[list[Any]],
    preflight: dict[str, Any],
    elapsed_seconds: float,
) -> None:
    """Write the preflight report from generated aggregate results."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    largest_lines = "\n".join(
        f"| {row['epoch_block']} | {row['motion_block']} | "
        f"{row['record_count']:,} | {row['norad_count']:,} |"
        for row in preflight["largest_blocks"]
    )
    quality_lines = "\n".join(
        f"| {name} | {value:,} |" for name, value in quality_rows
    )
    decision = "EXCEEDED" if preflight["pilot_limit_exceeded"] else "NOT exceeded"
    REPORT_PATH.write_text(
        f"""# Phase 5 Track A Preflight Report

## Scope

This run performed input validation, Spark feature derivation, hierarchical
block construction, and block-level candidate-volume preflight only. No
observation-level self-join, observation-pair output, object-pair output,
SGP4 propagation, conjunction detection, or collision-probability calculation
was performed.

Input: `{CLEANED_PATH}`

## Validation

- Records: **{validation['record_count']:,}** (expected {EXPECTED_RECORDS:,})
- Unique NORAD IDs: **{validation['unique_norad_ids']:,}** (expected {EXPECTED_NORAD_IDS:,})
- Required fields contain nulls: **no**
- Quality flags: **Boolean**
- Wrap-safe angular difference helper: **validated** (`[0, 180]` degrees)
- Repeated NORAD/epoch records: retained; no arbitrary deduplication

## Quality summary

| Metric | Records |
|---|---:|
{quality_lines}

Negative and extreme altitude flags were reported separately and were not used
to silently delete records. The strict analytical view excluded invalid orbital
parameter records and non-positive mean motion; original quality flags were
preserved.

## Hierarchical preflight

        Primary block dimensions were `epoch_day` and a 0.10 revolutions/day
mean-motion bin. The estimate considered only the same or adjacent epoch and
mean-motion blocks. Remaining orbital-feature thresholds are intentionally
filters for a later approved stage; they were not used to create a Cartesian
product of neighboring feature bins.

| Metric | Value |
|---|---:|
| Primary blocks | {preflight['primary_block_count']:,} |
| Compatible primary block pairs | {preflight['compatible_block_pairs']:,} |
| Estimated observation-pair upper bound | {preflight['estimated_observation_pair_upper_bound']:,} |
| Altitude-constrained compatible block pairs | {preflight['compatible_altitude_block_pairs']:,} |
| Altitude-constrained observation-pair upper bound | {preflight['estimated_altitude_constrained_observation_pair_upper_bound']:,} |
| Estimated unique object-pair upper bound | {preflight['estimated_object_pair_upper_bound']:,} |
| 50-million pilot limit | {PILOT_LIMIT:,} |
| Pilot limit status | **{decision}** |

The observation estimate is conservative relative to the final feature
predicate because it applies only blocking conditions and does not apply
inclination, angular, eccentricity, period, or altitude tolerances. It
deduplicates primary block-pair combinations before summing counts. It is an
upper bound for observation pairs represented by these hierarchical blocks,
not a count of candidate matches.

This is an observation-pair volume estimate, so it can include records from
the same NORAD object and repeated NORAD/epoch observations. It is not the
estimated number of unique object pairs. The separate object-pair value is the
unfiltered combinatorial upper bound over 31,711 distinct NORAD IDs.

The separate altitude-constrained estimate uses 100 km altitude blocks and
adjacent altitude blocks only. It is intentionally not combined with the
epoch/motion estimate at this stage, so it remains a diagnostic block-level
upper bound rather than an exact count. Altitude is diagnostic in the primary
estimate and is not used to silently exclude records.

Because this separate estimate does not also enforce epoch and mean-motion
compatibility, it must not be interpreted as a candidate count or added to the
primary estimate. It is reported to quantify the broad altitude-only
diagnostic volume before a future approved staged filter.

### Largest primary blocks

| Epoch block | Mean-motion block | Records | NORAD IDs |
|---|---:|---:|---:|
{largest_lines}

## Performance and skew warnings

- A record-level join was not authorized and was not executed.
- Large primary blocks can create shuffle skew even when the final predicate
  is selective.
- A future implementation should run only a bounded pilot after approval,
  inspect Spark task sizes and spills, and process bounded epoch batches if
  necessary.
- No full-data Pandas conversion was used.

Execution time: **{elapsed_seconds:.2f} seconds**.
""",
        encoding="utf-8",
    )


def main() -> None:
    """Run validation and preflight, then stop before candidate generation."""
    start = time.perf_counter()
    if not CLEANED_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    spark = create_spark_session()
    try:
        raw = spark.read.parquet(str(CLEANED_PATH))
        validation = validate_schema(raw)
        validation["circular_difference_validation"] = validate_angular_difference(
            spark
        )
        features = derive_features(raw)
        strict = strict_view(features)
        quality_rows = quality_summary(features, strict)
        preflight = block_preflight(strict)

        validation["feature_derivation"] = {
            "period_minutes": "1440 / mean_motion",
            "epoch_day": "cast(epoch as date)",
            "normalized_angles": ["raan", "arg_perigee", "mean_anomaly"],
            "hierarchical_block_keys": ["epoch_block", "motion_block"],
            "candidate_self_join_executed": False,
        }
        validation["elapsed_seconds"] = round(time.perf_counter() - start, 2)

        write_json("validation_summary.json", validation)
        write_json("threshold_configuration.json", THRESHOLDS)
        write_csv("quality_exclusion_summary.csv", ["metric", "record_count"], quality_rows)
        write_csv(
            "candidate_volume_preflight.csv",
            ["metric", "value"],
            [
                ["primary_block_count", preflight["primary_block_count"]],
                ["compatible_primary_block_pairs", preflight["compatible_block_pairs"]],
                [
                    "estimated_observation_pair_upper_bound",
                    preflight["estimated_observation_pair_upper_bound"],
                ],
                [
                    "estimated_altitude_constrained_observation_pair_upper_bound",
                    preflight[
                        "estimated_altitude_constrained_observation_pair_upper_bound"
                    ],
                ],
                [
                    "estimated_object_pair_upper_bound",
                    preflight["estimated_object_pair_upper_bound"],
                ],
                ["pilot_limit", PILOT_LIMIT],
                ["pilot_limit_exceeded", preflight["pilot_limit_exceeded"]],
            ],
        )
        write_report(
            validation,
            quality_rows,
            preflight,
            time.perf_counter() - start,
        )
        print(json.dumps(preflight, indent=2, default=str))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
