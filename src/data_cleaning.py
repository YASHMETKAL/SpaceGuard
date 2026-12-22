"""Phase 3 Spark data-cleaning pipeline for SpaceGuard.

The pipeline removes only completely identical source rows. It preserves
repeated ``(norad_id, epoch)`` observations, including records with differing
orbital measurements, and adds Boolean quality flags for later analysis.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col,
    count,
    countDistinct,
    isnan,
    lit,
    max as spark_max,
    min as spark_min,
    sum as spark_sum,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Dataset" / "tle_2025.parquet"
CLEANED_PATH = PROJECT_ROOT / "Dataset" / "processed" / "cleaned_tle"
TEMP_DEDUP_PATH = PROJECT_ROOT / "Dataset" / "processed" / ".data_quality_deduplicated_tle"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"
LOG_DIR = PROJECT_ROOT / "logs"
POLICY_PATH = LOG_DIR / "data_quality_cleaning_policy.md"
REPORT_PATH = LOG_DIR / "data_quality_cleaning_report.md"
EXPECTED_SHA256 = "9e9339cdbfc536cb91a1b5a26c898f193fdb683202f1cb1ceb7cee8bda81f64e"

ORIGINAL_COLUMNS = [
    "norad_id",
    "epoch",
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "mean_motion_dot",
    "bstar",
    "intl_designator",
    "altitude_km",
]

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

NUMERIC_COLUMNS = [
    "norad_id",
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
    """Create a conservative local Spark session for the 8 GB laptop."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("SpaceGuardPhase3Cleaning")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def scalar(value: Any) -> Any:
    """Convert Spark/Python scalar values into JSON and CSV-friendly values."""
    if hasattr(value, "item"):
        return value.item()
    return value


def write_json(filename: str, payload: dict[str, Any]) -> None:
    """Write one small JSON summary."""
    (OUTPUT_DIR / filename).write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )


def write_csv(filename: str, headers: list[str], rows: list[list[Any]]) -> None:
    """Write a small aggregated CSV, never a raw dataset export."""
    with (OUTPUT_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows([[scalar(value) for value in row] for row in rows])


def checksum(path: Path) -> str:
    """Calculate a streaming SHA-256 without loading the Parquet file in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def null_nan_counts(dataframe: DataFrame) -> dict[str, int]:
    """Count null and NaN values with one aggregate operation."""
    expressions = []
    for name in dataframe.columns:
        nulls = col(name).isNull().cast("long")
        nans = (
            isnan(col(name)).cast("long")
            if name in NUMERIC_COLUMNS
            else lit(0).cast("long")
        )
        expressions.extend(
            [spark_sum(nulls).alias(f"{name}_null"), spark_sum(nans).alias(f"{name}_nan")]
        )
    row = dataframe.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Null/NaN aggregation returned no result.")
    return {name: int(row[name] or 0) for name in row.asDict()}


def duplicate_key_summary(dataframe: DataFrame) -> dict[str, int]:
    """Summarize repeated NORAD/epoch groups without collecting groups."""
    groups = dataframe.groupBy("norad_id", "epoch").count()
    repeated = groups.filter(col("count") > 1)
    row = repeated.agg(
        count("*").alias("repeated_key_groups"),
        spark_sum(col("count") - 1).alias("repeated_key_extra_records"),
    ).first()
    if row is None:
        raise RuntimeError("Duplicate-key aggregation returned no result.")
    return {
        "repeated_key_groups": int(row["repeated_key_groups"] or 0),
        "repeated_key_extra_records": int(row["repeated_key_extra_records"] or 0),
    }


def count_invalid_records(dataframe: DataFrame) -> dict[str, int]:
    """Count records matching each documented screening rule."""
    rules = {
        "negative_altitude_records": col("altitude_km") < 0,
        "extreme_altitude_records": col("altitude_km") > 100_000,
        "invalid_inclination_records": (
            col("inclination").isNull()
            | isnan("inclination")
            | (col("inclination") < 0)
            | (col("inclination") > 180)
        ),
        "invalid_raan_records": (
            col("raan").isNull()
            | isnan("raan")
            | (col("raan") < 0)
            | (col("raan") > 360)
        ),
        "invalid_eccentricity_records": (
            col("eccentricity").isNull()
            | isnan("eccentricity")
            | (col("eccentricity") < 0)
            | (col("eccentricity") > 1)
        ),
        "invalid_arg_perigee_records": (
            col("arg_perigee").isNull()
            | isnan("arg_perigee")
            | (col("arg_perigee") < 0)
            | (col("arg_perigee") > 360)
        ),
        "invalid_mean_anomaly_records": (
            col("mean_anomaly").isNull()
            | isnan("mean_anomaly")
            | (col("mean_anomaly") < 0)
            | (col("mean_anomaly") > 360)
        ),
        "invalid_mean_motion_records": (
            col("mean_motion").isNull()
            | isnan("mean_motion")
            | (col("mean_motion") <= 0)
        ),
    }
    expressions = [spark_sum(condition.cast("long")).alias(name) for name, condition in rules.items()]
    row = dataframe.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Orbital validation aggregation returned no result.")
    return {name: int(row[name] or 0) for name in rules}


def add_quality_flags(dataframe: DataFrame) -> DataFrame:
    """Add documented Boolean flags while preserving every original value."""
    key_counts = dataframe.groupBy("norad_id", "epoch").count()
    return (
        dataframe.join(
            key_counts.withColumnRenamed("count", "_norad_epoch_count"),
            ["norad_id", "epoch"],
            "left",
        )
        .withColumn("is_negative_altitude", col("altitude_km") < 0)
        .withColumn("is_extreme_altitude", col("altitude_km") > 100_000)
        .withColumn(
            "is_invalid_inclination",
            col("inclination").isNull()
            | isnan("inclination")
            | (col("inclination") < 0)
            | (col("inclination") > 180),
        )
        .withColumn(
            "is_invalid_raan",
            col("raan").isNull()
            | isnan("raan")
            | (col("raan") < 0)
            | (col("raan") > 360),
        )
        .withColumn(
            "is_invalid_eccentricity",
            col("eccentricity").isNull()
            | isnan("eccentricity")
            | (col("eccentricity") < 0)
            | (col("eccentricity") > 1),
        )
        .withColumn(
            "is_invalid_arg_perigee",
            col("arg_perigee").isNull()
            | isnan("arg_perigee")
            | (col("arg_perigee") < 0)
            | (col("arg_perigee") > 360),
        )
        .withColumn(
            "is_invalid_mean_anomaly",
            col("mean_anomaly").isNull()
            | isnan("mean_anomaly")
            | (col("mean_anomaly") < 0)
            | (col("mean_anomaly") > 360),
        )
        .withColumn(
            "is_invalid_mean_motion",
            col("mean_motion").isNull()
            | isnan("mean_motion")
            | (col("mean_motion") <= 0),
        )
        .withColumn("has_duplicate_norad_epoch", col("_norad_epoch_count") > 1)
        .drop("_norad_epoch_count")
    )


def validate_schema(dataframe: DataFrame) -> None:
    """Ensure original columns and expected Spark types survived the write."""
    missing = set(ORIGINAL_COLUMNS) - set(dataframe.columns)
    missing_flags = set(FLAG_COLUMNS) - set(dataframe.columns)
    if missing or missing_flags:
        raise RuntimeError(f"Missing columns: originals={missing}, flags={missing_flags}")
    expected = {
        "norad_id": "int",
        "epoch": "timestamp",
        "inclination": "float",
        "raan": "float",
        "eccentricity": "float",
        "arg_perigee": "float",
        "mean_anomaly": "float",
        "mean_motion": "double",
        "mean_motion_dot": "double",
        "bstar": "double",
        "intl_designator": "string",
        "altitude_km": "float",
    }
    actual = {field.name: field.dataType.simpleString() for field in dataframe.schema.fields}
    mismatches = {name: (expected[name], actual.get(name)) for name in expected if actual.get(name) != expected[name]}
    if mismatches:
        raise RuntimeError(f"Schema mismatch: {mismatches}")


def write_policy(raw_counts: dict[str, int], removed: int) -> None:
    """Document the approved rules and their measured impact."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    POLICY_PATH.write_text(
        f"""# Phase 3 Cleaning Policy

This policy was applied by `src/data_cleaning.py` using PySpark. The raw
Parquet file was read only; output was written to `Dataset/processed/cleaned_tle/`.

| Rule ID | Condition | Action | Scientific justification | Affected records |
|---|---|---|---|---:|
| P3-001 | Completely identical values across all 12 original columns | REMOVE | Exact copies add no additional orbital or temporal information. | {removed} removed |
| P3-002 | Repeated `(norad_id, epoch)` key | FLAG and RETAIN | A key collision can contain distinct measurements; row order is not scientifically meaningful. | {raw_counts['repeated_key_extra_records']} extra key records |
| P3-003 | `altitude_km < 0` | FLAG and RETAIN | Negative altitude is suspicious, but the source measurement is preserved for review. | {raw_counts['negative_altitude_records']} |
| P3-004 | `altitude_km > 100000` | FLAG and RETAIN | This is an investigation threshold, not proof of an invalid orbit. | {raw_counts['extreme_altitude_records']} |
| P3-005 | Orbital parameter outside documented physical screening range, or null/NaN | FLAG and RETAIN | Screening identifies candidates for review without rewriting measured values. | See validation CSV |

No values were corrected, no repeated-key row was selected arbitrarily, and no
satellite/debris classification or collision inference was performed.
""",
        encoding="utf-8",
    )


def run_pipeline() -> dict[str, Any]:
    """Execute cleaning, write output, read it back, and validate it."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {DATASET_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [CLEANED_PATH, TEMP_DEDUP_PATH]:
        if path.exists():
            shutil.rmtree(path)
    started = time.perf_counter()
    raw = None
    deduplicated = None
    cleaned = None
    saved = None
    spark = None
    try:
        # Stage 1: calculate raw facts and materialize exact-row deduplication.
        spark = create_spark_session()
        raw = spark.read.parquet(str(DATASET_PATH)).persist(StorageLevel.DISK_ONLY)
        raw_count = raw.count()
        if raw.columns != ORIGINAL_COLUMNS:
            raise RuntimeError(f"Unexpected source columns: {raw.columns}")

        raw_distinct_rows = raw.dropDuplicates(ORIGINAL_COLUMNS).count()
        raw_counts = {
            "original_records": raw_count,
            "distinct_complete_rows": raw_distinct_rows,
            "exact_duplicate_extra_records": raw_count - raw_distinct_rows,
            "unique_norad_ids": raw.select("norad_id").distinct().count(),
            "unique_epochs": raw.select("epoch").distinct().count(),
            **duplicate_key_summary(raw),
            **count_invalid_records(raw),
        }
        null_raw = null_nan_counts(raw)
        deduplicated = raw.dropDuplicates(ORIGINAL_COLUMNS)
        raw.unpersist()
        raw = None
        deduplicated.write.mode("overwrite").parquet(str(TEMP_DEDUP_PATH))
        deduplicated = None
        spark.stop()
        spark = None

        # Stage 2: add flags from the materialized deduplicated dataset.
        spark = create_spark_session()
        deduplicated = spark.read.parquet(str(TEMP_DEDUP_PATH))
        cleaned = add_quality_flags(deduplicated).persist(StorageLevel.DISK_ONLY)
        cleaned_count = cleaned.count()
        cleaned.write.mode("overwrite").parquet(str(CLEANED_PATH))
        cleaned.unpersist()
        cleaned = None
        deduplicated = None
        spark.stop()
        spark = None

        # Stage 3: read back the final output in a fresh session.
        spark = create_spark_session()
        saved = spark.read.parquet(str(CLEANED_PATH))
        validate_schema(saved)
        saved_count = saved.count()
        if saved_count != cleaned_count:
            raise RuntimeError(f"Read-back count mismatch: {cleaned_count} != {saved_count}")

        cleaned_counts = {
            "cleaned_records": saved_count,
            "removed_records": raw_count - saved_count,
            "retained_records": saved_count,
            "unique_norad_ids": saved.select("norad_id").distinct().count(),
            "unique_epochs": saved.select("epoch").distinct().count(),
            "exact_duplicate_extra_records": saved_count - saved.dropDuplicates(ORIGINAL_COLUMNS).count(),
            **duplicate_key_summary(saved),
            **count_invalid_records(saved),
        }
        write_policy(raw_counts, cleaned_counts["removed_records"])

        flag_expressions = [
            spark_sum(col(name).cast("long")).alias(name) for name in FLAG_COLUMNS
        ]
        flag_row = saved.agg(*flag_expressions).first()
        if flag_row is None:
            raise RuntimeError("Quality-flag aggregation returned no result.")
        flag_rows = [[name, int(flag_row[name] or 0)] for name in FLAG_COLUMNS]
        write_csv("quality_flag_summary.csv", ["flag", "flagged_records"], flag_rows)

        validation_rows = [
            [name, raw_counts[key], cleaned_counts[key], raw_counts[key] == cleaned_counts[key]]
            for name, key in [
                ["negative_altitude", "negative_altitude_records"],
                ["extreme_altitude", "extreme_altitude_records"],
                ["invalid_inclination", "invalid_inclination_records"],
                ["invalid_raan", "invalid_raan_records"],
                ["invalid_eccentricity", "invalid_eccentricity_records"],
                ["invalid_arg_perigee", "invalid_arg_perigee_records"],
                ["invalid_mean_anomaly", "invalid_mean_anomaly_records"],
                ["invalid_mean_motion", "invalid_mean_motion_records"],
            ]
        ]
        write_csv(
            "orbital_validation_after_cleaning.csv",
            ["validation_rule", "raw_records", "cleaned_records", "unchanged"],
            validation_rows,
        )

        comparison_rows = [
            ["records", raw_count, saved_count],
            ["unique_norad_ids", raw_counts["unique_norad_ids"], cleaned_counts["unique_norad_ids"]],
            ["unique_epochs", raw_counts["unique_epochs"], cleaned_counts["unique_epochs"]],
            ["exact_duplicate_extra_records", raw_counts["exact_duplicate_extra_records"], cleaned_counts["exact_duplicate_extra_records"]],
            ["repeated_key_groups", raw_counts["repeated_key_groups"], cleaned_counts["repeated_key_groups"]],
            ["repeated_key_extra_records", raw_counts["repeated_key_extra_records"], cleaned_counts["repeated_key_extra_records"]],
        ]
        write_csv("before_after_comparison.csv", ["metric", "raw", "cleaned"], comparison_rows)

        null_cleaned = null_nan_counts(saved)
        source_sha256 = checksum(DATASET_PATH)
        source_sha256_matches = source_sha256 == EXPECTED_SHA256
        write_csv(
            "cleaning_statistics.csv",
            ["metric", "raw", "cleaned"],
            [
                ["null_values", sum(value for name, value in null_raw.items() if name.endswith("_null")), sum(value for name, value in null_cleaned.items() if name.endswith("_null"))],
                ["nan_values", sum(value for name, value in null_raw.items() if name.endswith("_nan")), sum(value for name, value in null_cleaned.items() if name.endswith("_nan"))],
                ["source_sha256_matches", int(source_sha256_matches), int(source_sha256_matches)],
            ],
        )
        elapsed = time.perf_counter() - started
        result = {
            "raw": raw_counts,
            "cleaned": cleaned_counts,
            "quality_flags": dict(flag_rows),
            "source_sha256": source_sha256,
            "source_sha256_matches": source_sha256_matches,
            "output_path": str(CLEANED_PATH),
            "output_size_bytes": sum(
                path.stat().st_size for path in CLEANED_PATH.glob("part-*.parquet")
            ),
            "elapsed_seconds": elapsed,
        }
        write_json("cleaning_summary.json", result)
        write_report(result, null_raw, null_cleaned)
        return result
    finally:
        for dataframe in [saved, cleaned, deduplicated, raw]:
            if dataframe is not None:
                dataframe.unpersist()
        if spark is not None:
            spark.stop()
        if TEMP_DEDUP_PATH.exists():
            shutil.rmtree(TEMP_DEDUP_PATH)


def write_report(result: dict[str, Any], null_raw: dict[str, int], null_cleaned: dict[str, int]) -> None:
    """Write the final factual Phase 3 report from measured results."""
    raw = result["raw"]
    cleaned = result["cleaned"]
    REPORT_PATH.write_text(
        f"""# Phase 3 Cleaning Report

## Summary

- Original records: **{raw['original_records']}**
- Cleaned records: **{cleaned['cleaned_records']}**
- Removed exact duplicate copies: **{cleaned['removed_records']}**
- Output: `{result['output_path']}`
- Output Parquet size: **{result['output_size_bytes']} bytes**
- Execution time: **{result['elapsed_seconds']:.2f} seconds**

## Duplicate investigation and policy

The pipeline removed only exact full-row duplicates using Spark
`dropDuplicates()` across all original columns. Repeated `(norad_id, epoch)`
records were retained and flagged; no first/last row selection was used.

- Raw exact duplicate extras: {raw['exact_duplicate_extra_records']}
- Cleaned exact duplicate extras: {cleaned['exact_duplicate_extra_records']}
- Raw repeated-key groups: {raw['repeated_key_groups']}
- Cleaned repeated-key groups: {cleaned['repeated_key_groups']}
- Raw repeated-key extra records: {raw['repeated_key_extra_records']}
- Cleaned repeated-key extra records: {cleaned['repeated_key_extra_records']}

## Quality flags

{chr(10).join(f"- `{name}`: {value}" for name, value in result['quality_flags'].items())}

Negative and extreme altitude records were retained. Orbital measurements were
not corrected or replaced.

## Before-and-after validation

| Metric | Raw | Cleaned |
|---|---:|---:|
| Unique NORAD IDs | {raw['unique_norad_ids']} | {cleaned['unique_norad_ids']} |
| Unique epochs | {raw['unique_epochs']} | {cleaned['unique_epochs']} |
| Negative altitude records | {raw['negative_altitude_records']} | {cleaned['negative_altitude_records']} |
| Extreme altitude records | {raw['extreme_altitude_records']} | {cleaned['extreme_altitude_records']} |
| Invalid inclination | {raw['invalid_inclination_records']} | {cleaned['invalid_inclination_records']} |
| Invalid RAAN | {raw['invalid_raan_records']} | {cleaned['invalid_raan_records']} |
| Invalid eccentricity | {raw['invalid_eccentricity_records']} | {cleaned['invalid_eccentricity_records']} |
| Invalid argument of perigee | {raw['invalid_arg_perigee_records']} | {cleaned['invalid_arg_perigee_records']} |
| Invalid mean anomaly | {raw['invalid_mean_anomaly_records']} | {cleaned['invalid_mean_anomaly_records']} |
| Invalid mean motion | {raw['invalid_mean_motion_records']} | {cleaned['invalid_mean_motion_records']} |
| Null values | {sum(value for name, value in null_raw.items() if name.endswith('_null'))} | {sum(value for name, value in null_cleaned.items() if name.endswith('_null'))} |
| NaN values | {sum(value for name, value in null_raw.items() if name.endswith('_nan'))} | {sum(value for name, value in null_cleaned.items() if name.endswith('_nan'))} |

## Original preservation

- Expected SHA-256: `{EXPECTED_SHA256}`
- Actual SHA-256: `{result['source_sha256']}`
- Checksum verified: **{result['source_sha256_matches']}**
- The source file was read only and was not overwritten.

## Limitations

The range checks are screening rules, not complete orbital validity proofs.
Extreme altitude is an investigation threshold. Repeated measurements may
reflect source sampling behavior. This phase performs no propagation,
classification, machine learning, or collision-risk analysis.

## Execution notes

The local 8 GB environment initially exhausted the Java heap when large
deduplication and flagging plans overlapped. The final reproducible run uses
two Spark stages, `local[2]`, disk-only persistence, and 32 shuffle partitions;
the cleaned Parquet was then read in a fresh Spark session for validation.
Spark also emitted the existing pandas compatibility and native Hadoop library
warnings; neither prevented successful Spark execution.
""",
        encoding="utf-8",
    )


def main() -> int:
    """Run Phase 3 and return a shell-friendly status code."""
    try:
        result = run_pipeline()
        print(json.dumps(result, indent=2, default=str))
        return 0
    except Exception as exc:
        print(f"Phase 3 cleaning failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
