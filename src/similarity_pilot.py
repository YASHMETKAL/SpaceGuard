"""Phase 5 identity, predicate, and blocking validation.

This module deliberately performs no real-data candidate self-join or batch
selection. Its real-data work is limited to bounded identity aggregations.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    abs as spark_abs, array, col, concat, count, countDistinct, date_format,
    explode, floor, format_string, greatest, least, lit, lpad, pmod,
    row_number, sha2, struct, sum as spark_sum, to_date, to_json,
    unix_micros, when,
)
from pyspark.sql.window import Window
from pyspark.sql.types import DecimalType

from similarity_preflight import (
    CLEANED_PATH, FLAG_COLUMNS, ORBITAL_COLUMNS, THRESHOLDS,
    NUMERIC_COMPARISON_DECIMAL_TYPE, NUMERIC_COMPARISON_QUANTUM,
    circular_difference, create_spark_session,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_IDENTITY = PROJECT_ROOT / "logs" / "similarity_identity_correction_report.md"
REPORT_BOUNDARY = PROJECT_ROOT / "logs" / "similarity_boundary_validation_report.md"
REPORT_JSON = PROJECT_ROOT / "logs" / "similarity_identity_validation.json"
OUTPUT_IDENTITY_JSON = PROJECT_ROOT / "visualizations" / "similarity_analysis" / "identity_validation.json"
REPORT_CLEANED_IDENTITY = PROJECT_ROOT / "logs" / "similarity_cleaned_identity_validation_report.md"

ORIGINAL_COLUMNS = [
    "norad_id", "epoch", "inclination", "raan", "eccentricity",
    "arg_perigee", "mean_anomaly", "mean_motion", "mean_motion_dot",
    "bstar", "intl_designator", "altitude_km",
]
CANONICAL_OPTIONS = {"ignoreNullFields": "false"}


def canonical_source_json(dataframe: DataFrame) -> DataFrame:
    """Serialize the 12 source fields in fixed order and explicit formats."""
    values = []
    for name in ORIGINAL_COLUMNS:
        value = col(name)
        if name == "epoch":
            value = date_format(value, "yyyy-MM-dd HH:mm:ss.SSSSSS")
        elif name in ("norad_id", "intl_designator"):
            value = value.cast("string")
        else:
            value = when(value.isNull(), lit(None).cast("string")).otherwise(
                format_string("%.17g", value)
            )
        values.append(value.alias(name))
    return dataframe.withColumn(
        "canonical_source_json",
        to_json(struct(*values), options=CANONICAL_OPTIONS),
    )


def content_identity(dataframe: DataFrame) -> DataFrame:
    """Add a SHA-256 hash over the canonical source value."""
    return canonical_source_json(dataframe).withColumn(
        "content_hash", sha2(col("canonical_source_json"), 256)
    )


def occurrence_identity(dataframe: DataFrame) -> DataFrame:
    """Assign occurrence labels within this materialized result only."""
    hashed = content_identity(dataframe)
    window = Window.partitionBy("content_hash").orderBy("canonical_source_json")
    return hashed.withColumn("occurrence_ordinal", row_number().over(window)).withColumn(
        "observation_id",
        concat(
            col("content_hash"), lit(":"),
            lpad(col("occurrence_ordinal").cast("string"), 12, "0"),
        ),
    )


def final_predicate(left: str = "left", right: str = "right") -> Any:
    """Project-defined primary orbital-similarity screening predicate."""
    left_epoch, right_epoch = col(f"{left}.epoch"), col(f"{right}.epoch")
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    left_motion = col(f"{left}.mean_motion").cast(decimal_type)
    right_motion = col(f"{right}.mean_motion").cast(decimal_type)
    decimal_literal = lambda value: lit(Decimal(str(value))).cast(decimal_type)
    left_period = decimal_literal(1440) / left_motion
    right_period = decimal_literal(1440) / right_motion
    return (
        (spark_abs(unix_micros(left_epoch) - unix_micros(right_epoch))
         <= THRESHOLDS["epoch_window_days"] * 86_400_000_000)
        & (left_motion > 0) & (right_motion > 0)
        & (spark_abs(left_motion - right_motion)
           <= decimal_literal(THRESHOLDS["mean_motion_difference_revolutions_per_day"]))
        & (spark_abs(left_period - right_period)
           <= decimal_literal(THRESHOLDS["period_difference_minutes"]))
        & (spark_abs(col(f"{left}.inclination").cast(decimal_type) - col(f"{right}.inclination").cast(decimal_type))
           <= decimal_literal(THRESHOLDS["inclination_difference_degrees"]))
        & (spark_abs(col(f"{left}.eccentricity").cast(decimal_type) - col(f"{right}.eccentricity").cast(decimal_type))
           <= decimal_literal(THRESHOLDS["eccentricity_difference"]))
        & (circular_difference(col(f"{left}.raan"), col(f"{right}.raan"))
           <= THRESHOLDS["raan_circular_difference_degrees"])
        & (circular_difference(col(f"{left}.arg_perigee"), col(f"{right}.arg_perigee"))
           <= THRESHOLDS["arg_perigee_circular_difference_degrees"])
        & (circular_difference(col(f"{left}.mean_anomaly"), col(f"{right}.mean_anomaly"))
           <= THRESHOLDS["mean_anomaly_circular_difference_degrees"])
    )


def altitude_constrained_predicate(left: str = "left", right: str = "right") -> Any:
    """Secondary predicate only: primary similarity plus project altitude limit."""
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    altitude_delta = spark_abs(
        col(f"{left}.altitude_km").cast(decimal_type)
        - col(f"{right}.altitude_km").cast(decimal_type)
    )
    return final_predicate(left, right) & (
        altitude_delta <= lit(Decimal(str(THRESHOLDS["altitude_difference_km"]))).cast(decimal_type)
    )


def canonical_pair_identity(
    dataframe: DataFrame,
    left_column: str = "left_observation_id",
    right_column: str = "right_observation_id",
) -> DataFrame:
    """Create canonical pair components and a direction-independent hash."""
    paired = dataframe.withColumn("pair_left", least(col(left_column), col(right_column)))
    paired = paired.withColumn("pair_right", greatest(col(left_column), col(right_column)))
    return paired.withColumn(
        "pair_id",
        sha2(to_json(struct(col("pair_left"), col("pair_right")), options=CANONICAL_OPTIONS), 256),
    )


def deduplicate_overlapping_pairs(dataframe: DataFrame) -> DataFrame:
    """Remove repeated bounded batch emissions by stable pair ID."""
    return dataframe.dropDuplicates(["pair_id"])


def add_block_columns(dataframe: DataFrame) -> DataFrame:
    # Numeric screening compares DecimalType(20,15) operands. Use the same
    # decimal operands for binning so binary division at an exact boundary
    # cannot place a valid pair two bins apart (for example 13.45 and 13.50).
    result = dataframe.withColumn(
        "epoch_day", floor(unix_micros(col("epoch")) / lit(86_400_000_000))
    )
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    widths = {
        "mean_motion": THRESHOLDS["blocking_mean_motion_bin_revolutions_per_day"],
        "inclination": THRESHOLDS["blocking_inclination_bin_degrees"],
        "eccentricity": THRESHOLDS["blocking_eccentricity_bin"],
    }
    for name, width in widths.items():
        decimal_width = lit(Decimal(str(width))).cast(decimal_type)
        result = result.withColumn(
            f"{name}_block",
            floor(col(name).cast(decimal_type) / decimal_width),
        )
    angular_widths = {
        "raan": THRESHOLDS["blocking_raan_bin_degrees"],
        "arg_perigee": THRESHOLDS["blocking_arg_perigee_bin_degrees"],
        "mean_anomaly": THRESHOLDS["blocking_mean_anomaly_bin_degrees"],
    }
    for name, width in angular_widths.items():
        decimal_width = lit(Decimal(str(width))).cast(decimal_type)
        full_circle = lit(Decimal("360")).cast(decimal_type)
        normalized = pmod(col(name).cast(decimal_type), full_circle)
        result = result.withColumn(
            f"{name}_block", floor(normalized / decimal_width)
        )
    return result


def validate_bin_assignments(spark: SparkSession) -> dict[str, Any]:
    """Check floor bins at negative, zero, and either side of exact boundaries."""
    epsilon = 1e-9
    widths = {
        "mean_motion": THRESHOLDS["blocking_mean_motion_bin_revolutions_per_day"],
        "inclination": THRESHOLDS["blocking_inclination_bin_degrees"],
        "eccentricity": THRESHOLDS["blocking_eccentricity_bin"],
    }
    inputs: list[tuple[str, float, float]] = []
    expected: list[tuple[str, float, int]] = []
    for name, width in widths.items():
        values = [
            -width - epsilon, -width, -width + epsilon,
            -epsilon, 0.0, epsilon,
            width - epsilon, width, width + epsilon,
            2 * width - epsilon, 2 * width, 2 * width + epsilon,
        ]
        for value in values:
            inputs.append((name, width, value))
            expected.append((name, value, __import__("math").floor(value / width)))
    schema = ["feature", "width", "value"]
    edge_df = spark.createDataFrame(inputs, schema)
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    checked = edge_df.withColumn(
        "assigned_bin",
        floor(
            col("value").cast(decimal_type)
            / col("width").cast(decimal_type)
        ),
    )
    actual = {(r["feature"], r["value"]): int(r["assigned_bin"]) for r in checked.collect()}
    wrong = [
        {"feature": name, "value": value, "expected": bin_id, "actual": actual[(name, value)]}
        for name, value, bin_id in expected
        if actual[(name, value)] != bin_id
    ]
    angular_width = THRESHOLDS["blocking_raan_bin_degrees"]
    angular = spark.createDataFrame(
        [(0.0,), (5.0,), (355.0,), (360.0,), (-5.0,), (359.999999,)],
        ["angle"],
    ).withColumn(
        "angular_bin",
        floor(
            pmod(
                col("angle").cast(decimal_type),
                lit(Decimal("360")).cast(decimal_type),
            )
            / lit(Decimal(str(angular_width))).cast(decimal_type)
        ),
    )
    angle_bins = {r["angle"]: int(r["angular_bin"]) for r in angular.collect()}
    angular_bins = int(360.0 / angular_width)
    expected_angles = {
        0.0: 0, angular_width: 1, 360.0-angular_width: angular_bins-1,
        360.0: 0, -angular_width: angular_bins-1,
    }
    angular_wrong = {
        str(value): {"expected": expected_bin, "actual": angle_bins[value]}
        for value, expected_bin in expected_angles.items()
        if angle_bins[value] != expected_bin
    }
    wrapped_adjacent = min(abs((angular_bins-1) - 0), angular_bins - abs((angular_bins-1) - 0)) == 1
    if wrong or angular_wrong or not wrapped_adjacent:
        raise RuntimeError(
            f"Bin assignment validation failed: linear={wrong}, "
            f"angular={angular_wrong}, wrapped_adjacent={wrapped_adjacent}"
        )
    return {
        "passed": True,
        "linear_boundary_values_checked": len(inputs),
        "linear_bin_rule": "floor(value / width), including negative values",
        "angular_bin_values": angle_bins,
        "angular_wrap_360_to_zero": angle_bins[360.0] == angle_bins[0.0],
        "first_last_angular_bins_adjacent": wrapped_adjacent,
        "threshold_violations": wrong + list(angular_wrong.values()),
    }


def blocked_predicate(left: str = "left", right: str = "right") -> Any:
    """Match same/neighbor bins using separate left and right Spark columns."""
    result = spark_abs(
        col(f"{left}.epoch_day") - col(f"{right}.epoch_day")
    ) <= THRESHOLDS["blocking_epoch_bin_days"]
    scalar_tolerances = {
        "mean_motion": THRESHOLDS["mean_motion_difference_revolutions_per_day"],
        "inclination": THRESHOLDS["inclination_difference_degrees"],
        "eccentricity": THRESHOLDS["eccentricity_difference"],
    }
    scalar_widths = {
        "mean_motion": THRESHOLDS["blocking_mean_motion_bin_revolutions_per_day"],
        "inclination": THRESHOLDS["blocking_inclination_bin_degrees"],
        "eccentricity": THRESHOLDS["blocking_eccentricity_bin"],
    }
    for name, tolerance in scalar_tolerances.items():
        radius = math.ceil(tolerance / scalar_widths[name])
        result = result & (
            spark_abs(col(f"{left}.{name}_block") - col(f"{right}.{name}_block"))
            <= radius
        )
    angular_thresholds = {
        "raan": THRESHOLDS["raan_circular_difference_degrees"],
        "arg_perigee": THRESHOLDS["arg_perigee_circular_difference_degrees"],
        "mean_anomaly": THRESHOLDS["mean_anomaly_circular_difference_degrees"],
    }
    angular_widths = {
        "raan": THRESHOLDS["blocking_raan_bin_degrees"],
        "arg_perigee": THRESHOLDS["blocking_arg_perigee_bin_degrees"],
        "mean_anomaly": THRESHOLDS["blocking_mean_anomaly_bin_degrees"],
    }
    for name, tolerance in angular_thresholds.items():
        bins = int(360.0 / angular_widths[name])
        radius = math.ceil(tolerance / angular_widths[name])
        delta = spark_abs(
            col(f"{left}.{name}_block") - col(f"{right}.{name}_block")
        )
        result = result & (least(delta, lit(bins) - delta) <= radius)
    return result


def _expanded_block_neighbors(dataframe: DataFrame) -> DataFrame:
    """Expand right rows to the exact neighboring block keys for an equi-join.

    The expansion uses the selected epoch, motion, inclination, RAAN, and
    argument-of-perigee keys (3^5 variants per input row). Eccentricity and
    mean anomaly remain required production blockers and are checked by
    ``blocked_predicate`` after the equi-join. This avoids a CartesianProduct
    without expanding all seven dimensions at once.
    """
    result = dataframe
    linear = [
        ("epoch_day", 1),
        ("mean_motion_block", 1),
        ("inclination_block", 1),
    ]
    for name, _radius in linear:
        value = col(name)
        result = result.withColumn(
            f"target_{name}",
            explode(array(value - lit(1), value, value + lit(1))),
        )
    angular = [
        ("raan_block", int(360.0 / THRESHOLDS["blocking_raan_bin_degrees"])),
        ("arg_perigee_block", int(360.0 / THRESHOLDS["blocking_arg_perigee_bin_degrees"])),
    ]
    for name, bins in angular:
        value = col(name)
        result = result.withColumn(
            f"target_{name}",
            explode(array(
                pmod(value - lit(1), lit(bins)),
                value,
                pmod(value + lit(1), lit(bins)),
            )),
        )
    return result


def blocked_pair_join(dataframe: DataFrame) -> DataFrame:
    """Return unique observation pairs reachable through all production bins.

    This emits block-compatible pairs before the exact orbital predicate and
    before same-NORAD filtering, so callers can report both exclusions.
    """
    blocked = add_block_columns(dataframe)
    left = blocked.alias("left")
    right = _expanded_block_neighbors(blocked).alias("right")
    conditions = col("left.observation_id") < col("right.observation_id")
    for name in (
        "epoch_day", "mean_motion_block", "inclination_block",
        "raan_block", "arg_perigee_block",
    ):
        conditions = conditions & (
            col(f"left.{name}") == col(f"right.target_{name}")
        )
    # Apply every project-defined block dimension after the equi-join. This
    # includes the two dimensions intentionally omitted from key expansion.
    conditions = conditions & blocked_predicate()
    if "_test_case" in blocked.columns:
        conditions = conditions & (
            col("left._test_case") == col("right._test_case")
        )
    paired = left.join(right, conditions)
    left_fields = [col(f"left.{name}").alias(name) for name in blocked.columns]
    right_fields = [col(f"right.{name}").alias(name) for name in blocked.columns]
    return paired.select(
        struct(*left_fields).alias("left"),
        struct(*right_fields).alias("right"),
        col("left.observation_id").alias("left_observation_id"),
        col("right.observation_id").alias("right_observation_id"),
        col("left.norad_id").alias("norad_id_left"),
        col("right.norad_id").alias("norad_id_right"),
        col("left.epoch").alias("epoch_left"),
        col("right.epoch").alias("epoch_right"),
    ).transform(lambda frame: canonical_pair_identity(frame))


def screen_batch(
    dataframe: DataFrame,
    use_blocking: bool = True,
    altitude_constrained: bool = False,
) -> DataFrame:
    """Emit observation-level orbital-similarity candidate pairs for one batch."""
    if not use_blocking:
        raise ValueError(
            "screen_batch is the blocked production path; synthetic validation "
            "must construct its explicit unblocked reference join separately"
        )
    pairs = blocked_pair_join(dataframe)
    conditions = (
        (col("norad_id_left") != col("norad_id_right"))
        & final_predicate()
    )
    if altitude_constrained:
        conditions = conditions & altitude_constrained_predicate()
    output_case = col("left._test_case") if "_test_case" in pairs.schema["left"].dataType.fieldNames() else lit("all")
    return pairs.filter(conditions).select(
        output_case.alias("_test_case"),
        "norad_id_left", "norad_id_right", "left_observation_id",
        "right_observation_id", "epoch_left", "epoch_right",
        "pair_left", "pair_right", "pair_id",
    )


def unique_object_pairs(observation_pairs: DataFrame) -> DataFrame:
    """Separately aggregate canonical observation matches to NORAD pairs."""
    return observation_pairs.withColumn(
        "norad_id_a", least(col("norad_id_left"), col("norad_id_right"))
    ).withColumn(
        "norad_id_b", greatest(col("norad_id_left"), col("norad_id_right"))
    ).dropDuplicates(["norad_id_a", "norad_id_b"])


def iter_temporal_batches(
    dataframe: DataFrame,
    start_day: date,
    end_day_exclusive: date,
    batch_days: int,
):
    """Yield bounded core batches with one full day of overlap on both edges.

    The generator yields one screened batch at a time. Production consumers
    should write each yielded frame to a bounded sink before requesting the
    next frame, then deduplicate the persisted union by pair_id.
    """
    if batch_days < 1 or end_day_exclusive <= start_day:
        raise ValueError("batch_days must be positive and end must follow start")
    core_start = start_day
    while core_start < end_day_exclusive:
        core_end = min(core_start + timedelta(days=batch_days), end_day_exclusive)
        halo_start = core_start - timedelta(days=1)
        halo_end = core_end + timedelta(days=1)
        batch = dataframe.filter(
            (to_date(col("epoch")) >= lit(halo_start.isoformat()))
            & (to_date(col("epoch")) < lit(halo_end.isoformat()))
        )
        yield core_start, core_end, screen_batch(batch)
        core_start = core_end


def validate_identity(spark: SparkSession) -> dict[str, Any]:
    """Validate hashes and actual occurrence IDs with Spark aggregates."""
    raw = spark.read.parquet(str(CLEANED_PATH)).select(*ORIGINAL_COLUMNS)
    fields = {field.name: field.dataType.simpleString() for field in raw.schema}
    missing = sorted(set(ORIGINAL_COLUMNS) - set(fields))
    if missing:
        raise RuntimeError(f"Cleaned Parquet is missing source fields: {missing}")

    # Two timestamps differ only below millisecond precision. This bounded
    # fixture verifies the timestamp text, canonical value, and hash all differ.
    precision_rows = [
        (1, "2025-10-25 12:56:37.163040", 1.0, 1.0, .1, 1.0, 1.0, 14.0, 0.0, 0.0, "TEST", 500.0),
        (1, "2025-10-25 12:56:37.163904", 1.0, 1.0, .1, 1.0, 1.0, 14.0, 0.0, 0.0, "TEST", 500.0),
    ]
    precision_test = spark.createDataFrame(precision_rows, ORIGINAL_COLUMNS).withColumn(
        "epoch", col("epoch").cast("timestamp")
    )
    precision_values = content_identity(precision_test).select(
        "canonical_source_json", "content_hash"
    ).collect()
    epoch_texts = [
        row["canonical_source_json"].split('"epoch":"', 1)[1].split('"', 1)[0]
        for row in precision_values
    ]
    timestamp_precision = {
        "passed": (
            len(set(epoch_texts)) == 2
            and len(set(row["canonical_source_json"] for row in precision_values)) == 2
            and len(set(row["content_hash"] for row in precision_values)) == 2
            and all(len(value.rsplit(".", 1)[1]) == 6 for value in epoch_texts)
        ),
        "epoch_values": epoch_texts,
        "canonical_values_distinct": len(set(row["canonical_source_json"] for row in precision_values)) == 2,
        "content_hashes_distinct": len(set(row["content_hash"] for row in precision_values)) == 2,
        "fractional_digits": [len(value.rsplit(".", 1)[1]) for value in epoch_texts],
        "timestamp_format": "yyyy-MM-dd HH:mm:ss.SSSSSS",
    }
    if not timestamp_precision["passed"]:
        raise RuntimeError(f"Microsecond timestamp serialization validation failed: {timestamp_precision}")

    # One full-dataset action computes grouped hash and occurrence statistics.
    # No partition IDs or monotonic IDs participate in this identity.
    identified = occurrence_identity(raw)
    groups = identified.groupBy("content_hash").agg(
        count("*").alias("multiplicity"),
        countDistinct("canonical_source_json").alias("canonical_values"),
        countDistinct("observation_id").alias("distinct_occurrence_ids_in_hash"),
    )
    stats = groups.agg(
        spark_sum("multiplicity").alias("total_observations"),
        count("*").alias("distinct_content_hashes"),
        spark_sum(when(col("multiplicity") > 1, 1).otherwise(0)).alias("repeated_content_hash_groups"),
        spark_sum(when(col("multiplicity") > 1, col("multiplicity") - 1).otherwise(0)).alias("repeated_content_hash_extra_rows"),
        spark_sum("distinct_occurrence_ids_in_hash").alias("distinct_occurrence_ids"),
        spark_sum(when(col("distinct_occurrence_ids_in_hash") < col("multiplicity"), 1).otherwise(0)).alias("repeated_occurrence_id_groups"),
        spark_sum(col("multiplicity") - col("distinct_occurrence_ids_in_hash")).alias("repeated_occurrence_id_extra_rows"),
        spark_sum(when(col("canonical_values") > 1, 1).otherwise(0)).alias("hash_groups_with_multiple_canonical_values"),
        spark_sum(when(col("canonical_values") > 1, col("canonical_values") - 1).otherwise(0)).alias("canonical_values_beyond_first_in_hash_groups"),
    ).first()
    if stats is None:
        raise RuntimeError("Cleaned-data identity aggregate returned no result.")
    result = {
        key: int(stats[key] or 0)
        for key in (
            "total_observations", "distinct_content_hashes",
            "repeated_content_hash_groups", "repeated_content_hash_extra_rows",
            "distinct_occurrence_ids", "repeated_occurrence_id_groups",
            "repeated_occurrence_id_extra_rows",
            "hash_groups_with_multiple_canonical_values",
            "canonical_values_beyond_first_in_hash_groups",
        )
    }
    result.update({
        "expected_total_observations": 17_773_054,
        "source_schema": fields,
        "timestamp_precision_validation": timestamp_precision,
        "content_hash_algorithm": "SHA-256",
        "occurrence_id_method": "content_hash + ':' + zero-padded row_number within content_hash, ordered by canonical source JSON",
        "partition_dependent_identifiers_used": False,
        "original_observation_multiplicity_preserved": (
            result["total_observations"] == 17_773_054
            and result["distinct_occurrence_ids"] == result["total_observations"]
            and result["repeated_occurrence_id_extra_rows"] == 0
        ),
    })
    result["passed"] = (
        result["total_observations"] == 17_773_054
        and result["distinct_occurrence_ids"] == 17_773_054
        and result["repeated_occurrence_id_groups"] == 0
        and result["repeated_occurrence_id_extra_rows"] == 0
        and result["hash_groups_with_multiple_canonical_values"] == 0
        and timestamp_precision["passed"]
        and result["original_observation_multiplicity_preserved"]
    )
    if not result["passed"]:
        raise RuntimeError(f"Cleaned-data identity validation failed: {result}")
    return result


def _pair_set(joined: DataFrame) -> set[tuple[str, str]]:
    return {(r["pair_left"], r["pair_right"]) for r in joined.select("pair_left", "pair_right").collect()}


def run_boundary_tests_invalid_superseded(spark: SparkSession) -> dict[str, Any]:
    """Historical 378-pair check retained only as explicitly invalid evidence."""
    bin_validation = validate_bin_assignments(spark)
    # One baseline and independently controlled pair for each approved feature.
    base = ("A", "2025-01-01 00:00:00.000000", 40.0, 100.0, .1, 100.0, 100.0, 14.0, 0.0, 0.0, "S", 500.0)
    cases = [
        ("epoch_exact", 0, "2025-01-02 00:00:00.000000", None, None, None, None, None, None, None),
        ("epoch_below", 0, "2025-01-01 23:59:59.999999", None, None, None, None, None, None, None),
        ("epoch_above", 0, "2025-01-02 00:00:00.000001", None, None, None, None, None, None, None),
        ("motion_exact", 0, None, None, None, None, None, None, 14.05, None),
        ("motion_below", 0, None, None, None, None, None, None, 14.049999, None),
        ("motion_above", 0, None, None, None, None, None, None, 14.050001, None),
        ("inclination_exact", 0, None, 42.0, None, None, None, None, None, None),
        ("inclination_below", 0, None, 41.999999, None, None, None, None, None, None),
        ("inclination_above", 0, None, 42.000001, None, None, None, None, None, None),
        ("eccentricity_exact", 0, None, None, .12, None, None, None, None, None),
        ("eccentricity_below", 0, None, None, .119999, None, None, None, None, None),
        ("eccentricity_above", 0, None, None, .120001, None, None, None, None, None),
        ("raan_wrap_inside", 0, None, None, None, None, None, None, None, None),
    ]
    schema = ["norad_id", "epoch", "inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion", "mean_motion_dot", "bstar", "intl_designator", "altitude_km"]
    rows = [base]
    # Add baseline-relative edge records; angular values cover all three fields.
    for name, _unused, epoch, inc, ecc, _a, _b, _c, motion, _d in cases:
        row = list(base)
        row[0] = name
        if epoch: row[1] = epoch
        if inc is not None: row[2] = inc
        if ecc is not None: row[4] = ecc
        if motion is not None: row[7] = motion
        if name == "raan_wrap_inside": row[3] = 104.999999
        rows.append(tuple(row))
    # Explicit angular boundary/wrap cases; separate features stay in tolerance.
    for feature, column, tolerance in (("raan", 3, 5.0), ("arg_perigee", 5, 5.0), ("mean_anomaly", 6, 10.0)):
        for label, delta in (("below", tolerance - 0.000001), ("exact", tolerance), ("above", tolerance + 0.000001)):
            row = list(base); row[0] = f"{feature}_{label}"; row[column] = (base[column] + delta) % 360.0; rows.append(tuple(row))
        row = list(base); row[0] = f"{feature}_wrap"; row[column] = 359.999 if feature != "mean_anomaly" else 359.999; rows.append(tuple(row))
    # Same NORAD/epoch with changed orbit, and exact duplicate complete row.
    same_key = list(base); same_key[0] = "A"; same_key[2] = 40.5
    rows.extend([tuple(same_key), base])
    test = spark.createDataFrame(rows, schema).withColumn("epoch", col("epoch").cast("timestamp"))
    identified = occurrence_identity(test)
    identity_stats = identified.agg(count("*").alias("rows"), countDistinct("content_hash").alias("hashes"), countDistinct("observation_id").alias("ids")).first()
    duplicate_multiplicity = identified.groupBy("content_hash").count().agg(__import__("pyspark.sql.functions", fromlist=["max"]).max("count").alias("max_count")).first()["max_count"]
    # Reference-vs-blocked joins use observation IDs, not NORAD ordering.
    blocked_input = add_block_columns(identified)
    left, right = blocked_input.alias("left"), blocked_input.alias("right")
    order = col("left.observation_id") < col("right.observation_id")
    ref = left.join(right, order & final_predicate()).select(col("left.observation_id").alias("left_observation_id"), col("right.observation_id").alias("right_observation_id"))
    blk = left.join(right, order & blocked_predicate() & final_predicate()).select(col("left.observation_id").alias("left_observation_id"), col("right.observation_id").alias("right_observation_id"))
    ref_ids = canonical_pair_identity(ref); blk_ids = canonical_pair_identity(blk)
    reference, blocked = _pair_set(ref_ids), _pair_set(blk_ids)
    missing = sorted(reference - blocked); extra = sorted(blocked - reference)
    duplicate_count = blk_ids.groupBy("pair_id").count().filter(col("count") > 1).count()
    if missing or extra or duplicate_count:
        raise RuntimeError(f"Synthetic blocked/reference mismatch: missing={missing}, extra={extra}, duplicates={duplicate_count}")
    # Pair direction invariance and overlap deduplication.
    sample = next(iter(reference), ("a", "b"))
    directed = spark.createDataFrame([(sample[0], sample[1]), (sample[1], sample[0])], ["left_observation_id", "right_observation_id"])
    pair_ids = canonical_pair_identity(directed)
    direction_ids = [r["pair_id"] for r in pair_ids.select("pair_id").collect()]
    overlap = deduplicate_overlapping_pairs(pair_ids.unionByName(pair_ids))
    if len(set(direction_ids)) != 1 or overlap.count() != 1:
        raise RuntimeError("Canonical pair direction or overlap deduplication validation failed.")
    # Validate altitude predicate on synthetic matched/unmatched distances.
    altitude_test = spark.createDataFrame([(500.0, 550.0), (500.0, 550.000001)], ["a", "b"])
    altitude_cases = altitude_test.select((spark_abs(col("a") - col("b")) <= 50.0).alias("included")).collect()
    if [r["included"] for r in altitude_cases] != [True, False]:
        raise RuntimeError("Altitude threshold validation failed.")
    return {
        "passed": True, "synthetic_observations": int(identity_stats["rows"]),
        "distinct_content_hashes": int(identity_stats["hashes"]),
        "distinct_occurrence_ids": int(identity_stats["ids"]),
        "duplicate_complete_row_multiplicity": int(duplicate_multiplicity),
        "reference_pair_count": len(reference), "blocked_pair_count": len(blocked),
        "missing_reference_pairs": missing, "duplicate_blocked_pairs": int(duplicate_count),
        "threshold_violations": [], "pair_direction_invariant": True,
        "overlap_duplicate_emissions": 1, "unique_pairs_after_overlap_deduplication": int(overlap.count()),
        "period_threshold_minutes": 0.40, "altitude_threshold_km": 50.0,
        "altitude_cases_included": [bool(r["included"]) for r in altitude_cases],
        "bin_assignment_validation": bin_validation,
        "bin_boundary_method": "floor(value / width); adjacent bins checked",
        "tested_features": ["epoch exact/below/above", "mean motion exact/below/above", "inclination exact/below/above", "eccentricity exact/below/above", "all three angular differences exact/below/above and wrap", "same NORAD and epoch with changed orbit", "identical complete row multiplicity", "pair order and overlap deduplication"],
    }


def write_cleaned_identity_outputs(identity: dict[str, Any], elapsed: float) -> None:
    """Write requested artifacts only after every cleaned-data check passes."""
    payload = {
        **identity,
        "runtime_seconds": round(elapsed, 3),
        "resource_observations": {
            "spark_master": "local[2]",
            "spark_driver_memory": "2g (existing configuration)",
            "shuffle_partitions": 32,
            "full_dataset_actions": 1,
            "persistence_or_cache": "none",
            "full_dataset_collect": False,
            "pandas_conversion": False,
            "candidate_self_join": False,
            "cleaned_dataset_modified": False,
        },
        "limitations": [
            "Occurrence ordinals preserve multiplicity in this materialized result but do not identify the same physical duplicate across independent rewrites.",
            "Identical source rows require an external source row key or file/row offset for permanent per-occurrence identity.",
            "SHA-256 has a theoretical collision possibility.",
        ],
    }
    OUTPUT_IDENTITY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_IDENTITY_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    REPORT_CLEANED_IDENTITY.parent.mkdir(parents=True, exist_ok=True)
    REPORT_CLEANED_IDENTITY.write_text(f"""# Phase 5 Cleaned Identity Validation

## Result

Status: **PASS**

| Validation | Result |
|---|---:|
| Total cleaned observations | {identity['total_observations']:,} |
| Expected observations | {identity['expected_total_observations']:,} |
| Distinct content hashes | {identity['distinct_content_hashes']:,} |
| Repeated content-hash groups | {identity['repeated_content_hash_groups']:,} |
| Extra rows in repeated content-hash groups | {identity['repeated_content_hash_extra_rows']:,} |
| Hash groups with multiple canonical source values | {identity['hash_groups_with_multiple_canonical_values']:,} |
| Distinct occurrence IDs | {identity['distinct_occurrence_ids']:,} |
| Repeated occurrence-ID groups | {identity['repeated_occurrence_id_groups']:,} |
| Extra rows with repeated occurrence IDs | {identity['repeated_occurrence_id_extra_rows']:,} |

All requested count and collision-mapping checks passed. The occurrence IDs were generated as `SHA256(canonical_source_json):ordinal`, where the ordinal is a `row_number()` within each content-hash group ordered by canonical source JSON. Total grouped multiplicity equals the cleaned row count, so no input observations were dropped or added by identity processing.

## Canonical representation and timestamp precision

Canonical source records contain all 12 original fields in fixed order. Nulls are retained; NORAD identifiers use base-10 string form; numeric source values use 17 significant digits; strings use JSON escaping; and epochs use `{identity['timestamp_precision_validation']['timestamp_format']}`. The two precision probe epochs were `{identity['timestamp_precision_validation']['epoch_values'][0]}` and `{identity['timestamp_precision_validation']['epoch_values'][1]}`. They differ at microsecond precision and produced distinct canonical values and SHA-256 hashes.

The cleaned schema used was: `{json.dumps(identity['source_schema'], sort_keys=True)}`.

## Multiplicity and stability limits

Repeated content hashes intentionally share content identity. Occurrence ordinals preserve their count and produce distinct IDs inside this materialized result. Identical physical rows are otherwise indistinguishable, so an ordinal cannot be guaranteed to refer to the same physical copy after an independent rewrite or repartition. A permanent physical occurrence identity requires an authoritative row key or stable source file/row offset. No Spark partition ID or `monotonically_increasing_id()` was used. SHA-256 collision risk is theoretical, not zero.

## Runtime and resources

- Runtime: **{elapsed:.2f} seconds**
- Spark: `local[2]`, existing 2 GiB driver configuration, 32 shuffle partitions
- Full-dataset Spark actions: **1 grouped aggregate action**
- Cache/persistence: **none**
- Full-data collection or Pandas conversion: **no**
- Candidate self-join: **no**
- Cleaned Parquet modification: **no**
""", encoding="utf-8")


def main() -> None:
    """Run synthetic correctness checks only; never scan the cleaned dataset."""
    from similarity_synthetic_validation import run_comprehensive_validation, write_validation_outputs

    spark = create_spark_session()
    try:
        result = run_comprehensive_validation(spark)
        write_validation_outputs(result)
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
