"""Small deterministic synthetic validation for Phase 5 screening logic."""

from __future__ import annotations

import json
import math
import time
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import abs as spark_abs, col, lit
from pyspark.sql.functions import struct

from similarity_pilot import (
    ORIGINAL_COLUMNS, THRESHOLDS, add_block_columns,
    altitude_constrained_predicate, canonical_pair_identity,
    deduplicate_overlapping_pairs, final_predicate, iter_temporal_batches,
    occurrence_identity, screen_batch, unique_object_pairs,
    validate_bin_assignments,
)
from similarity_preflight import NUMERIC_COMPARISON_DECIMAL_TYPE, NUMERIC_COMPARISON_QUANTUM

ROOT = Path(__file__).resolve().parents[1]
RESULT_JSON = ROOT / "visualizations" / "similarity_analysis" / "synthetic_candidate_validation.json"
THRESHOLD_JSON = ROOT / "visualizations" / "similarity_analysis" / "threshold_configuration.json"
CORRECTION_REPORT = ROOT / "logs" / "similarity_candidate_engine_correction_report.md"
VALIDATION_REPORT = ROOT / "logs" / "similarity_comprehensive_validation_report.md"


def _angle_delta(a: float, b: float) -> Decimal:
    a, b = _decimal_value(a) % Decimal("360"), _decimal_value(b) % Decimal("360")
    direct = abs(a - b)
    return min(direct, Decimal("360") - direct)


def _decimal_value(value: Any) -> Decimal:
    """Mirror the Spark DecimalType(20,15) cast using HALF_UP semantics."""
    return Decimal(str(value)).quantize(NUMERIC_COMPARISON_QUANTUM, rounding=ROUND_HALF_UP)


def _reference_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Independent Python predicate, intentionally not using Spark expressions."""
    if a["norad_id"] == b["norad_id"]:
        return False
    n1, n2 = _decimal_value(a["mean_motion"]), _decimal_value(b["mean_motion"])
    if n1 <= 0 or n2 <= 0:
        return False
    if abs((a["epoch"] - b["epoch"]).total_seconds()) > THRESHOLDS["epoch_window_days"] * 86400:
        return False
    if abs(n1 - n2) > Decimal(str(THRESHOLDS["mean_motion_difference_revolutions_per_day"])):
        return False
    with localcontext() as context:
        context.prec = 50
        period_difference = abs(Decimal(1440) / n1 - Decimal(1440) / n2)
    if period_difference > Decimal(str(THRESHOLDS["period_difference_minutes"])):
        return False
    if abs(_decimal_value(a["inclination"]) - _decimal_value(b["inclination"])) > Decimal(str(THRESHOLDS["inclination_difference_degrees"])):
        return False
    if abs(_decimal_value(a["eccentricity"]) - _decimal_value(b["eccentricity"])) > Decimal(str(THRESHOLDS["eccentricity_difference"])):
        return False
    for name, threshold in (
        ("raan", THRESHOLDS["raan_circular_difference_degrees"]),
        ("arg_perigee", THRESHOLDS["arg_perigee_circular_difference_degrees"]),
        ("mean_anomaly", THRESHOLDS["mean_anomaly_circular_difference_degrees"]),
    ):
        if _angle_delta(float(a[name]), float(b[name])) > Decimal(str(threshold)):
            return False
    return True


def _base_record(norad_id: int, name: str, epoch: datetime) -> dict[str, Any]:
    return {
        "norad_id": norad_id, "epoch": epoch, "inclination": 40.0,
        "raan": 100.0, "eccentricity": 0.1, "arg_perigee": 100.0,
        "mean_anomaly": 100.0, "mean_motion": 14.0,
        "mean_motion_dot": 0.0, "bstar": 0.0,
        "intl_designator": name, "altitude_km": 500.0,
    }


def _make_pair(case: str, field: str, value: Any, base_time: datetime,
               expected: bool, rows: list[dict[str, Any]], expected_by_case: dict[str, bool]) -> None:
    left = _base_record(10_000 + len(expected_by_case) * 2, f"{case}-L", base_time)
    right = _base_record(10_001 + len(expected_by_case) * 2, f"{case}-R", base_time)
    if field == "epoch_seconds":
        right["epoch"] = base_time + timedelta(seconds=float(value))
    elif field == "period_delta":
        left["mean_motion"] = 1.0
        right["mean_motion"] = 1440.0 / (1440.0 - float(value))
    elif field == "mean_motion_delta":
        right["mean_motion"] += float(value)
    elif field == "mean_motion_pair":
        left["mean_motion"], right["mean_motion"] = map(float, value)
    elif field in {"inclination", "eccentricity", "raan", "arg_perigee", "mean_anomaly"}:
        right[field] = value
    elif field == "mean_motion_absolute":
        right["mean_motion"] = float(value)
    elif field == "left_mean_motion_absolute":
        left["mean_motion"] = float(value)
    elif field == "both_mean_motion_absolute":
        left["mean_motion"] = right["mean_motion"] = float(value)
    elif field == "wrap_raan":
        left["raan"], right["raan"] = value
    elif field == "negative_boundary":
        left["inclination"], right["inclination"] = value
        left["eccentricity"], right["eccentricity"] = (-.000001, .000001)
    else:
        raise ValueError(f"Unknown synthetic field {field}")
    left["_test_case"] = right["_test_case"] = case
    rows.extend((left, right))
    expected_by_case[case] = expected


def _python_pair_set(records: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_case.setdefault(record["_test_case"], []).append(record)
    pairs: set[tuple[str, str, str]] = set()
    for case, case_rows in by_case.items():
        for index, left in enumerate(case_rows):
            for right in case_rows[index + 1:]:
                if _reference_match(left, right):
                    lo, hi = sorted((left["observation_id"], right["observation_id"]))
                    pairs.add((case, lo, hi))
    return pairs


def _spark_pair_set(frame: DataFrame) -> set[tuple[str, str, str]]:
    return {
        (row["_test_case"], row["pair_left"], row["pair_right"])
        for row in frame.select("_test_case", "pair_left", "pair_right").collect()
    }


def _unblocked_reference_join(dataframe: DataFrame) -> DataFrame:
    """Small-fixture-only all-pairs reference, never used on real data."""
    left, right = dataframe.alias("left"), dataframe.alias("right")
    conditions = (
        (col("left.observation_id") < col("right.observation_id"))
        & (col("left.norad_id") != col("right.norad_id"))
        & final_predicate()
        & (col("left._test_case") == col("right._test_case"))
    )
    pairs = left.join(right, conditions).select(
        col("left._test_case").alias("_test_case"),
        col("left.norad_id").alias("norad_id_left"),
        col("right.norad_id").alias("norad_id_right"),
        col("left.observation_id").alias("left_observation_id"),
        col("right.observation_id").alias("right_observation_id"),
        col("left.epoch").alias("epoch_left"),
        col("right.epoch").alias("epoch_right"),
    )
    return canonical_pair_identity(pairs)


def _precision_diagnostic(spark: SparkSession) -> dict[str, Any]:
    """Capture pre-correction double errors and controlled-decimal expressions."""
    period_right = 1440.0 / (1440.0 - 0.4)
    rows = [("mean_motion", 14.0, 14.05), ("period", 1.0, period_right)]
    values = spark.createDataFrame(rows, ["case", "n_left", "n_right"])
    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
    n_left_d = col("n_left").cast(decimal_type)
    n_right_d = col("n_right").cast(decimal_type)
    d1440 = lit(Decimal("1440")).cast(decimal_type)
    d05 = lit(Decimal("0.05")).cast(decimal_type)
    d04 = lit(Decimal("0.40")).cast(decimal_type)
    probe_df = values.select(
        "case", "n_left", "n_right",
        spark_abs(col("n_left")-col("n_right")).alias("double_motion_difference"),
        (spark_abs(col("n_left")-col("n_right"))-lit(.05)).alias("double_motion_delta_from_limit"),
        spark_abs(lit(1440.0)/col("n_left")-lit(1440.0)/col("n_right")).alias("double_period_difference"),
        (spark_abs(lit(1440.0)/col("n_left")-lit(1440.0)/col("n_right"))-lit(.4)).alias("double_period_delta_from_limit"),
        spark_abs(n_left_d-n_right_d).alias("decimal_motion_difference"),
        spark_abs(d1440/n_left_d-d1440/n_right_d).alias("decimal_period_difference"),
        (spark_abs(n_left_d-n_right_d)<=d05).alias("decimal_motion_at_limit_passes"),
        (spark_abs(d1440/n_left_d-d1440/n_right_d)<=d04).alias("decimal_period_at_limit_passes"),
    )
    probed = probe_df.collect()
    return {
        "input_schema": values.schema.simpleString(),
        "expression_schema": probe_df.schema.simpleString(),
        "decimal_type": decimal_type.simpleString(),
        "intermediate_expressions": {
            "mean_motion_double": "abs(left_motion - right_motion)",
            "period_double": "abs(1440.0 / left_motion - 1440.0 / right_motion)",
            "mean_motion_decimal": "abs(cast(left_motion as decimal(20,15)) - cast(right_motion as decimal(20,15)))",
            "period_decimal": "abs(cast(1440 as decimal(20,15))/left_motion_decimal - cast(1440 as decimal(20,15))/right_motion_decimal)",
        },
        "configured_scientific_thresholds": {
            "mean_motion_revolutions_per_day": THRESHOLDS["mean_motion_difference_revolutions_per_day"],
            "period_minutes": THRESHOLDS["period_difference_minutes"],
        },
        "spark_values": [
            {
                "case": r["case"],
                "left_mean_motion": r["n_left"],
                "right_mean_motion": r["n_right"],
                "double_motion_difference": r["double_motion_difference"],
                "double_motion_delta_from_threshold": r["double_motion_delta_from_limit"],
                "double_period_difference_minutes": r["double_period_difference"],
                "double_period_delta_from_threshold": r["double_period_delta_from_limit"],
                "decimal_motion_difference": str(r["decimal_motion_difference"]),
                "decimal_period_difference_minutes": str(r["decimal_period_difference"]),
                "decimal_motion_passes": bool(r["decimal_motion_at_limit_passes"]),
                "decimal_period_passes": bool(r["decimal_period_at_limit_passes"]),
            }
            for r in probed
        ],
        "pre_correction_causes": {
            "mean_motion": "DoubleType subtraction produced 0.05000000000000071, 7.077671781985373e-16 above 0.05.",
            "period": "DoubleType reciprocal subtraction produced 0.40000000000009095, 9.092726571680032e-14 above 0.40; separate from the mean-motion subtraction error.",
        },
    }


def run_comprehensive_validation(spark: SparkSession) -> dict[str, Any]:
    started = time.perf_counter()
    precision_diagnostic = _precision_diagnostic(spark)
    base_time = datetime(2025, 1, 1)
    rows: list[dict[str, Any]] = []
    expected_by_case: dict[str, bool] = {}
    edge = 1e-6

    specs = [
        ("epoch", "epoch_seconds", 86400.0, [86400-edge, 86400, 86400+edge], [True, True, False], lambda v: v),
        ("inclination", "inclination", 2.0, [40+2-edge, 42.0, 40+2+edge], [True, True, False], lambda v: v),
        ("eccentricity", "eccentricity", .02, [.1+.02-edge, .12, .1+.02+edge], [True, True, False], lambda v: v),
        ("mean_motion", "mean_motion_delta", .05, [.05-edge, .05, .05+edge], [True, True, False], lambda v: v),
        ("period", "period_delta", .40, [.40-edge, .40, .40+edge], [True, True, False], lambda v: v),
    ]
    for feature, field, _threshold, values, outcomes, convert in specs:
        for label, value, outcome in zip(("below", "exact", "above"), values, outcomes):
            case = f"{feature}_{label}"
            _make_pair(case, field, convert(value), base_time, outcome, rows, expected_by_case)
    for case, field, value, outcome in (
        ("mean_motion_clearly_above", "mean_motion_delta", .051, False),
        ("mean_motion_zero_difference", "mean_motion_delta", 0.0, True),
        ("period_clearly_above", "period_delta", .401, False),
        ("period_zero_difference", "period_delta", 0.0, True),
        ("invalid_left_motion", "left_mean_motion_absolute", 0.0, False),
    ):
        _make_pair(case, field, value, base_time, outcome, rows, expected_by_case)
    # At this exact project-defined bin boundary, binary floor division used
    # to place 13.45 in bin 268 and 13.50 in bin 270. Decimal-aligned bins must
    # keep this valid <=0.05 rev/day and <=0.40 minute pair reachable.
    _make_pair(
        "mean_motion_decimal_bin_boundary",
        "mean_motion_pair",
        (13.45, 13.50),
        base_time,
        True,
        rows,
        expected_by_case,
    )
    for feature, threshold in (
        ("raan", THRESHOLDS["raan_circular_difference_degrees"]),
        ("arg_perigee", THRESHOLDS["arg_perigee_circular_difference_degrees"]),
        ("mean_anomaly", THRESHOLDS["mean_anomaly_circular_difference_degrees"]),
    ):
        for label, delta, outcome in (("below", threshold-edge, True), ("exact", threshold, True), ("above", threshold+edge, False)):
            case = f"{feature}_{label}"
            _make_pair(case, feature, 100.0+delta, base_time, outcome, rows, expected_by_case)
    for case, pair in (
        ("wrap_359_1", (359.0, 1.0)),
        ("negative_angle", (-1.0, 359.0)),
        ("over_360_angle", (721.0, 1.0)),
    ):
        _make_pair(case, "wrap_raan", pair, base_time, True, rows, expected_by_case)
    for invalid_motion in (0.0, -1.0):
        case = f"invalid_motion_{invalid_motion}"
        _make_pair(case, "mean_motion_absolute", invalid_motion, base_time, False, rows, expected_by_case)
    for case, field, value in (
        ("invalid_left_zero", "left_mean_motion_absolute", 0.0),
        ("invalid_left_negative", "left_mean_motion_absolute", -1.0),
        ("invalid_right_zero", "mean_motion_absolute", 0.0),
        ("invalid_right_negative", "mean_motion_absolute", -1.0),
        ("both_invalid_zero", "both_mean_motion_absolute", 0.0),
        ("both_invalid_negative", "both_mean_motion_absolute", -1.0),
    ):
        _make_pair(case, field, value, base_time, False, rows, expected_by_case)
    _make_pair("negative_boundary_bins", "negative_boundary", (-.000001, .000001), base_time, True, rows, expected_by_case)

    # Repeated (NORAD, epoch) rows with changed values must remain available;
    # same-object pairs are excluded while both records can pair externally.
    repeated_case = "repeated_norad_epoch"
    repeated_a = _base_record(70_000, "repeat-a", base_time)
    repeated_b = _base_record(70_000, "repeat-b", base_time); repeated_b["inclination"] = 40.5
    external = _base_record(70_001, "external", base_time)
    for record in (repeated_a, repeated_b, external):
        record["_test_case"] = repeated_case
        rows.append(record)
    # Two identical complete rows exercise multiplicity occurrence IDs.
    identical = _base_record(80_000, "identical", base_time)
    identical["_test_case"] = "identical_duplicate"
    rows.extend((dict(identical), dict(identical)))

    input_df = spark.createDataFrame(rows).withColumn("epoch", col("epoch").cast("timestamp"))
    identified = occurrence_identity(input_df)
    synthetic_records = [r.asDict(recursive=True) for r in identified.collect()]
    python_reference = _python_pair_set(synthetic_records)
    spark_unblocked = _spark_pair_set(_unblocked_reference_join(identified))
    spark_blocked_frame = screen_batch(identified, use_blocking=True)
    spark_blocked = _spark_pair_set(spark_blocked_frame)
    if python_reference != spark_unblocked or python_reference != spark_blocked:
        raise RuntimeError(
            "Blocked/unblocked/reference set mismatch: "
            f"python-unblocked missing={sorted(python_reference-spark_unblocked)[:8]}, "
            f"python-blocked missing={sorted(python_reference-spark_blocked)[:8]}, "
            f"unexpected={sorted(spark_blocked-python_reference)[:8]}"
        )

    # Assert the intended L/R pair by its occurrence IDs. Case-level membership
    # can be satisfied by an unrelated pair if a fixture accidentally contains
    # extra observations with the same _test_case value.
    rows_by_case: dict[str, list[dict[str, Any]]] = {}
    for record in synthetic_records:
        rows_by_case.setdefault(record["_test_case"], []).append(record)
    intended_pairs: dict[str, tuple[str, str]] = {}
    for case in expected_by_case:
        case_rows = rows_by_case[case]
        left_row = next(r for r in case_rows if r["intl_designator"] == f"{case}-L")
        right_row = next(r for r in case_rows if r["intl_designator"] == f"{case}-R")
        intended_pairs[case] = tuple(sorted((left_row["observation_id"], right_row["observation_id"])))
    actual_cases = {
        case: (case, *intended_pairs[case]) in spark_blocked
        for case in expected_by_case
    }
    failed_assertions = {
        case: {"expected": expected, "actual": actual_cases.get(case)}
        for case, expected in expected_by_case.items()
        if actual_cases.get(case) != expected
    }
    if failed_assertions:
        raise RuntimeError(f"Positive/negative threshold assertions failed: {failed_assertions}")

    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in synthetic_records:
        by_case.setdefault(row["_test_case"], []).append(row)
    if len(by_case["identical_duplicate"]) != 2 or len({r["observation_id"] for r in by_case["identical_duplicate"]}) != 2:
        raise RuntimeError("Identical complete row multiplicity was not preserved.")
    if len(by_case[repeated_case]) != 3 or sum(p[0] == repeated_case for p in spark_blocked) != 2:
        raise RuntimeError("Repeated NORAD/epoch observations were dropped or same-object pairs retained.")
    if unique_object_pairs(spark_blocked_frame).filter(col("norad_id_a") == col("norad_id_b")).count() != 0:
        raise RuntimeError("Same-NORAD object pair appeared in object aggregation.")

    altitude_rows = []
    for case, delta in (("alt_below", 50-edge), ("alt_exact", 50.0), ("alt_above", 50+edge), ("alt_primary_only", 100.0)):
        a, b = _base_record(91_000, f"{case}-a", base_time), _base_record(91_001, f"{case}-b", base_time)
        b["altitude_km"] += delta
        a["_test_case"] = b["_test_case"] = case
        altitude_rows.extend((a, b))
    altitude_input = occurrence_identity(spark.createDataFrame(altitude_rows).withColumn("epoch", col("epoch").cast("timestamp")))
    altitude_primary = _spark_pair_set(screen_batch(altitude_input, use_blocking=True))
    altitude_secondary = _spark_pair_set(
        screen_batch(altitude_input, use_blocking=True, altitude_constrained=True)
    )
    secondary_cases = {pair[0] for pair in altitude_secondary}
    expected_secondary = {"alt_below", "alt_exact"}
    if {p[0] for p in altitude_primary} != {"alt_below", "alt_exact", "alt_above", "alt_primary_only"} or secondary_cases != expected_secondary:
        raise RuntimeError(f"Altitude primary/secondary validation failed: primary={altitude_primary}, secondary={secondary_cases}")

    # Both direction permutations must have the same pair components and ID.
    sample = next(iter(python_reference))
    directions = spark.createDataFrame(
        [(sample[1], sample[2]), (sample[2], sample[1])],
        ["left_observation_id", "right_observation_id"],
    )
    direction_rows = canonical_pair_identity(directions).select("pair_left", "pair_right", "pair_id").collect()
    if len({r["pair_id"] for r in direction_rows}) != 1 or direction_rows[0]["pair_left"] != direction_rows[1]["pair_left"]:
        raise RuntimeError("Canonical pair identity is not direction independent.")

    # A pair spanning two adjacent core days emits twice through one-day halos.
    batch_a = _base_record(92_000, "batch-a", datetime(2025, 3, 1))
    batch_b = _base_record(92_001, "batch-b", datetime(2025, 3, 2))
    batch_a["_test_case"] = batch_b["_test_case"] = "batch_boundary"
    batch_data = occurrence_identity(spark.createDataFrame([batch_a, batch_b]).withColumn("epoch", col("epoch").cast("timestamp")))
    batch_outputs = []
    raw_emissions = 0
    for _core_start, _core_end, batch_output in iter_temporal_batches(
        batch_data, date(2025, 3, 1), date(2025, 3, 3), batch_days=1
    ):
        count_in_batch = batch_output.count()
        raw_emissions += count_in_batch
        batch_outputs.append(batch_output)
    if not batch_outputs:
        raise RuntimeError("Temporal batch iterator produced no outputs.")
    unioned = batch_outputs[0]
    for batch_output in batch_outputs[1:]:
        unioned = unioned.unionByName(batch_output)
    unique_output = deduplicate_overlapping_pairs(unioned)
    final_ids = [row["pair_id"] for row in unique_output.select("pair_id").collect()]
    duplicate_overlap_emissions = raw_emissions - len(final_ids)
    if raw_emissions != 2 or duplicate_overlap_emissions != 1 or len(final_ids) != 1:
        raise RuntimeError(f"Batch overlap failed: raw={raw_emissions}, duplicates={duplicate_overlap_emissions}, unique={len(final_ids)}")

    bins = validate_bin_assignments(spark)
    thresholds = {
        key: value for key, value in THRESHOLDS.items()
        if key not in {"pilot_limit_observation_pairs"}
    }
    return {
        "status": "PASS",
        "previous_378_pair_test": "INVALID/SUPERSEDED",
        "synthetic_observation_count": len(synthetic_records),
        "numerical_precision_diagnostic": precision_diagnostic,
        "numeric_comparison_strategy": {
            "method": "Cast source numeric operands to DecimalType(20,15), then compare against exact Decimal thresholds.",
            "rounding": "HALF_UP",
            "decimal_quantum": str(NUMERIC_COMPARISON_QUANTUM),
            "maximum_single_operand_quantization": "0.5e-15 in the field's units",
            "maximum_pairwise_difference_quantization": "1e-15 in the field's units",
            "extra_scientific_threshold_epsilon": 0,
            "scientific_thresholds_changed": False,
            "period_expression": "abs(Decimal(1440)/left_motion - Decimal(1440)/right_motion)",
        },
        "threshold_assertions": {
            "all_below_exact_above_cases_passed": True,
            "results": {case: {"expected": expected, "actual": actual_cases[case]} for case, expected in expected_by_case.items()},
            "positive_assertions": sum(expected_by_case.values()),
            "negative_assertions": len(expected_by_case) - sum(expected_by_case.values()),
        },
        "normalization_cases": {"359_vs_1": True, "negative_angle": True, "greater_than_360": True},
        "invalid_mean_motion_rejected": True,
        "period_checked_independently": True,
        "altitude_secondary_only": {"primary_cases": sorted(p[0] for p in altitude_primary), "secondary_cases": sorted(secondary_cases)},
        "bin_assignment": bins,
        "actual_pair_block_compatibility": "PASS: blocked Spark set equals independent Python and unblocked Spark sets",
        "unblocked_reference_pair_count": len(spark_unblocked),
        "blocked_pair_count": len(spark_blocked),
        "missing_pairs": [],
        "unexpected_pairs": [],
        "same_norad_observations_excluded_as_pairs_but_retained_as_records": True,
        "identical_row_occurrence_count": len(by_case["identical_duplicate"]),
        "unique_object_pair_aggregation": "PASS",
        "canonical_pair_direction_independent": True,
        "batch_overlap": {"core_days": 1, "halo_days_each_side": 1, "raw_emissions": raw_emissions, "duplicate_overlap_emissions": duplicate_overlap_emissions, "final_unique_pairs": len(final_ids)},
        "project_defined_thresholds": thresholds,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "full_dataset_candidate_join_executed": False,
    }


def write_validation_outputs(result: dict[str, Any]) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    THRESHOLD_JSON.write_text(json.dumps(result["project_defined_thresholds"], indent=2) + "\n", encoding="utf-8")

    cases = result["threshold_assertions"]["results"]
    threshold_rows = []
    for feature in ("epoch", "inclination", "eccentricity", "raan", "arg_perigee", "mean_anomaly"):
        threshold_rows.append(
            f"| {feature} | {cases[f'{feature}_below']} | {cases[f'{feature}_exact']} | {cases[f'{feature}_above']} | — | — |"
        )
    for feature in ("mean_motion", "period"):
        threshold_rows.append(
            f"| {feature} | {cases[f'{feature}_below']} | {cases[f'{feature}_exact']} | {cases[f'{feature}_above']} | {cases[f'{feature}_clearly_above']} | {cases[f'{feature}_zero_difference']} |"
        )
    precision_rows = "\n".join(
        f"| {row['case']} | {row['double_motion_difference']:.17g} | {row['double_motion_delta_from_threshold']:.17g} | {row['double_period_difference_minutes']:.17g} | {row['double_period_delta_from_threshold']:.17g} | {row['decimal_motion_difference']} | {row['decimal_period_difference_minutes']} |"
        for row in result["numerical_precision_diagnostic"]["spark_values"]
    )
    CORRECTION_REPORT.write_text(f"""# Phase 5 Candidate Engine Correction Report

## Corrections

- Replaced generator-captured alias accessors with explicit left/right Spark columns in `final_predicate()` and `blocked_predicate()`.
- Normalized circular angles with modulo 360 before differences.
- Routed thresholds and bin widths through the central project-defined `THRESHOLDS` map.
- Replaced binary-double comparisons in the numeric final predicate with `DecimalType(20,15)` operands and exact Decimal threshold literals. The 0.05 rev/day and 0.40 minute scientific thresholds are unchanged; no extra epsilon is added.
- Added observation-level pair screening with same-NORAD exclusion, stable unordered observation pair IDs, and a separate unique NORAD-pair aggregation.
- Added a sequential temporal batch iterator with configurable core duration and one full day of overlap on both ends. Batch frames are yielded one at a time; consumers should persist bounded outputs and deduplicate by `pair_id`.
- Replaced the prior invalid 378-pair result with independent Python-reference and Spark comparisons.

## Scientific and execution boundaries

Results are labeled **orbital-similarity candidate pairs**. Thresholds are project-defined screening thresholds, not universal operational standards. No conjunction, close-approach, threat, or collision-risk inference is made. No collision probability or SGP4 calculation is implemented. No real-data candidate join or pilot ran; the previously estimated volume of about 161 billion observation pairs remains a material limit.

Validation status: **{result['status']}**. Synthetic runtime: **{result['elapsed_seconds']:.2f} seconds**.

## Numerical precision diagnosis and correction

Input schema: `{result['numerical_precision_diagnostic']['input_schema']}`. Double expression schema: `{result['numerical_precision_diagnostic']['expression_schema']}`. Before correction, mean-motion subtraction exceeded 0.05 by `7.077671781985373e-16`; period reciprocal subtraction exceeded 0.40 by `9.092726571680032e-14`. These are distinct DoubleType subtraction and reciprocal-subtraction errors. Decimal probe type: `{result['numerical_precision_diagnostic']['decimal_type']}`.

| Probe | Double motion difference | Delta vs 0.05 | Double period difference | Delta vs 0.40 | Decimal motion difference | Decimal period difference |
|---|---:|---:|---:|---:|---:|---:|
{precision_rows}

DecimalType(20,15) quantizes operands to a `1e-15` field-unit grid using HALF_UP, so maximum input rounding is 0.5e-15 per operand and maximum pairwise difference quantization is 1e-15. This is a computational representation bound, not a threshold increase. No separate tolerance is added to the scientific thresholds.
""", encoding="utf-8")
    VALIDATION_REPORT.write_text(f"""# Phase 5 Comprehensive Synthetic Validation Report

## Overall status

**{result['status']}**. Previous 378-pair test: **INVALID/SUPERSEDED** because the alias defect made its reference comparison vacuous.

## Independent threshold assertions

| Feature | Just below passes | Exact passes | Just above fails | Clearly above fails | Zero difference passes |
|---|---:|---:|---:|---:|---:|
{chr(10).join(threshold_rows)}

- Positive assertions: **{result['threshold_assertions']['positive_assertions']}**
- Negative assertions: **{result['threshold_assertions']['negative_assertions']}**
- Normalized wrap cases (359°/1°, negative, >360°): **PASS**
- Invalid/non-positive motion: **rejected**
- Period delta: **tested independently** from mean-motion limit
- Mean-motion and period: **also tested at clearly-above and zero-difference values**
- Altitude secondary condition: **PASS**, primary remains altitude-independent

## Blocking and pair comparison

- Independent Python reference pairs: **{result['unblocked_reference_pair_count']}**
- Spark unblocked pairs: **{result['unblocked_reference_pair_count']}**
- Spark blocked pairs: **{result['blocked_pair_count']}**
- Missing reference pairs: **{result['missing_pairs']}**
- Unexpected blocked pairs: **{result['unexpected_pairs']}**
- Actual two-record block compatibility: **{result['actual_pair_block_compatibility']}**
- Linear exact/neighboring/negative bin assignment: **{result['bin_assignment']['passed']}**
- Circular bin wrap assignment: **{result['bin_assignment']['angular_wrap_360_to_zero']}**
- Same-NORAD records retained, same-object pairs excluded: **{result['same_norad_observations_excluded_as_pairs_but_retained_as_records']}**
- Identical complete row occurrences: **{result['identical_row_occurrence_count']}**
- Canonical direction independent pair IDs: **{result['canonical_pair_direction_independent']}**
- Separate unique NORAD object pairs: **{result['unique_object_pair_aggregation']}**

## Temporal overlap

One-day core batches, one-day halo on both sides: raw emissions **{result['batch_overlap']['raw_emissions']}**, duplicate overlap emissions **{result['batch_overlap']['duplicate_overlap_emissions']}**, final unique pairs **{result['batch_overlap']['final_unique_pairs']}**.

## Runtime, resources, and limitations

- Synthetic runtime: **{result['elapsed_seconds']:.2f} seconds**.
- Synthetic observations: **{result['synthetic_observation_count']}**.
- Numeric comparisons use DecimalType(20,15), HALF_UP conversion, maximum per-operand quantization of 0.5e-15, and no scientific-threshold epsilon.
- Spark used the existing `local[2]`, 2 GiB driver and 32 shuffle partitions.
- Only small deterministic synthetic fixtures ran. No cleaned dataset scan, candidate join, Pandas conversion, or caching ran.
- The prior preflight estimate remains approximately **161 billion observation-pair combinations**; this implementation is not approved for full-data execution.
- Occurrence ordinals are local to a materialization. Identical physical rows cannot retain permanent copy-specific identity without an authoritative source key or row offset.
- SHA-256 has theoretical collision risk.

## PASS/FAIL categories

| Category | Result |
|---|---|
| Predicate thresholds and positive/negative assertions | PASS |
| Mean-motion/period numeric precision diagnosis and exact boundaries | PASS |
| Angle normalization and circular boundary handling | PASS |
| Period and altitude separation | PASS |
| Linear/circular bin assignments and real pair compatibility | PASS |
| Blocked versus unblocked independent reference equality | PASS |
| Repeated observations and same-NORAD treatment | PASS |
| Pair identity and batch overlap deduplication | PASS |
| Full-data candidate execution safety | NOT RUN by authorization boundary |
""", encoding="utf-8")


def main() -> None:
    from similarity_preflight import create_spark_session
    spark = create_spark_session()
    try:
        result = run_comprehensive_validation(spark)
        write_validation_outputs(result)
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
