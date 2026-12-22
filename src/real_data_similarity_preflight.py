"""Resource-controlled real-data preflight; never generates observation pairs.

Uses a core day plus one full calendar day of overlap on each side. The pair
volume is bounded from primary (epoch, mean-motion) block pairs, then tightened
with separate one-feature compatible-bin bounds. The minimum of these bounds
is still conservative because a pair satisfying every feature must occur in
each individual feature-compatible set.
"""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    abs as spark_abs,
    col,
    concat,
    count,
    countDistinct,
    datediff,
    floor,
    least,
    lit,
    pmod,
    sum as spark_sum,
    to_json,
    struct,
    unix_micros,
    when,
)

from similarity_preflight import (
    CLEANED_PATH,
    FLAG_COLUMNS,
    ORBITAL_COLUMNS,
    THRESHOLDS,
    create_spark_session,
)
from similarity_pilot import add_block_columns


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "logs" / "similarity_october6_preflight_report.md"
JSON_OUT = ROOT / "visualizations" / "similarity_analysis" / "october6_preflight.json"
CSV_OUT = ROOT / "visualizations" / "similarity_analysis" / "october6_block_statistics.csv"
TARGET_DAY = date(2025, 10, 6)
PILOT_BUDGET = 5_000_000


def _strict_batch(spark: SparkSession) -> tuple[DataFrame, dict[str, Any]]:
    start = TARGET_DAY - timedelta(days=1)
    end = TARGET_DAY + timedelta(days=2)  # exclusive; includes one-day halos
    raw = spark.read.parquet(str(CLEANED_PATH)).select(
        "norad_id", "epoch", *ORBITAL_COLUMNS, *FLAG_COLUMNS
    )
    strict = raw.filter(
        (col("epoch") >= lit(start.isoformat()).cast("timestamp"))
        & (col("epoch") < lit(end.isoformat()).cast("timestamp"))
        & col("norad_id").isNotNull()
        & col("epoch").isNotNull()
    )
    for name in ORBITAL_COLUMNS:
        strict = strict.filter(col(name).isNotNull())
    for name in FLAG_COLUMNS:
        if name.startswith("is_invalid_"):
            strict = strict.filter(~col(name))
    strict = strict.filter(col("mean_motion") > 0)

    # Match the validated production block keys. The primary motion width is
    # the approved final tolerance; secondary keys refine the volume bound.
    result = (
        add_block_columns(strict)
        .withColumnRenamed("epoch_day", "epoch_block")
        .withColumnRenamed("mean_motion_block", "motion_block")
        .withColumn(
        "altitude_block", floor(col("altitude_km") / lit(50.0))
        )
    )
    return result, {
        "target_day": TARGET_DAY.isoformat(),
        "batch_start_inclusive": start.isoformat(),
        "batch_end_exclusive": end.isoformat(),
        "overlap_days_each_side": 1,
    }


def _primary_blocks(batch: DataFrame) -> DataFrame:
    keys = ["epoch_block", "motion_block"]
    return (
        batch.groupBy(*keys)
        .agg(
            count("*").alias("observations"),
            countDistinct("norad_id").alias("norad_objects"),
        )
        .withColumn("primary_key", to_json(struct(*[col(k) for k in keys])))
    )


def _primary_edges(blocks: DataFrame) -> DataFrame:
    left, right = blocks.alias("l"), blocks.alias("r")
    compatible = (
        (spark_abs(col("l.epoch_block") - col("r.epoch_block")) <= 1)
        & (spark_abs(col("l.motion_block") - col("r.motion_block")) <= 1)
        & (col("l.primary_key") <= col("r.primary_key"))
    )
    return left.join(right, compatible).select(
        col("l.primary_key").alias("left_key"),
        col("r.primary_key").alias("right_key"),
        col("l.observations").alias("left_n"),
        col("r.observations").alias("right_n"),
        col("l.norad_objects").alias("left_objects"),
        col("r.norad_objects").alias("right_objects"),
    )


def _feature_bound(
    batch: DataFrame, edges: DataFrame, feature: str, *, angular_bins: int | None = None
) -> tuple[int, int, int]:
    """Return compatible primary+feature block edges and two safe volume bounds."""
    feature_bin = f"{feature}_block"
    hist = batch.groupBy("epoch_block", "motion_block", feature_bin).agg(
        count("*").alias("n"), countDistinct("norad_id").alias("objects")
    ).withColumn(
        "primary_key",
        to_json(struct(col("epoch_block"), col("motion_block"))),
    )
    lh = hist.alias("lh")
    rh = hist.alias("rh")
    pairs = (
        edges.alias("e")
        .join(lh, col("e.left_key") == col("lh.primary_key"))
        .join(rh, col("e.right_key") == col("rh.primary_key"))
    )
    if angular_bins is None:
        compatible = spark_abs(col(f"lh.{feature_bin}") - col(f"rh.{feature_bin}")) <= 1
    else:
        delta = spark_abs(col(f"lh.{feature_bin}") - col(f"rh.{feature_bin}"))
        compatible = least(delta, lit(angular_bins) - delta) <= 1
    pairs = pairs.filter(compatible)
    same_observation_bucket = (
        (col("e.left_key") == col("e.right_key"))
        & (col(f"lh.{feature_bin}") == col(f"rh.{feature_bin}"))
    )
    observation_pairs = when(
        same_observation_bucket,
        col("lh.n") * (col("lh.n") - 1) / 2,
    ).otherwise(col("lh.n") * col("rh.n"))
    same_object_bucket = (
        (col("e.left_key") == col("e.right_key"))
        & (col(f"lh.{feature_bin}") == col(f"rh.{feature_bin}"))
    )
    object_pairs = when(
        same_object_bucket,
        col("lh.objects") * (col("lh.objects") - 1) / 2,
    ).otherwise(col("lh.objects") * col("rh.objects"))
    summary = pairs.agg(
        count("*").alias("compatible_feature_block_pairs"),
        spark_sum(observation_pairs).alias("observation_pair_bound"),
        spark_sum(object_pairs).alias("object_pair_bound"),
    ).first()
    return (
        int(summary["compatible_feature_block_pairs"] or 0),
        int(summary["observation_pair_bound"] or 0),
        int(summary["object_pair_bound"] or 0),
    )


def run_preflight(spark: SparkSession) -> dict[str, Any]:
    started = time.perf_counter()
    batch, batch_meta = _strict_batch(spark)
    # This small three-day view is reused for six compact histogram passes.
    # Disk-only persistence avoids repeated source scans without adding memory
    # pressure; it is released in the finally block.
    batch = batch.persist(StorageLevel.DISK_ONLY)
    try:
        batch_count = batch.count()
        blocks = _primary_blocks(batch)
        block_rows = [
            row.asDict()
            for row in blocks.orderBy(col("observations").desc()).collect()
        ]
        edges = _primary_edges(blocks).persist(StorageLevel.DISK_ONLY)
        try:
            edge_count = edges.count()
            feature_specs = [
                ("inclination", None),
                ("eccentricity", None),
                ("raan", 72),
                ("arg_perigee", 72),
                ("mean_anomaly", 36),
                ("altitude", None),
            ]
            feature_widths = {
                "inclination": THRESHOLDS["blocking_inclination_bin_degrees"],
                "eccentricity": THRESHOLDS["blocking_eccentricity_bin"],
                "raan": THRESHOLDS["blocking_raan_bin_degrees"],
                "arg_perigee": THRESHOLDS["blocking_arg_perigee_bin_degrees"],
                "mean_anomaly": THRESHOLDS["blocking_mean_anomaly_bin_degrees"],
                "altitude": 50.0,
            }
            bounds: dict[str, dict[str, int]] = {}
            for feature, angular_bins in feature_specs:
                compatible_count, observation_bound, object_bound = _feature_bound(
                    batch, edges, feature, angular_bins=angular_bins
                )
                bounds[feature] = {
                    "compatible_refined_block_pairs": compatible_count,
                    "observation_pair_upper_bound": observation_bound,
                    "unique_object_pair_upper_bound": object_bound,
                    "bin_width": feature_widths[feature],
                    "block_column": f"{feature}_block",
                }

            primary_bound = min(
                value["observation_pair_upper_bound"]
                for name, value in bounds.items()
                if name != "altitude"
            )
            primary_object_bound = min(
                value["unique_object_pair_upper_bound"]
                for name, value in bounds.items()
                if name != "altitude"
            )
            batch_objects = batch.select("norad_id").distinct().count()
            global_object_bound = batch_objects * (batch_objects - 1) // 2
            primary_object_bound = min(primary_object_bound, global_object_bound)
            largest = block_rows[:20]
            return {
                **batch_meta,
                "input_path": str(CLEANED_PATH),
                "batch_observations_strict": batch_count,
                "primary_block_dimensions": ["epoch_day", "mean_motion_bin"],
                "primary_motion_bin_width_rev_per_day": THRESHOLDS[
                    "blocking_mean_motion_bin_revolutions_per_day"
                ],
                "primary_block_count": len(block_rows),
                "primary_block_statistics": block_rows,
                "primary_compatible_block_pairs": edge_count,
                "largest_primary_blocks": largest,
                "refined_single_feature_bounds": bounds,
                "estimated_observation_pair_upper_bound": primary_bound,
                "estimated_unique_norad_object_pair_upper_bound": primary_object_bound,
                "distinct_norad_objects_in_batch": batch_objects,
                "all_unordered_object_pairs_in_batch_upper_bound": global_object_bound,
                "altitude_constrained_secondary_upper_bound": bounds["altitude"][
                    "observation_pair_upper_bound"
                ],
                "pilot_budget_observation_pairs": PILOT_BUDGET,
                "pilot_budget_status": "WITHIN_BUDGET" if primary_bound <= PILOT_BUDGET else "EXCEEDED",
                "recommendation": "GO_TO_RESOURCE_REVIEW" if primary_bound <= PILOT_BUDGET else "NO_GO_ESTIMATE_EXCEEDS_5M",
                "estimate_method": (
                    "Conservative minimum of primary epoch+motion compatible pair volume refined independently by each remaining feature-bin compatibility. A true all-feature match must be in every individual compatible set. Period, exact final predicate, and same-NORAD exclusion are not applied, so these remain upper bounds. Altitude is a separate secondary-only bound."
                ),
                "project_defined_thresholds": {
                    key: value
                    for key, value in THRESHOLDS.items()
                    if key != "pilot_limit_observation_pairs"
                },
                "legacy_preflight_operational_limit_not_used": 50_000_000,
                "candidate_pair_count_actual": None,
                "candidate_self_join_executed": False,
                "pandas_conversion": False,
                "cleaned_dataset_modified": False,
                "spark": {
                    "master": spark.sparkContext.master,
                    "driver_memory": spark.conf.get("spark.driver.memory", "Spark default"),
                    "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
                    "adaptive_execution": spark.conf.get("spark.sql.adaptive.enabled"),
                    "timezone": spark.conf.get("spark.sql.session.timeZone"),
                    "batch_persist_level": "DISK_ONLY; unpersisted at completion",
                },
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "runtime_estimate_note": (
                    "Observed preflight runtime is reported directly. Candidate join runtime is not estimated from this block aggregation; it requires a separately approved bounded run with Spark task/shuffle metrics."
                ),
            }
        finally:
            edges.unpersist(blocking=False)
    finally:
        batch.unpersist(blocking=False)


def write_outputs(result: dict[str, Any]) -> None:
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_type", "epoch_block", "motion_block", "observations", "norad_objects", "feature", "compatible_block_pairs", "observation_pair_upper_bound", "unique_object_pair_upper_bound", "bin_width"])
        writer.writerow(["summary", "", "", result["batch_observations_strict"], result["distinct_norad_objects_in_batch"], "primary", result["primary_compatible_block_pairs"], result["estimated_observation_pair_upper_bound"], result["estimated_unique_norad_object_pair_upper_bound"], result["primary_motion_bin_width_rev_per_day"]])
        for row in result["primary_block_statistics"]:
            writer.writerow(["primary_block", row["epoch_block"], row["motion_block"], row["observations"], row["norad_objects"], "", "", "", "", ""])
        for feature, stats in result["refined_single_feature_bounds"].items():
            writer.writerow(["feature_bound", "", "", "", "", feature, stats["compatible_refined_block_pairs"], stats["observation_pair_upper_bound"], stats["unique_object_pair_upper_bound"], stats["bin_width"]])

    decision = result["recommendation"]
    threshold_lines = "\n".join(
        f"- `{key}`: `{value}`" for key, value in result["project_defined_thresholds"].items()
        if "difference" in key or "window" in key or "blocking_" in key
    )
    largest_lines = "\n".join(
        f"| {r['epoch_block']} | {r['motion_block']} | {r['observations']:,} | {r['norad_objects']:,} |"
        for r in result["largest_primary_blocks"]
    )
    refined_lines = "\n".join(
        f"| {k} | {v['compatible_refined_block_pairs']:,} | {v['observation_pair_upper_bound']:,} | {v['unique_object_pair_upper_bound']:,} | {v['bin_width']} |"
        for k, v in result["refined_single_feature_bounds"].items()
    )
    REPORT.write_text(f"""# Phase 5 Real-Data Resource Preflight

## Recommendation: **{decision}**

This is a resource preflight for **orbital-similarity candidate pairs**. All
thresholds listed below are project-defined. The selected batch contains every
strictly valid observation in the target core day and one full day of overlap
on each side. No records were sampled away.

## Batch and input validation

- Cleaned input: `{result['input_path']}` (read only)
- Core day: `{result['target_day']}`
- Batch interval: `[ {result['batch_start_inclusive']}, {result['batch_end_exclusive']} )`
- Overlap: {result['overlap_days_each_side']} day on each side
- Strict analytical observations in batch: **{result['batch_observations_strict']:,}**
- Strict view excludes rows only for the existing invalid-field flags, null fields,
  or non-positive mean motion. Repeated NORAD/epoch observations are retained.
- Altitude is not a primary screening condition; its bound below is secondary.

## Project-defined thresholds and block widths

{threshold_lines}

Primary preflight blocks are `(epoch_day, mean_motion_bin)`; the mean-motion
bin is {result['primary_motion_bin_width_rev_per_day']} rev/day. For the
conservative volume bound, each primary-compatible block pair is independently
refined with each remaining feature's adjacent-bin compatibility. A true
all-feature candidate must belong to every such set, so the minimum of those
individual upper bounds remains an upper bound. The exact period predicate is
not applied here.

| Refinement | Compatible refined block-pair count | Observation-pair upper bound | Unique NORAD object-pair upper bound | Bin width |
|---|---:|---:|---:|---:|
{refined_lines}

## Block counts and largest blocks

- Primary blocks: **{result['primary_block_count']:,}**
- Compatible primary block pairs: **{result['primary_compatible_block_pairs']:,}**
- Estimated observation-pair upper bound (primary): **{result['estimated_observation_pair_upper_bound']:,}**
- Estimated unique NORAD object-pair upper bound (primary): **{result['estimated_unique_norad_object_pair_upper_bound']:,}**
- Distinct NORAD objects in batch: **{result['distinct_norad_objects_in_batch']:,}**
- All unordered object pairs in batch before screening: **{result['all_unordered_object_pairs_in_batch_upper_bound']:,}**
- Separate altitude-constrained secondary upper bound: **{result['altitude_constrained_secondary_upper_bound']:,} observation pairs**
- Configured pilot budget: **{result['pilot_budget_observation_pairs']:,} estimated observation pairs**

| Epoch block | Motion block | Observations | NORAD objects |
|---:|---:|---:|---:|
{largest_lines}

The estimates are not actual candidate counts. They include false positives
because exact scalar/angular differences, period, and same-NORAD exclusion are
not applied in the block-count aggregation. Production candidate generation
must exclude same-NORAD pairs. The observation upper bound may include them,
which keeps it conservative. The per-feature object-pair estimates use
distinct NORAD counts within bins and may count a same-NORAD combination or
the same object pair more than once across bins; treat them only as upper
bounds. The global unordered-pair ceiling uses distinct NORAD IDs and excludes
self-pairs.

## Runtime and resource observations

- Measured Spark preflight runtime: **{result['runtime_seconds']:.3f} seconds**
- Spark master: `{result['spark']['master']}`
- Driver memory setting: `{result['spark']['driver_memory']}` (existing configuration)
- Shuffle partitions: `{result['spark']['shuffle_partitions']}`
- Adaptive execution: `{result['spark']['adaptive_execution']}`
- Session time zone: `{result['spark']['timezone']}`
- Batch persistence: disk-only, released on completion
- Full-data collection / Pandas: **no**
- Candidate self-join / pair generation: **no**
- Cleaned Parquet modification: **no**
- Candidate join runtime: **not estimated**; it requires a separately approved
  bounded run with task, shuffle, spill, and output metrics.

## Gate and next step

**{decision}.** {"Do not execute a candidate self-join for this batch. Any narrower core window must still retain its full one-day overlap and all valid observations, then be re-preflighted against the same 5-million budget." if result['estimated_observation_pair_upper_bound'] > PILOT_BUDGET else "The pair-volume estimate is within the 5-million cap. This is only a volume gate; obtain review of task/resource expectations before a separately bounded pilot."}

No candidate counts, orbital conjunctions, close approaches, threats, or
collision probabilities were computed. Orbital similarity does not imply
physical proximity. No SGP4 propagation was performed.
""", encoding="utf-8")


def main() -> None:
    spark = create_spark_session()
    try:
        result = run_preflight(spark)
        write_outputs(result)
        print(json.dumps(result, indent=2, default=str))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
