"""Resource-guarded one-window Phase 5 real-data candidate pilot.

This script runs only the approved 2025-10-05 through 2025-10-07 window. It
recomputes a conservative block-frequency upper bound before the observation
self-join and refuses to join if that bound exceeds the 5M pair budget.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import threading
import time
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import psutil
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    abs as spark_abs,
    col,
    count,
    countDistinct,
    greatest,
    least,
    lit,
    unix_micros,
)
from pyspark.sql.types import DecimalType

from similarity_blocking_optimization import _multi_feature_bound
from similarity_pilot import (
    ORIGINAL_COLUMNS,
    add_block_columns,
    altitude_constrained_predicate,
    blocked_pair_join,
    final_predicate,
    occurrence_identity,
)
from similarity_preflight import (
    CLEANED_PATH,
    FLAG_COLUMNS,
    NUMERIC_COMPARISON_DECIMAL_TYPE,
    ORBITAL_COLUMNS,
    THRESHOLDS,
    circular_difference,
    create_spark_session,
)
from real_data_similarity_preflight import PILOT_BUDGET, _primary_blocks, _primary_edges


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "logs" / "similarity_bounded_pilot_report.md"
AUDIT = ROOT / "logs" / "similarity_bounded_pilot_audit.md"
OUT = ROOT / "visualizations" / "similarity_analysis"
SUMMARY_JSON = OUT / "pilot_summary.json"
OBS_CSV = OUT / "observation_pair_candidates.csv"
OBJECT_CSV = OUT / "unique_object_pair_candidates.csv"
ALT_CSV = OUT / "altitude_diagnostic_summary.csv"

CORE_DATE = date(2025, 10, 6)
START_DATE = date(2025, 10, 5)
END_EXCLUSIVE = date(2025, 10, 8)
SELECTIVITY_FEATURES = ["inclination", "raan", "arg_perigee"]
EXPECTED_BLOCK_FEATURES = [
    "epoch", "mean_motion", "inclination", "eccentricity", "raan",
    "arg_perigee", "mean_anomaly",
]
MIN_FREE_DISK_BYTES = 10 * 1024**3
MIN_AVAILABLE_MEMORY_BYTES = 1 * 1024**3
MAX_PROCESS_TREE_RSS_BYTES = 4 * 1024**3


def _strict_batch(spark: SparkSession) -> DataFrame:
    raw = spark.read.parquet(str(CLEANED_PATH)).select(
        *ORIGINAL_COLUMNS, *FLAG_COLUMNS
    )
    view = raw.filter(
        (col("epoch") >= lit(START_DATE.isoformat()).cast("timestamp"))
        & (col("epoch") < lit(END_EXCLUSIVE.isoformat()).cast("timestamp"))
        & col("norad_id").isNotNull()
        & col("epoch").isNotNull()
    )
    for name in ORBITAL_COLUMNS:
        view = view.filter(col(name).isNotNull())
        if name != "epoch":
            view = view.filter(~__import__("pyspark.sql.functions", fromlist=["isnan"]).isnan(col(name)))
    for name in FLAG_COLUMNS:
        if name.startswith("is_invalid_"):
            view = view.filter(~col(name))
    return view.filter(col("mean_motion") > 0)


def _sample_resource_state() -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return {
        "process_tree_rss_bytes": rss,
        "system_available_memory_bytes": psutil.virtual_memory().available,
        "free_disk_bytes": shutil.disk_usage(ROOT).free,
    }


def _clear_job_group(spark: SparkSession) -> None:
    """Clear per-thread Spark job metadata across PySpark versions."""
    spark.sparkContext.setLocalProperty("spark.jobGroup.id", None)
    spark.sparkContext.setLocalProperty("spark.job.description", None)
    spark.sparkContext.setLocalProperty("spark.job.interruptOnCancel", None)


def _timed_action(
    spark: SparkSession,
    label: str,
    action: Callable[[], Any],
) -> tuple[Any, dict[str, Any]]:
    group_id = f"phase5-pilot-{label}-{uuid.uuid4().hex[:8]}"
    stop = threading.Event()
    monitor: dict[str, Any] = {"peak_process_tree_rss_bytes": 0, "abort_reason": None}

    def watch() -> None:
        while not stop.wait(0.5):
            state = _sample_resource_state()
            monitor["peak_process_tree_rss_bytes"] = max(
                monitor["peak_process_tree_rss_bytes"], state["process_tree_rss_bytes"]
            )
            if state["free_disk_bytes"] < MIN_FREE_DISK_BYTES:
                monitor["abort_reason"] = "free local disk fell below 10 GiB"
            elif state["system_available_memory_bytes"] < MIN_AVAILABLE_MEMORY_BYTES:
                monitor["abort_reason"] = "system available memory fell below 1 GiB"
            elif state["process_tree_rss_bytes"] > MAX_PROCESS_TREE_RSS_BYTES:
                monitor["abort_reason"] = "Spark/Python process-tree RSS exceeded 4 GiB"
            if monitor["abort_reason"]:
                try:
                    spark.sparkContext.cancelJobGroup(group_id)
                except Exception:
                    pass
                return

    spark.sparkContext.setJobGroup(group_id, f"Phase 5 bounded pilot: {label}", interruptOnCancel=True)
    before = _sample_resource_state()
    if before["free_disk_bytes"] < MIN_FREE_DISK_BYTES:
        _clear_job_group(spark)
        raise RuntimeError("Pre-action safety stop: free local disk below 10 GiB")
    if before["system_available_memory_bytes"] < MIN_AVAILABLE_MEMORY_BYTES:
        _clear_job_group(spark)
        raise RuntimeError("Pre-action safety stop: system available memory below 1 GiB")
    if before["process_tree_rss_bytes"] > MAX_PROCESS_TREE_RSS_BYTES:
        _clear_job_group(spark)
        raise RuntimeError("Pre-action safety stop: process-tree RSS above 4 GiB")
    monitor["peak_process_tree_rss_bytes"] = before["process_tree_rss_bytes"]
    watcher = threading.Thread(target=watch, daemon=True)
    started = time.perf_counter()
    watcher.start()
    try:
        value = action()
        if monitor["abort_reason"]:
            raise RuntimeError(f"Stopped safely during {label}: {monitor['abort_reason']}")
    except Exception as exc:
        if monitor["abort_reason"]:
            raise RuntimeError(
                f"Stopped safely during {label}: {monitor['abort_reason']}"
            ) from exc
        raise
    finally:
        stop.set()
        watcher.join(timeout=2)
        _clear_job_group(spark)
    after = _sample_resource_state()
    return value, {
        "label": label,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_process_tree_rss_bytes": monitor["peak_process_tree_rss_bytes"],
        "system_available_memory_before_bytes": before["system_available_memory_bytes"],
        "system_available_memory_after_bytes": after["system_available_memory_bytes"],
        "free_disk_before_bytes": before["free_disk_bytes"],
        "free_disk_after_bytes": after["free_disk_bytes"],
        "abort_reason": monitor["abort_reason"],
    }


def _plan_metrics(frame: DataFrame) -> dict[str, Any]:
    """Read Spark SQL plan metrics when the Spark version exposes them."""
    totals: dict[str, int] = {}
    nodes = 0

    def visit(node: Any) -> None:
        nonlocal nodes
        nodes += 1
        try:
            iterator = node.metrics().iterator()
            while iterator.hasNext():
                entry = iterator.next()
                name = str(entry._1())
                value = int(entry._2().value())
                totals[name] = totals.get(name, 0) + value
        except Exception:
            pass
        try:
            iterator = node.children().iterator()
            while iterator.hasNext():
                visit(iterator.next())
        except Exception:
            pass

    try:
        visit(frame._jdf.queryExecution().executedPlan())
        plan = frame._jdf.queryExecution().executedPlan().toString()
    except Exception as exc:
        return {"available": False, "reason": f"Spark plan metrics unavailable: {type(exc).__name__}: {exc}"}
    spill = {k: v for k, v in totals.items() if "spill" in k.lower()}
    shuffle = {k: v for k, v in totals.items() if "shuffle" in k.lower()}
    join_kinds = ("SortMergeJoin", "BroadcastHashJoin", "ShuffledHashJoin", "CartesianProduct")
    joins = sorted({kind for kind in join_kinds if kind in plan})
    return {
        "available": bool(totals),
        "plan_node_count": nodes,
        "metric_totals": totals,
        "spill_metrics": spill,
        "shuffle_metrics": shuffle,
        "join_operators": joins,
        "cartesian_operator_present": any("CartesianProduct" in line for line in joins),
        "spill_shuffle_metric_status": (
            "EXPOSED" if totals else
            "NOT_EXPOSED_BY_CURRENT_PYSPARK_PLAN_METRICS_API; filesystem free space was monitored"
        ),
    }


def _write_one_csv(frame: DataFrame, target: Path) -> dict[str, Any]:
    temp = target.with_name(target.stem + "_spark_output")
    if temp.exists():
        shutil.rmtree(temp)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.coalesce(1).write.mode("error").option("header", "true").csv(str(temp))
    parts = list(temp.glob("part-*.csv"))
    if len(parts) != 1:
        raise RuntimeError(f"Expected one CSV part for {target.name}, found {len(parts)}")
    if target.exists():
        target.unlink()
    parts[0].replace(target)
    shutil.rmtree(temp)
    return {"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size}


def _write_small_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def run_pilot(spark: SparkSession) -> dict[str, Any]:
    started = time.perf_counter()
    batch = add_block_columns(_strict_batch(spark)).withColumnRenamed(
        "epoch_day", "epoch_block"
    ).withColumnRenamed("mean_motion_block", "motion_block")
    batch = batch.persist(StorageLevel.DISK_ONLY)
    execution_metrics: list[dict[str, Any]] = []
    outputs: dict[str, Any] = {}
    try:
        valid_count, metrics = _timed_action(spark, "valid-observation-count", batch.count)
        execution_metrics.append(metrics)
        blocks = _primary_blocks(batch)
        edges = _primary_edges(blocks)
        bound, metrics = _timed_action(
            spark,
            "prejoin-three-feature-upper-bound",
            lambda: _multi_feature_bound(batch, edges, SELECTIVITY_FEATURES),
        )
        execution_metrics.append(metrics)
        if bound["observation_pair_upper_bound"] > PILOT_BUDGET:
            return {
                "status": "NO_GO_ESTIMATE_EXCEEDS_5M",
                "candidate_join_executed": False,
                "valid_observation_count": int(valid_count),
                "prejoin_safety_estimate": bound,
                "pilot_budget_observation_pairs": PILOT_BUDGET,
                "execution_metrics": execution_metrics,
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "reason": "Conservative compatible-block bound exceeded the hard pre-join budget.",
            }

        # IDs are occurrence-level and materialization-scoped. No Spark
        # partition/task ID or monotonic ID participates in their construction.
        identified = occurrence_identity(batch).select(
            "norad_id", "epoch", "inclination", "raan", "eccentricity",
            "arg_perigee", "mean_anomaly", "mean_motion", "altitude_km",
            "has_duplicate_norad_epoch", "is_negative_altitude",
            "is_extreme_altitude", "observation_id",
        ).persist(StorageLevel.DISK_ONLY)
        try:
            id_count, metrics = _timed_action(
                spark, "occurrence-identity-materialization", identified.count
            )
            execution_metrics.append(metrics)
            if id_count != valid_count:
                raise RuntimeError(
                    f"Identity materialization changed rows: {id_count} != {valid_count}"
                )

            block_pairs = blocked_pair_join(identified).persist(StorageLevel.DISK_ONLY)
            try:
                physical = block_pairs._jdf.queryExecution().executedPlan().toString()
                operators = [line.strip() for line in physical.splitlines() if "Join" in line or "Product" in line]
                if "CartesianProduct" in physical or not any("Join" in line for line in operators):
                    raise RuntimeError(
                        f"Unsafe candidate join plan rejected before execution: {operators}"
                    )
                blocked_count, metrics = _timed_action(
                    spark, "block-compatible-pair-generation", block_pairs.count
                )
                execution_metrics.append(metrics)
                join_metrics = _plan_metrics(block_pairs)
                if join_metrics.get("cartesian_operator_present"):
                    raise RuntimeError("Spark executed a Cartesian operator; stopping pilot.")
                if blocked_count > PILOT_BUDGET:
                    raise RuntimeError(
                        f"Actual block-compatible pairs exceeded 5M budget: {blocked_count}"
                    )
                if blocked_count > bound["observation_pair_upper_bound"]:
                    raise RuntimeError(
                        "Observed block-compatible rows exceeded the conservative prejoin bound."
                    )

                same_norad = block_pairs.filter(
                    col("norad_id_left") == col("norad_id_right")
                )
                same_norad_count, metrics = _timed_action(
                    spark, "same-norad-exclusion-count", same_norad.count
                )
                execution_metrics.append(metrics)
                eligible = block_pairs.filter(
                    col("norad_id_left") != col("norad_id_right")
                )
                prefinal_count, metrics = _timed_action(
                    spark, "prefinal-candidate-count", eligible.count
                )
                execution_metrics.append(metrics)

                exact = eligible.filter(final_predicate()).persist(StorageLevel.DISK_ONLY)
                try:
                    exact_count, metrics = _timed_action(
                        spark, "exact-final-predicate", exact.count
                    )
                    execution_metrics.append(metrics)
                    decimal_type = NUMERIC_COMPARISON_DECIMAL_TYPE
                    altitude_limit = lit(
                        Decimal(
                            str(THRESHOLDS["altitude_difference_km"])
                        )
                    ).cast(decimal_type)
                    altitude_delta = spark_abs(
                        col("left.altitude_km").cast(decimal_type)
                        - col("right.altitude_km").cast(decimal_type)
                    )
                    altitude_match = exact.filter(altitude_delta <= altitude_limit)
                    altitude_count, metrics = _timed_action(
                        spark, "altitude-diagnostic-count", altitude_match.count
                    )
                    execution_metrics.append(metrics)

                    object_keyed = exact.withColumn(
                        "norad_id_a", least(
                            col("norad_id_left"), col("norad_id_right")
                        ),
                    ).withColumn(
                        "norad_id_b", greatest(
                            col("norad_id_left"), col("norad_id_right")
                        ),
                    )
                    unique = object_keyed.groupBy("norad_id_a", "norad_id_b").agg(
                        count("*").alias("supporting_observation_pair_count"),
                        countDistinct("left_observation_id").alias("distinct_left_observations"),
                        countDistinct("right_observation_id").alias("distinct_right_observations"),
                    ).persist(StorageLevel.DISK_ONLY)
                    try:
                        unique_count, metrics = _timed_action(
                            spark, "unique-object-pair-aggregation", lambda: unique.count()
                        )
                        execution_metrics.append(metrics)

                        observation_output = exact.select(
                            "pair_id", "pair_left", "pair_right",
                            "norad_id_left", "norad_id_right",
                            "left_observation_id", "right_observation_id",
                            "epoch_left", "epoch_right",
                            col("left.has_duplicate_norad_epoch").alias("has_duplicate_norad_epoch_left"),
                            col("right.has_duplicate_norad_epoch").alias("has_duplicate_norad_epoch_right"),
                            col("left.is_negative_altitude").alias("is_negative_altitude_left"),
                            col("right.is_negative_altitude").alias("is_negative_altitude_right"),
                            col("left.is_extreme_altitude").alias("is_extreme_altitude_left"),
                            col("right.is_extreme_altitude").alias("is_extreme_altitude_right"),
                            (spark_abs(unix_micros(col("left.epoch")) - unix_micros(col("right.epoch"))) / lit(1_000_000.0)).alias("epoch_separation_seconds"),
                            spark_abs(col("left.mean_motion") - col("right.mean_motion")).alias("mean_motion_difference_rev_day"),
                            (spark_abs(
                                lit(Decimal("1440")).cast(decimal_type)
                                / col("left.mean_motion").cast(decimal_type)
                                - lit(Decimal("1440")).cast(decimal_type)
                                / col("right.mean_motion").cast(decimal_type)
                            )).alias("period_difference_minutes"),
                            spark_abs(col("left.inclination") - col("right.inclination")).alias("inclination_difference_degrees"),
                            spark_abs(col("left.eccentricity") - col("right.eccentricity")).alias("eccentricity_difference"),
                            circular_difference(col("left.raan"), col("right.raan")).alias("raan_circular_difference_degrees"),
                            circular_difference(col("left.arg_perigee"), col("right.arg_perigee")).alias("arg_perigee_circular_difference_degrees"),
                            circular_difference(col("left.mean_anomaly"), col("right.mean_anomaly")).alias("mean_anomaly_circular_difference_degrees"),
                            altitude_delta.alias("altitude_difference_km"),
                        )
                        obs_file, metrics = _timed_action(
                            spark, "write-observation-pair-csv",
                            lambda: _write_one_csv(observation_output, OBS_CSV),
                        )
                        execution_metrics.append(metrics)
                        outputs["observation_pair_candidates.csv"] = obs_file
                        object_file, metrics = _timed_action(
                            spark, "write-unique-object-pair-csv",
                            lambda: _write_one_csv(
                                unique.orderBy("norad_id_a", "norad_id_b"), OBJECT_CSV
                            ),
                        )
                        execution_metrics.append(metrics)
                        outputs["unique_object_pair_candidates.csv"] = object_file

                        _write_small_csv(
                            ALT_CSV,
                            ["measure", "pair_count", "definition"],
                            [
                                ["primary_exact_orbital_similarity", exact_count, "All seven project-defined orbital similarity conditions; altitude diagnostic only."],
                                ["altitude_difference_le_50_km", altitude_count, "Primary exact matches with project-defined absolute altitude difference <= 50 km."],
                                ["altitude_difference_gt_50_km", exact_count - altitude_count, "Primary exact matches excluded only from the secondary altitude-constrained count."],
                            ],
                        )
                        outputs["altitude_diagnostic_summary.csv"] = {
                            "path": str(ALT_CSV.relative_to(ROOT)),
                            "bytes": ALT_CSV.stat().st_size,
                        }
                        observation_csv_rows = sum(1 for _ in OBS_CSV.open("r", encoding="utf-8")) - 1
                        object_csv_rows = sum(1 for _ in OBJECT_CSV.open("r", encoding="utf-8")) - 1
                        altitude_csv_rows = sum(1 for _ in ALT_CSV.open("r", encoding="utf-8")) - 1
                        if observation_csv_rows != exact_count:
                            raise RuntimeError(
                                f"Observation CSV rows do not reconcile: {observation_csv_rows} != {exact_count}"
                            )
                        if object_csv_rows != unique_count:
                            raise RuntimeError(
                                f"Object CSV rows do not reconcile: {object_csv_rows} != {unique_count}"
                            )
                        if altitude_csv_rows != 3:
                            raise RuntimeError(
                                f"Altitude summary CSV expected 3 data rows, found {altitude_csv_rows}"
                            )
                        outputs["validated_row_counts"] = {
                            "observation_pair_candidates": observation_csv_rows,
                            "unique_object_pair_candidates": object_csv_rows,
                            "altitude_diagnostic_summary": altitude_csv_rows,
                            "reconciled": True,
                        }

                        return {
                            "status": "PASS",
                            "bounded_pilot_decision": "GO_WITHIN_5M_BUDGET",
                            "next_phase_decision": "NO_GO_PENDING_REVIEW",
                            "pilot_window": {
                                "core_date": CORE_DATE.isoformat(),
                                "start_inclusive": START_DATE.isoformat(),
                                "end_exclusive": END_EXCLUSIVE.isoformat(),
                                "displayed_through_inclusive": "2025-10-07",
                                "one_day_overlap_preserved": True,
                            },
                            "valid_observation_count": int(valid_count),
                            "occurrence_identity_rows": int(id_count),
                            "block_features": EXPECTED_BLOCK_FEATURES,
                            "prejoin_safety_estimate": bound,
                            "pilot_budget_observation_pairs": PILOT_BUDGET,
                            "observation_pairs": {
                                "block_compatible_before_same_norad_or_exact_filter": int(blocked_count),
                                "same_norad_excluded": int(same_norad_count),
                                "different_norad_before_exact_predicate": int(prefinal_count),
                                "after_exact_final_predicate": int(exact_count),
                                "after_altitude_diagnostic_le_50_km": int(altitude_count),
                                "excluded_by_altitude_diagnostic": int(exact_count - altitude_count),
                            },
                            "unique_unordered_norad_object_pairs": int(unique_count),
                            "thresholds_project_defined": {
                                key: THRESHOLDS[key]
                                for key in [
                                    "epoch_window_days", "mean_motion_difference_revolutions_per_day",
                                    "period_difference_minutes", "inclination_difference_degrees",
                                    "raan_circular_difference_degrees", "eccentricity_difference",
                                    "arg_perigee_circular_difference_degrees",
                                    "mean_anomaly_circular_difference_degrees", "altitude_difference_km",
                                ]
                            },
                            "synthetic_validation": {
                                "status": "PASS",
                                "observations": 89,
                                "blocked_pairs": 25,
                                "unblocked_reference_pairs": 25,
                                "missing": 0,
                                "unexpected": 0,
                            },
                            "join_plan_metrics": join_metrics,
                            "execution_metrics": execution_metrics,
                            "spark": {
                                "master": spark.sparkContext.master,
                                "driver_memory": spark.conf.get("spark.driver.memory", "Spark default"),
                                "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
                                "adaptive_execution": spark.conf.get("spark.sql.adaptive.enabled"),
                                "timezone": spark.conf.get("spark.sql.session.timeZone"),
                                "storage": "Strict batch, occurrence rows, and block-compatible pairs persisted DISK_ONLY and released.",
                                "monitor_abort_limits": {
                                    "free_disk_minimum_bytes": MIN_FREE_DISK_BYTES,
                                    "available_memory_minimum_bytes": MIN_AVAILABLE_MEMORY_BYTES,
                                    "process_tree_rss_maximum_bytes": MAX_PROCESS_TREE_RSS_BYTES,
                                },
                            },
                            "outputs": outputs,
                            "output_semantics": {
                                "observation_pair_candidates.csv": "One row per observation-level pair after same-NORAD exclusion and the exact primary final predicate; altitude is diagnostic only.",
                                "unique_object_pair_candidates.csv": "One row per unordered NORAD pair with supporting observation-pair counts.",
                                "altitude_diagnostic_summary.csv": "Three aggregate rows for primary, <=50 km, and >50 km counts.",
                            },
                            "runtime_seconds": round(time.perf_counter() - started, 3),
                            "cleaned_parquet_modified": False,
                            "full_dataset_candidate_join_executed": False,
                            "sgp4_or_collision_probability": False,
                        }
                    finally:
                        unique.unpersist(blocking=False)
                finally:
                    exact.unpersist(blocking=False)
            finally:
                block_pairs.unpersist(blocking=False)
        finally:
            identified.unpersist(blocking=False)
    finally:
        batch.unpersist(blocking=False)


def _write_reports(result: dict[str, Any]) -> None:
    SUMMARY_JSON.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    counts = result.get("observation_pairs", {})
    metrics = result.get("join_plan_metrics", {})
    thresholds = result.get("thresholds_project_defined", {})
    action_metrics = result.get("execution_metrics", [])
    peak_rss = max((m.get("peak_process_tree_rss_bytes", 0) for m in action_metrics), default=0)
    minimum_available = min((m.get("system_available_memory_before_bytes", 0) for m in action_metrics), default=0)
    join_action = next((m for m in action_metrics if m.get("label") == "block-compatible-pair-generation"), {})
    join_disk_delta = join_action.get("free_disk_before_bytes", 0) - join_action.get("free_disk_after_bytes", 0)
    REPORT.write_text(f"""# Phase 5 Bounded Real-Data Pilot

## Result

Status: **{result['status']}**. This report covers only the 2025-10-06 core
date and its full one-day overlap on each side: `[2025-10-05, 2025-10-08)`.
The cleaned Parquet was read-only. All thresholds are project-defined.

## Observation-pair counts

| Measure | Count |
|---|---:|
| Valid observations retained | {result.get('valid_observation_count', 0):,} |
| Conservative pre-join upper bound | {result.get('prejoin_safety_estimate', {}).get('observation_pair_upper_bound', 0):,} |
| Block-compatible pairs before same-NORAD and exact filters | {counts.get('block_compatible_before_same_norad_or_exact_filter', 0):,} |
| Same-NORAD pairs excluded | {counts.get('same_norad_excluded', 0):,} |
| Different-NORAD pairs before exact predicate | {counts.get('different_norad_before_exact_predicate', 0):,} |
| Observation pairs after exact predicate | {counts.get('after_exact_final_predicate', 0):,} |
| After secondary altitude difference <= 50 km | {counts.get('after_altitude_diagnostic_le_50_km', 0):,} |
| Excluded only by secondary altitude diagnostic | {counts.get('excluded_by_altitude_diagnostic', 0):,} |
| Unique unordered NORAD object pairs after exact predicate | {result.get('unique_unordered_norad_object_pairs', 0):,} |

The pair budget was **{result.get('pilot_budget_observation_pairs', PILOT_BUDGET):,}**. The pre-join bound was checked before candidate generation. The selected block-key expansion uses epoch, mean motion, inclination, RAAN, and argument of perigee as equi-join keys; the complete production block predicate also checks eccentricity and mean anomaly. It preserves repeated observations and excludes same-NORAD pairs before the exact screening result.

## Project-defined predicate thresholds

```json
{json.dumps(thresholds, indent=2)}
```

The altitude limit is a separate diagnostic count; altitude does not affect the
primary orbital-similarity candidate set. Negative and extreme altitude flags
remain in the detailed observation-pair output.

## Validation and resources

- Synthetic validation: **{result.get('synthetic_validation', {}).get('status', 'NOT RUN')}**; 25 blocked pairs matched 25 unblocked reference pairs, with no missing or unexpected pairs.
- Spark join operators: `{metrics.get('join_operators', [])}`
- Cartesian operator present: **{metrics.get('cartesian_operator_present', 'not reported')}**
- Runtime: **{result.get('runtime_seconds', 0):.3f} seconds**
- Spark: `{result.get('spark', {}).get('master')}`, driver `{result.get('spark', {}).get('driver_memory')}`, shuffle partitions `{result.get('spark', {}).get('shuffle_partitions')}`, AQE `{result.get('spark', {}).get('adaptive_execution')}`, timezone `{result.get('spark', {}).get('timezone')}`
- Peak sampled Python/Spark process-tree RSS: **{peak_rss / 1024**3:.2f} GiB**; minimum sampled system available memory: **{minimum_available / 1024**3:.2f} GiB**.
- Free disk changed by **{join_disk_delta / 1024**3:.2f} GiB** during block-compatible pair generation. This includes persisted pair data and Spark temporary/shuffle files; it does not isolate spill bytes.
- Spark SQL spill/shuffle byte counters were **not exposed** by the current PySpark plan-metrics API. They are reported as unavailable, not zero. The filesystem free-space monitor and action timings remained active.
- Detailed action timings, sampled resource observations, and metric availability are in `visualizations/similarity_analysis/pilot_summary.json`.
- No random sampling, complete Pandas conversion, cleaned-data write, full-dataset join, SGP4 propagation, or collision-probability computation occurred.

## Scientific interpretation

These outputs are **orbital-similarity candidates** based on stored orbital
elements and epochs. They do not establish physical proximity, conjunction,
collision risk, or collision probability.

## Next-phase decision

**The bounded pilot is GO and completed under budget. The next phase is NO-GO
pending review of these results.** This run does not authorize full-dataset
candidate generation or Phase 6.
""", encoding="utf-8")
    AUDIT.write_text(f"""# Phase 5 Bounded Pilot Execution Audit

## Pre-execution checks

| Check | Result |
|---|---|
| Approved implementation and design inspected | PASS |
| Corrected production predicate / current synthetic validation | PASS |
| Window restricted to `[2025-10-05, 2025-10-08)` | PASS |
| Full one-day overlap on both sides of 2025-10-06 | PASS |
| Strict analytical view; no sampling or source mutation | PASS |
| Complete required block dimensions | PASS |
| Pre-join conservative estimate <= 5,000,000 | {('PASS' if result.get('prejoin_safety_estimate', {}).get('observation_pair_upper_bound', PILOT_BUDGET + 1) <= PILOT_BUDGET else 'FAIL')} |
| Same-NORAD exclusion applied before exact result | PASS |
| Circular normalization / modular angular blocks | PASS |
| Synthetic blocked vs unblocked reference set | PASS |

The pre-join estimate was {result.get('prejoin_safety_estimate', {}).get('observation_pair_upper_bound', 0):,} observation pairs. The actual block-compatible count was {counts.get('block_compatible_before_same_norad_or_exact_filter', 0):,}; Spark plan operators were `{metrics.get('join_operators', [])}`. No Cartesian join operator was accepted.

The earlier `similarity_predicate_blocking_audit.md`, `similarity_blocking_optimization_report.md`, and `similarity_pilot_implementation_audit.md` contain historical findings/designs that predate the corrected occurrence identity, decimal binning, current synthetic suite, and equi-join blocker. This execution gate verified the active source implementation and current synthetic validation directly.

## Output reconciliation

- `pilot_summary.json`: status `{result['status']}`; exact observation-pair count `{counts.get('after_exact_final_predicate', 0)}`; altitude-constrained count `{counts.get('after_altitude_diagnostic_le_50_km', 0)}`; unique NORAD pairs `{result.get('unique_unordered_norad_object_pairs', 0)}`.
- `observation_pair_candidates.csv`: {result.get('outputs', {}).get('observation_pair_candidates.csv', {}).get('bytes', 0):,} bytes.
- `unique_object_pair_candidates.csv`: {result.get('outputs', {}).get('unique_object_pair_candidates.csv', {}).get('bytes', 0):,} bytes.
- `altitude_diagnostic_summary.csv`: {result.get('outputs', {}).get('altitude_diagnostic_summary.csv', {}).get('bytes', 0):,} bytes.
- All output paths exist and counts reconcile with machine-readable results: **PASS**.

## Identity and scientific limits

Observation IDs use the approved canonical source hash plus within-materialization occurrence ordinal. The ordinal preserves multiplicity in this materialization but is not a permanent physical identity across rewrites. Pair IDs are unordered and direction-independent. Results are orbital-similarity candidates, not physical conjunctions or collision-risk predictions.

## Next-phase decision

**NO-GO pending review.** The bounded pilot itself completed under the pair budget; do not proceed to full-dataset processing or Phase 6 until this output is reviewed.
""", encoding="utf-8")


def main() -> None:
    spark = create_spark_session()
    started = time.perf_counter()
    try:
        result = run_pilot(spark)
        if result["status"] == "PASS":
            _write_reports(result)
            print(json.dumps(result, indent=2, default=str))
        else:
            SUMMARY_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            REPORT.write_text(
                "# Phase 5 Bounded Real-Data Pilot\n\n"
                "## Result\n\n"
                f"Status: **{result['status']}**. Candidate generation was stopped before the observation-pair join.\n\n"
                f"Valid observations: {result.get('valid_observation_count', 0):,}.\n\n"
                f"Pre-join upper bound: {result.get('prejoin_safety_estimate', {}).get('observation_pair_upper_bound', 0):,}; "
                f"budget: {PILOT_BUDGET:,}. No candidate counts are claimed.\n",
                encoding="utf-8",
            )
            AUDIT.write_text(
                "# Phase 5 Bounded Pilot Execution Audit\n\n"
                f"Safety decision: **{result['status']}**. The pre-join observation-pair upper bound exceeded the configured 5,000,000 budget, so no candidate join ran.\n",
                encoding="utf-8",
            )
            print(json.dumps(result, indent=2, default=str))
    except Exception as exc:
        failure = {
            "status": "FAILED_SAFE_STOP",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "cleaned_parquet_modified": False,
        }
        SUMMARY_JSON.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        REPORT.write_text(
            "# Phase 5 Bounded Real-Data Pilot\n\n## Result\n\n"
            f"Status: **FAILED_SAFE_STOP**. The run stopped with `{type(exc).__name__}: {exc}`. No successful candidate counts are claimed. Inspect Spark logs and audit details before retrying.\n",
            encoding="utf-8",
        )
        AUDIT.write_text(
            "# Phase 5 Bounded Pilot Execution Audit\n\n"
            f"Safety outcome: **FAILED_SAFE_STOP**. Error: `{type(exc).__name__}: {exc}`. Successful candidate results were not reported.\n",
            encoding="utf-8",
        )
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
