"""Ownership-aware aggregation-only Phase 10.1 workload preflight.

Reads the validated cleaned Parquet in Spark groupBy aggregations. It never
joins observations or materializes observation/object-pair rows. Outputs are
written only under this Phase 10.1 directory after full reconciliation.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))

from pyspark import StorageLevel
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, countDistinct, date_sub, lit, max as spark_max, min as spark_min, to_date

from windowed_preflight import (
    BLOCK_COLUMNS,
    CLEANED_PATH,
    HARD_MIN_DISK,
    MIN_AVAILABLE_MEMORY,
    MIN_START_DISK,
    MAX_PROCESS_TREE_RSS,
    PAIR_BUDGET,
    ResourceGuard,
    ResourceLimitExceeded,
    _as_date,
    _iso,
    _strict_valid,
)
from similarity_pilot import add_block_columns
from similarity_preflight import THRESHOLDS, create_spark_session
from ownership_aware_preflight.ownership_semantics import OwnedBlockTrie

OUT = Path(__file__).resolve().parent
DAILY_CSV = OUT / "daily_ownership_workload_bounds.csv"
SUMMARY_JSON = OUT / "ownership_preflight_summary.json"
METHODOLOGY = OUT / "METHODOLOGY.md"
AUDIT = OUT / "verification_audit.md"
PHASE10_DAILY = ROOT / "visualizations" / "windowed_preflight" / "daily_window_preflight.csv"
PHASE10_SUMMARY = ROOT / "visualizations" / "windowed_preflight" / "windowed_preflight_summary.json"
IDENTITY_JSON = ROOT / "visualizations" / "similarity_analysis" / "identity_validation.json"
WINDOW_PARTITIONS = 512


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _aggregate_owner_partition(rows: Iterator[Any], object_caps: dict[str, int]) -> Iterator[dict[str, Any]]:
    """Build two date-role tries and return scalar bounds for each owner date."""
    for owner_day, owned_rows in itertools.groupby(rows, key=lambda row: _as_date(row["owner_date"])):
        tries = {"core": OwnedBlockTrie(), "following": OwnedBlockTrie()}
        role_observations = {"core": 0, "following": 0}
        for role, role_rows in itertools.groupby(owned_rows, key=lambda row: row["endpoint_side"]):
            if role not in tries:
                raise ValueError(f"Unexpected endpoint role: {role}")
            tree = tries[role]
            for row in role_rows:
                key = tuple(int(row[name]) for name in BLOCK_COLUMNS)
                obs = int(row["observations"])
                objects = int(row["object_incidence"])
                tree.insert(key, obs, objects)
                role_observations[role] += obs

        within = tries["core"].compatible_pair_bound(tries["core"], same_endpoint_date=True)
        cross = tries["core"].compatible_pair_bound(tries["following"], same_endpoint_date=False)
        object_cap = object_caps.get(_iso(owner_day), 0)
        yield {
            "window_id": _iso(owner_day),
            "core_observations_from_blocks": role_observations["core"],
            "following_date_observations_from_blocks": role_observations["following"],
            "core_occupied_block_groups": tries["core"].group_count,
            "following_occupied_block_groups": tries["following"].group_count,
            "within_core_block_pair_combinations": within["compatible_block_group_combinations"],
            "core_to_following_block_pair_combinations": cross["compatible_block_group_combinations"],
            "within_core_observation_pair_upper_bound": within["observation_pair_upper_bound"],
            "core_to_following_observation_pair_upper_bound": cross["observation_pair_upper_bound"],
            "owned_observation_pair_upper_bound": within["observation_pair_upper_bound"] + cross["observation_pair_upper_bound"],
            "owned_object_pair_upper_bound": min(
                within["object_pair_incidence_upper_bound"] + cross["object_pair_incidence_upper_bound"],
                object_cap,
            ),
            "endpoint_object_incidence_upper_bound": within["object_pair_incidence_upper_bound"] + cross["object_pair_incidence_upper_bound"],
        }


def _nearest_rank(values: list[int], quantile: float) -> int:
    return sorted(values)[max(0, math.ceil(quantile * len(values)) - 1)]


def _run_semantic_tests() -> dict[str, Any]:
    import io
    import unittest

    suite = unittest.defaultTestLoader.loadTestsFromName("ownership_aware_preflight.test_ownership_semantics")
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=0).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Ownership semantic tests failed:\n" + output.getvalue())
    return {"status": "PASS", "tests_run": result.testsRun, "failures": 0, "errors": 0, "test_output": output.getvalue().strip()}


def _validate_input_artifacts(phase10: dict[str, Any], rows: list[dict[str, str]], identity: dict[str, Any]) -> list[date]:
    expected = phase10["validated_coverage"]
    days = [date.fromisoformat(row["window_id"]) for row in rows]
    if len(days) != phase10["window_workload"]["window_count"] or len(set(days)) != len(days):
        raise ValueError("Phase 10 daily dates are missing or duplicated")
    if days != sorted(days):
        raise ValueError("Phase 10 daily CSV is not date ordered")
    if days[0].isoformat() != expected["start_inclusive"]:
        raise ValueError("Phase 10 start date does not match its validated coverage")
    if (days[-1] + timedelta(days=1)).isoformat() != expected["end_exclusive"]:
        raise ValueError("Phase 10 end date does not match its validated coverage")
    if not identity.get("passed") or int(identity["distinct_occurrence_ids"]) != int(phase10["dataset_reconciliation"]["valid_observation_count"]):
        raise ValueError("Existing Phase 5 full-data occurrence identity validation is missing or inconsistent")
    synthetic = phase10.get("synthetic_validation", {})
    if synthetic.get("status") != "PASS" or synthetic.get("missing_pair_ids") != 0 or synthetic.get("unexpected_pair_ids") != 0:
        raise ValueError("Existing Phase 10 exact-predicate synthetic blocker validation did not pass")
    return days


def _write_docs(summary: dict[str, Any], daily: list[dict[str, Any]]) -> None:
    stats = summary["ownership_workload"]
    compare = summary["window_comparison"]
    methodology = f"""# Phase 10.1 Ownership-Aware Preflight Method

## Scope

This is a separate read-only Spark aggregation using the cleaned Parquet and audited Phase 10 outputs. It does not generate observation/object pairs, execute joins, or alter any prior-phase artifact. It retains the Phase 5 thresholds and the 5,000,000 per-window bound budget.

## Ownership argument

Phase 9 defines the deterministic endpoint order as `(epoch timestamp, occurrence observation_id)` and assigns the pair to the earlier endpoint's local core date. Equal epochs are ordered by stable occurrence ID; the core date is the same for both, so this tie-break does not change the daily owner count. Canonical pair identity sorts the two occurrence IDs without direction.

For a pair passing the one-day epoch threshold, its endpoint local dates must be equal or adjacent. If the earlier endpoint is on core date `d`, the other endpoint is therefore on `d` or `d+1`. The pre-halo date `d−1` remains part of the declared read interval `[d−1, d+2)` but cannot contribute a pair owned by `d`: an endpoint on `d−1` is earlier and owns that pair in the prior core date. The next-date halo is included in the cross-date bound.

The method separately counts (a) compatible block combinations within observations dated `d`, using `n(n−1)/2` within one full block and products across distinct compatible blocks, and (b) compatible block combinations from date `d` to date `d+1`, using the cross-product of their frequencies. The sparse trie follows only occupied same/neighbor block branches across epoch day, mean motion, inclination, eccentricity, circular RAAN, circular argument of perigee, and circular mean anomaly. Angular neighbors wrap modulo 72, 72, and 36 bins. No Cartesian product of neighbor-bin offsets is formed.

This is **not an exact candidate count**. Cross-date rows are not checked at individual timestamp level, and compatible block bins may contain values failing exact thresholds, same-NORAD exclusion, or other final predicates. Those false positives make the frequency sum a conservative upper bound. Every eligible pair is covered by the within-date or core-to-following-date term and has exactly one earlier-date owner.

## Validation and comparison

- Synthetic tests cover the exact 24-hour boundary, a just-over-boundary case, midnight/date ownership, equal-epoch occurrence-ID ordering, canonical unordered identity, circular bin wrapping, aggregated same-date/cross-date counts, and one-owner-per-pair semantics.
- Production summaries are reconciled against Phase 10's exact daily coverage and strict observation counts. For each day, the Phase 10.1 owner-specific bound must not exceed the Phase 10 conservative three-day full-window bound.
- Phase 5's full-data occurrence identity audit is required and must reconcile to {summary['dataset_reconciliation']['valid_observation_count']:,} valid rows.

## Results

- Windows above 5,000,000: **{stats['windows_exceeding_budget']}/{stats['window_count']}** ({stats['percent_windows_exceeding_budget']:.2f}%).
- Ownership-aware bound distribution: median {stats['median']:,}; p90 {stats['p90']:,}; p95 {stats['p95']:,}; maximum {stats['maximum']:,}.
- Phase 10 baseline: {compare['window_windows_exceeding_budget']}/{stats['window_count']} over budget; median {compare['window_median']:,}; p90 {compare['window_p90']:,}; p95 {compare['window_p95']:,}; maximum {compare['window_maximum']:,}.
- Recommendation: `{summary['decision']}`. A GO permits only consideration of a separately approved bounded pilot.

Scientific limits remain the same as Phase 10: orbital-element similarity and workload bounds do not establish physical proximity, conjunction, collision threat, or collision probability.
"""
    audit = f"""# Phase 10.1 Verification Audit

## Outcome

**PASS — ownership-aware aggregation preflight completed. Decision: `{summary['decision']}`.**

## Safety controls

- Read cleaned Parquet in local Spark only for validity filtering, blocking columns, and groupBy counts.
- No observation-level joins, cross joins, Cartesian operations, pair-row materialization, sampling, Pandas conversion, or candidate generation.
- Phase 1–10 outputs and cleaned Parquet were read-only. Phase 10.1 artifacts are isolated in this directory.
- Resource guard used the existing Phase 10 safeguards: minimum 20 GiB free disk before start; stop below 10 GiB free, below 1 GiB available RAM, or above 4 GiB process-tree RSS.

## Data and ownership reconciliation

| Check | Result |
|---|---:|
| Valid observations | {summary['dataset_reconciliation']['valid_observation_count']:,} |
| Distinct NORAD IDs | {summary['dataset_reconciliation']['distinct_norad_count']:,} |
| Phase 5 occurrence IDs | {summary['dataset_reconciliation']['distinct_occurrence_ids']:,}; duplicate occurrence IDs {summary['dataset_reconciliation']['repeated_occurrence_id_groups']:,} |
| Core dates | {stats['window_count']} unique dates, matching Phase 10 coverage |
| Core observation total | {summary['dataset_reconciliation']['core_observation_sum']:,}, matching valid observations |
| Following-date observation totals | Reconciled to the adjacent Phase 10 core-date counts |
| Full one-day halos | CSV preserves `[d−1, d+2)` read intervals for every date |
| Owner-specific bound <= Phase 10 bound | {summary['window_comparison']['all_owner_bounds_le_phase10']} |
| Output rows | {len(daily)} daily rows; one per validated core date |
| Semantic tests | {summary['synthetic_validation']['status']} ({summary['synthetic_validation']['tests_run']} tests) |
| Pair budget | {stats['windows_exceeding_budget']} windows over {PAIR_BUDGET:,} |

The tie-break `(epoch, occurrence_id)` and direction-independent canonical identity are covered by synthetic unit tests. No production pair identifiers or pair rows are created. Phase 10.1 bound sums are upper bounds, not exact candidates.

## Comparison and recommendation

- Phase 10 full-window bound over budget: {summary['window_comparison']['window_windows_exceeding_budget']}/{stats['window_count']}.
- Ownership-aware bound over budget: {stats['windows_exceeding_budget']}/{stats['window_count']}.
- Ownership-aware median/p90/p95/max: {stats['median']:,} / {stats['p90']:,} / {stats['p95']:,} / {stats['maximum']:,}.
- Decision: `{summary['decision']}`. This decision does not authorize candidate generation. If GO, it only permits review of a separately approved bounded pilot.

## Runtime and resource use

- Runtime: {summary['resources']['runtime_seconds']:.3f} seconds.
- Peak process-tree RSS: {summary['resources']['peak_process_tree_rss_bytes']:,} bytes.
- Minimum available memory: {summary['resources']['minimum_available_system_memory_bytes']:,} bytes.
- Minimum free disk: {summary['resources']['minimum_free_disk_bytes']:,} bytes.
- Spark spill counters were not exposed by the existing PySpark metrics path.

## Scientific and operational limits

The lower owner-specific bound arises from assigning potential pairs to their earlier endpoint date; it is not an exact count of project-predicate candidates. The final exact predicate, same-NORAD exclusion, source occurrence semantics, and any future separately approved candidate execution remain authoritative. No collision probability, physical proximity, conjunction, or operational status is inferred.
"""
    METHODOLOGY.write_text(methodology, encoding="utf-8")
    AUDIT.write_text(audit, encoding="utf-8")


def main() -> None:
    start = time.perf_counter()
    semantic = _run_semantic_tests()
    phase10 = json.loads(PHASE10_SUMMARY.read_text(encoding="utf-8"))
    baseline_rows = _read_csv(PHASE10_DAILY)
    identity = json.loads(IDENTITY_JSON.read_text(encoding="utf-8"))
    core_dates = _validate_input_artifacts(phase10, baseline_rows, identity)
    baseline = {date.fromisoformat(row["window_id"]): row for row in baseline_rows}
    object_caps = {
        row["window_id"]: int(row["full_window_distinct_norad_count"]) * (int(row["full_window_distinct_norad_count"]) - 1) // 2
        for row in baseline_rows
    }
    coverage_start = core_dates[0]
    coverage_end = core_dates[-1] + timedelta(days=1)
    disk_start = __import__("shutil").disk_usage(ROOT).free
    if disk_start < MIN_START_DISK:
        raise ResourceLimitExceeded(f"Requires >=20 GiB free disk; observed {disk_start} bytes")
    guard = ResourceGuard(None)
    guard.start()
    spark = None
    strict: DataFrame | None = None
    owned_groups: DataFrame | None = None
    daily_results: list[dict[str, Any]] = []
    operation_seconds: dict[str, float] = {}
    dataset = {}
    try:
        spark = create_spark_session()
        guard.spark = spark
        spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
        spark.sparkContext.setLogLevel("ERROR")
        strict = _strict_valid(spark).persist(StorageLevel.DISK_ONLY)
        t0 = time.perf_counter()
        row = strict.agg(
            count("*").alias("observations"),
            countDistinct("norad_id").alias("objects"),
            spark_min("epoch").alias("min_epoch"),
            spark_max("epoch").alias("max_epoch"),
        ).first()
        dataset = {"valid_observation_count": int(row["observations"]), "distinct_norad_count": int(row["objects"]), "minimum_epoch": row["min_epoch"].isoformat(), "maximum_epoch": row["max_epoch"].isoformat()}
        expected_data = phase10["dataset_reconciliation"]
        if dataset["valid_observation_count"] != int(expected_data["valid_observation_count"]) or dataset["distinct_norad_count"] != int(expected_data["distinct_norad_count"]):
            raise ValueError("Phase 10.1 strict observations or distinct NORAD IDs do not reconcile to Phase 10")
        operation_seconds["strict_dataset_reconciliation"] = time.perf_counter() - t0

        guard.check()
        t0 = time.perf_counter()
        grouped = add_block_columns(strict).withColumn("observation_date", to_date("epoch")).groupBy(
            "observation_date", *BLOCK_COLUMNS
        ).agg(
            count("*").alias("observations"),
            countDistinct("norad_id").alias("distinct_norad_in_block"),
        )
        core_side = grouped.filter(
            (col("observation_date") >= lit(coverage_start.isoformat()).cast("date"))
            & (col("observation_date") < lit(coverage_end.isoformat()).cast("date"))
        ).select(
            col("observation_date").alias("owner_date"), lit("core").alias("endpoint_side"),
            *BLOCK_COLUMNS, "observations", col("distinct_norad_in_block").alias("object_incidence"),
        )
        following_side = grouped.select(
            date_sub(col("observation_date"), 1).alias("owner_date"), lit("following").alias("endpoint_side"),
            *BLOCK_COLUMNS, "observations", col("distinct_norad_in_block").alias("object_incidence"),
        ).filter(
            (col("owner_date") >= lit(coverage_start.isoformat()).cast("date"))
            & (col("owner_date") < lit(coverage_end.isoformat()).cast("date"))
        )
        owned_groups = core_side.unionByName(following_side).repartition(WINDOW_PARTITIONS, col("owner_date")).sortWithinPartitions(
            "owner_date", "endpoint_side", *BLOCK_COLUMNS
        ).persist(StorageLevel.DISK_ONLY)
        grouped_count = owned_groups.count()
        operation_seconds["daily_block_frequency_aggregation"] = time.perf_counter() - t0
        strict.unpersist(blocking=False)
        strict = None

        guard.check()
        t0 = time.perf_counter()
        caps_broadcast = spark.sparkContext.broadcast(object_caps)
        select = owned_groups.select("owner_date", "endpoint_side", *BLOCK_COLUMNS, "observations", "object_incidence").sortWithinPartitions(
            "owner_date", "endpoint_side", *BLOCK_COLUMNS
        )
        part_results = select.rdd.mapPartitions(lambda rows: _aggregate_owner_partition(rows, caps_broadcast.value)).collect()
        caps_broadcast.destroy()
        result_by_date = {date.fromisoformat(row["window_id"]): row for row in part_results}
        if len(result_by_date) != len(part_results):
            raise ValueError("Spark partition summaries repeated an owner date")

        for day in core_dates:
            prior = baseline[day]
            result = result_by_date.get(day, {
                "core_observations_from_blocks": 0, "following_date_observations_from_blocks": 0,
                "core_occupied_block_groups": 0, "following_occupied_block_groups": 0,
                "within_core_block_pair_combinations": 0, "core_to_following_block_pair_combinations": 0,
                "within_core_observation_pair_upper_bound": 0, "core_to_following_observation_pair_upper_bound": 0,
                "owned_observation_pair_upper_bound": 0, "owned_object_pair_upper_bound": 0,
            })
            core_count = int(prior["core_observation_count"])
            next_day = day + timedelta(days=1)
            next_count = int(baseline[next_day]["core_observation_count"]) if next_day in baseline else 0
            if result["core_observations_from_blocks"] != core_count or result["following_date_observations_from_blocks"] != next_count:
                raise ValueError(f"Endpoint-date block observations do not reconcile for {day}")
            bound = int(result["owned_observation_pair_upper_bound"])
            original = int(prior["observation_pair_upper_bound"])
            if bound > original:
                raise ValueError(f"Owner-specific bound exceeds Phase 10 bound for {day}: {bound} > {original}")
            if bound > (core_count + next_count) * (core_count + next_count - 1) // 2:
                raise ValueError(f"Owner-specific bound exceeds all pairs in endpoint dates for {day}")
            daily_results.append({
                "window_id": _iso(day),
                "core_start_inclusive": _iso(day), "core_end_exclusive": _iso(day + timedelta(days=1)),
                "read_start_inclusive": _iso(day - timedelta(days=1)), "read_end_exclusive": _iso(day + timedelta(days=2)),
                "owner_endpoint_dates": f"{_iso(day)} and {_iso(next_day)}",
                "core_observation_count": core_count, "following_date_observation_count": next_count,
                "pre_halo_observation_count": int(baseline[day - timedelta(days=1)]["core_observation_count"]) if day - timedelta(days=1) in baseline else 0,
                "full_window_observation_count": int(prior["full_window_observation_count"]),
                "core_occupied_block_groups": int(result["core_occupied_block_groups"]),
                "following_occupied_block_groups": int(result["following_occupied_block_groups"]),
                "within_core_block_pair_combinations": int(result["within_core_block_pair_combinations"]),
                "core_to_following_block_pair_combinations": int(result["core_to_following_block_pair_combinations"]),
                "compatible_owned_block_pair_combinations": int(result["within_core_block_pair_combinations"] + result["core_to_following_block_pair_combinations"]),
                "within_core_observation_pair_upper_bound": int(result["within_core_observation_pair_upper_bound"]),
                "core_to_following_observation_pair_upper_bound": int(result["core_to_following_observation_pair_upper_bound"]),
                "ownership_aware_observation_pair_upper_bound": bound,
                "ownership_aware_unique_object_pair_upper_bound": int(result["owned_object_pair_upper_bound"]),
                "window_full_window_observation_pair_upper_bound": original,
                "bound_reduction_from_phase10": original - bound,
                "bound_reduction_percent_from_phase10": round((original - bound) / original * 100, 6) if original else 0.0,
                "pair_budget": PAIR_BUDGET,
                "budget_status": "WITHIN_BUDGET" if bound <= PAIR_BUDGET else "NO_GO",
            })
        operation_seconds["ownership_aware_sparse_trie_aggregation"] = time.perf_counter() - t0
        if sum(int(row["core_observation_count"]) for row in daily_results) != dataset["valid_observation_count"]:
            raise ValueError("Core-day observations do not reconcile to the strict full dataset")
        if len(daily_results) != len(core_dates):
            raise ValueError("Ownership-aware output does not cover every Phase 10 date")

        owner_bounds = [int(row["ownership_aware_observation_pair_upper_bound"]) for row in daily_results]
        window_bounds = [int(row["window_full_window_observation_pair_upper_bound"]) for row in daily_results]
        exceeded = sum(value > PAIR_BUDGET for value in owner_bounds)
        window_exceeded = sum(value > PAIR_BUDGET for value in window_bounds)
        decision = "NO_GO_WINDOW_BUDGET_EXCEEDED" if exceeded else "GO_FOR_SEPARATELY_APPROVED_BOUNDED_PILOT"
        resources = {
            "runtime_seconds": round(time.perf_counter() - start, 3),
            "operation_seconds": operation_seconds,
            "starting_free_disk_bytes": disk_start,
            "minimum_free_disk_bytes": guard.min_free_disk,
            "ending_free_disk_bytes": __import__("shutil").disk_usage(ROOT).free,
            "peak_process_tree_rss_bytes": guard.peak_rss,
            "minimum_available_system_memory_bytes": guard.min_available,
            "spark_master": spark.sparkContext.master,
            "spark_driver_memory": spark.conf.get("spark.driver.memory", "Spark default"),
            "spark_shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
            "spark_adaptive_execution": spark.conf.get("spark.sql.adaptive.enabled"),
            "spill_metrics": "Not exposed by the existing local PySpark metrics path.",
        }
        summary = {
            "phase": "10.1",
            "assessment_type": "ownership_aware_read_only_preflight",
            "decision": decision,
            "candidate_generation_executed": False,
            "observation_pair_rows_generated": False,
            "object_pair_rows_generated": False,
            "self_join_executed": False,
            "cross_join_executed": False,
            "cleaned_parquet_modified": False,
            "phase1_to_10_outputs_modified": False,
            "dataset_reconciliation": {
                **dataset,
                "core_observation_sum": sum(int(row["core_observation_count"]) for row in daily_results),
                "distinct_occurrence_ids": int(identity["distinct_occurrence_ids"]),
                "repeated_occurrence_id_groups": int(identity["repeated_occurrence_id_groups"]),
            },
            "coverage": {
                "start_inclusive": _iso(coverage_start), "end_exclusive": _iso(coverage_end),
                "core_window_count": len(core_dates), "pre_halo_days": 1, "post_halo_days": 1,
                "read_interval": "[d−1 day, d+2 days)",
                "owner_endpoint_dates": "d and d+1; pairs with earlier endpoint d−1 belong to the preceding owner date",
            },
            "ownership_rule": {
                "anchor_order": "(epoch timestamp, stable occurrence_observation_id)",
                "owner_date": "local calendar date of earlier endpoint under Asia/Kolkata session timezone",
                "equal_epochs": "occurrence ID breaks the endpoint ordering tie; both endpoints remain in the same owner date",
                "canonical_unordered_identity": "sort the two stable occurrence IDs; no IDs or pair rows are generated in this preflight",
            },
            "thresholds_project_defined": THRESHOLDS,
            "synthetic_validation": semantic,
            "window_blocker_recall_validation": {
                "status": phase10["synthetic_validation"]["status"],
                "reference_pairs": phase10["synthetic_validation"]["unblocked_exact_pair_count"],
                "blocked_pairs": phase10["synthetic_validation"]["blocked_exact_pair_count"],
                "missing_pairs": phase10["synthetic_validation"]["missing_pair_ids"],
                "unexpected_pairs": phase10["synthetic_validation"]["unexpected_pair_ids"],
            },
            "block_aggregation": {
                "grouped_input_rows": grouped_count,
                "block_key_dimensions": ["epoch_day", "mean_motion", "inclination", "eccentricity", "circular_raan", "circular_arg_perigee", "circular_mean_anomaly"],
                "uses_exact_timestamp_pair_filter": False,
                "uses_final_orbital_predicate": False,
                "independent_feature_selectivities_multiplied": False,
                "bound_semantics": "Conservative count of block-compatible observation combinations owned by each date, not an exact candidate count.",
                "object_pair_bound_semantics": "Block-local object incidence products capped by the Phase 10 three-day distinct-object maximum; conservative upper bound.",
            },
            "ownership_workload": {
                "window_count": len(owner_bounds),
                "windows_exceeding_budget": exceeded,
                "percent_windows_exceeding_budget": round(exceeded / len(owner_bounds) * 100, 4),
                "minimum": min(owner_bounds), "mean": statistics.mean(owner_bounds),
                "median": statistics.median(owner_bounds), "p90": _nearest_rank(owner_bounds, 0.90),
                "p95": _nearest_rank(owner_bounds, 0.95), "maximum": max(owner_bounds),
                "top_workload_dates": sorted(
                    [{"date": r["window_id"], "ownership_aware_upper_bound": int(r["ownership_aware_observation_pair_upper_bound"]), "window_full_window_upper_bound": int(r["window_full_window_observation_pair_upper_bound"])} for r in daily_results],
                    key=lambda r: (-r["ownership_aware_upper_bound"], r["date"]),
                )[:10],
            },
            "window_comparison": {
                "window_windows_exceeding_budget": window_exceeded,
                "window_median": statistics.median(window_bounds),
                "window_p90": _nearest_rank(window_bounds, 0.90),
                "window_p95": _nearest_rank(window_bounds, 0.95),
                "window_maximum": max(window_bounds),
                "all_owner_bounds_le_phase10": all(a <= b for a, b in zip(owner_bounds, window_bounds)),
                "median_reduction": statistics.median(window_bounds) - statistics.median(owner_bounds),
                "median_reduction_percent": round((1 - statistics.median(owner_bounds) / statistics.median(window_bounds)) * 100, 4) if statistics.median(window_bounds) else 0,
                "windows_reduced": sum(a < b for a, b in zip(owner_bounds, window_bounds)),
                "budget_recommendation_changed": (window_exceeded > 0) != (exceeded > 0),
            },
            "resources": resources,
        }

        # Validate the completed in-memory deliverables before writing anything.
        if summary["window_comparison"]["all_owner_bounds_le_phase10"] is not True:
            raise ValueError("At least one ownership bound exceeds the Phase 10 baseline")
        if len(daily_results) != phase10["validated_coverage"]["core_window_count"]:
            raise ValueError("Daily result count differs from Phase 10 coverage")
        OUT.mkdir(parents=True, exist_ok=True)
        _write_csv(DAILY_CSV, list(daily_results[0].keys()), daily_results)
        temp_json = SUMMARY_JSON.with_suffix(".json.tmp")
        temp_json.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        temp_json.replace(SUMMARY_JSON)
        _write_docs(summary, daily_results)

        # Read back outputs and reconcile persisted values.
        saved_rows = _read_csv(DAILY_CSV)
        saved_summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        if len(saved_rows) != len(core_dates) or len({r["window_id"] for r in saved_rows}) != len(core_dates):
            raise ValueError("Persisted ownership CSV date/count validation failed")
        if sum(int(r["core_observation_count"]) for r in saved_rows) != dataset["valid_observation_count"]:
            raise ValueError("Persisted core observation counts do not reconcile")
        if sum(int(r["ownership_aware_observation_pair_upper_bound"]) > PAIR_BUDGET for r in saved_rows) != exceeded:
            raise ValueError("Persisted over-budget count does not reconcile")
        if saved_summary["decision"] != decision:
            raise ValueError("Persisted JSON decision differs from validated in-memory decision")
        print(json.dumps({"decision": decision, "window_count": len(core_dates), "windows_over_budget": exceeded, "median": summary["ownership_workload"]["median"], "p90": summary["ownership_workload"]["p90"], "p95": summary["ownership_workload"]["p95"], "maximum": summary["ownership_workload"]["maximum"], "runtime_seconds": resources["runtime_seconds"]}, indent=2))
    except ResourceLimitExceeded:
        raise
    finally:
        try:
            if owned_groups is not None:
                owned_groups.unpersist(blocking=False)
            if strict is not None:
                strict.unpersist(blocking=False)
            if spark is not None:
                spark.stop()
        finally:
            guard.close()


if __name__ == "__main__":
    main()
