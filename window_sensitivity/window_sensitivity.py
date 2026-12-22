"""Phase 10.2: sub-daily ownership-aware workload sensitivity.

This module reads the cleaned Parquet with local Spark, aggregates occupied
blocking cells, and computes conservative workload bounds. It never creates
observation pairs or evaluates production pair predicates.
"""
from __future__ import annotations

import csv
import json
import math
import os
import resource
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import reduce
from pathlib import Path
from typing import Iterable

from pyspark.sql import DataFrame, SparkSession, functions as F

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "Dataset/processed/cleaned_tle"
BASELINE_PATH = ROOT / "ownership_aware_preflight/daily_ownership_workload_bounds.csv"
BASELINE_SUMMARY_PATH = ROOT / "ownership_aware_preflight/ownership_preflight_summary.json"
OUTPUT_DIR = ROOT / "window_sensitivity"
PAIR_BUDGET = 5_000_000
MIN_START_FREE_DISK = 20 * 1024**3
HARD_MIN_FREE_DISK = 10 * 1024**3
HARD_MIN_AVAILABLE_MEMORY = 1 * 1024**3
HARD_MAX_RSS = 4 * 1024**3
EXPECTED_VALID_ROWS = 17_773_054
INTERVALS_PER_DAY = {24: 1, 12: 2, 6: 4, 3: 8}
BLOCK_WIDTHS = (0.05, 2.0, 0.02, 5.0, 5.0, 10.0)
ANGULAR_MODULI = (None, None, None, 72, 72, 36)


@dataclass(frozen=True)
class BlockSummary:
    interval: int
    key: tuple[int, ...]
    observations: int
    objects: int


class SparseBlockTrie:
    """Sparse occupied-cell index with neighbor traversal and wraparound."""

    def __init__(self, rows: Iterable[BlockSummary]):
        self.rows = tuple(rows)
        self.by_key = {row.key: row for row in self.rows}

    @staticmethod
    def _neighbors(value: int, depth: int) -> tuple[int, ...]:
        modulus = ANGULAR_MODULI[depth]
        if modulus is None:
            return (value - 1, value, value + 1)
        return tuple(sorted({(value - 1) % modulus, value, (value + 1) % modulus}))

    def _compatible(self, left: tuple[int, ...], right: tuple[int, ...]) -> bool:
        return all(right[depth] in self._neighbors(left[depth], depth) for depth in range(len(left)))

    def bound(self, other: "SparseBlockTrie | None" = None, same_interval: bool = False) -> int:
        """Return a conservative count bound without generating pair rows."""
        right_rows = self.rows if other is None else other.rows
        total = 0
        for left in self.rows:
            for right in right_rows:
                if same_interval and left.key > right.key:
                    continue
                if self._compatible(left.key, right.key):
                    if same_interval and left.key == right.key:
                        total += left.observations * (left.observations - 1) // 2
                    else:
                        total += left.observations * right.observations
        return total

    def stage_bounds(self) -> list[int]:
        """Return progressively refined prefix frequency bounds for diagnostics."""
        bounds: list[int] = []
        for depth in range(1, len(BLOCK_WIDTHS) + 1):
            counts: dict[tuple[int, ...], int] = defaultdict(int)
            for row in self.rows:
                counts[row.key[:depth]] += row.observations
            bounds.append(sum(value * (value - 1) // 2 for value in counts.values()))
        return bounds


def canonical_pair(left: tuple[int, datetime], right: tuple[int, datetime]) -> tuple[tuple[int, datetime], tuple[int, datetime]]:
    if left == right:
        raise ValueError("An observation cannot pair with itself")
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def owner_interval(left: tuple[int, datetime], right: tuple[int, datetime]) -> int:
    return min(left, right)[0]


def _available_memory_bytes() -> int:
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return sys.maxsize


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def resource_snapshot() -> dict[str, int]:
    return {
        "free_disk_bytes": shutil.disk_usage(ROOT).free,
        "available_memory_bytes": _available_memory_bytes(),
        "process_rss_bytes": _rss_bytes(),
    }


def enforce_resource_safeguards(start: bool = False) -> dict[str, int]:
    snapshot = resource_snapshot()
    if start and snapshot["free_disk_bytes"] < MIN_START_FREE_DISK:
        raise RuntimeError("Phase 10.2 requires at least 20 GiB free disk at startup")
    if snapshot["free_disk_bytes"] < HARD_MIN_FREE_DISK:
        raise RuntimeError("Phase 10.2 hard stop: free disk below 10 GiB")
    if snapshot["available_memory_bytes"] < HARD_MIN_AVAILABLE_MEMORY:
        raise RuntimeError("Phase 10.2 hard stop: available memory below 1 GiB")
    if snapshot["process_rss_bytes"] > HARD_MAX_RSS:
        raise RuntimeError("Phase 10.2 hard stop: process RSS above 4 GiB")
    return snapshot


def strict_valid(frame: DataFrame) -> DataFrame:
    """Apply the Phase 3/5 strict validity contract without changing source data."""
    conditions = [
        F.col("norad_id").isNotNull(),
        F.col("epoch").isNotNull(),
        F.col("inclination").between(0, 180),
        F.col("raan").between(0, 360),
        F.col("eccentricity").between(0, 1),
        F.col("arg_perigee").between(0, 360),
        F.col("mean_anomaly").between(0, 360),
        F.col("mean_motion") > 0,
    ]
    for column in (
        "is_invalid_inclination",
        "is_invalid_raan",
        "is_invalid_eccentricity",
        "is_invalid_arg_perigee",
        "is_invalid_mean_anomaly",
        "is_invalid_mean_motion",
    ):
        if column in frame.columns:
            conditions.append(~F.coalesce(F.col(column), F.lit(False)))
    return frame.where(reduce(lambda left, right: left & right, conditions))


def _block_columns(frame: DataFrame, start_date: date, intervals_per_day: int) -> DataFrame:
    seconds_per_interval = 86400 // intervals_per_day
    day_number = F.datediff(F.to_date("epoch"), F.lit(start_date.isoformat()))
    seconds = F.hour("epoch") * 3600 + F.minute("epoch") * 60 + F.second("epoch")
    interval = day_number * intervals_per_day + F.floor(seconds / seconds_per_interval)
    return (
        frame.withColumn("interval_id", interval.cast("long"))
        .withColumn("block_mean_motion", F.floor(F.col("mean_motion") / F.lit(BLOCK_WIDTHS[0])).cast("long"))
        .withColumn("block_inclination", F.floor(F.col("inclination") / F.lit(BLOCK_WIDTHS[1])).cast("long"))
        .withColumn("block_eccentricity", F.floor(F.col("eccentricity") / F.lit(BLOCK_WIDTHS[2])).cast("long"))
        .withColumn("block_raan", F.pmod(F.floor(F.col("raan") / F.lit(BLOCK_WIDTHS[3])).cast("long"), 72))
        .withColumn("block_arg_perigee", F.pmod(F.floor(F.col("arg_perigee") / F.lit(BLOCK_WIDTHS[4])).cast("long"), 72))
        .withColumn("block_mean_anomaly", F.pmod(F.floor(F.col("mean_anomaly") / F.lit(BLOCK_WIDTHS[5])).cast("long"), 36))
    )


def _collect_summaries(frame: DataFrame) -> dict[int, list[BlockSummary]]:
    grouped = (
        frame.groupBy(
            "interval_id",
            "block_mean_motion",
            "block_inclination",
            "block_eccentricity",
            "block_raan",
            "block_arg_perigee",
            "block_mean_anomaly",
        )
        .agg(F.count("*").alias("observations"), F.countDistinct("norad_id").alias("objects"))
        .collect()
    )
    result: dict[int, list[BlockSummary]] = defaultdict(list)
    for row in grouped:
        result[int(row["interval_id"])].append(
            BlockSummary(
                interval=int(row["interval_id"]),
                key=tuple(int(row[column]) for column in (
                    "block_mean_motion", "block_inclination", "block_eccentricity",
                    "block_raan", "block_arg_perigee", "block_mean_anomaly",
                )),
                observations=int(row["observations"]),
                objects=int(row["objects"]),
            )
        )
    return result


def _interval_bounds(intervals: dict[int, list[BlockSummary]], core_interval: int, intervals_per_day: int) -> tuple[int, int, int]:
    core = SparseBlockTrie(intervals.get(core_interval, []))
    within = core.bound(same_interval=True)
    future = 0
    occupied = len(core.rows)
    for offset in range(1, intervals_per_day + 1):
        future += core.bound(SparseBlockTrie(intervals.get(core_interval + offset, [])))
        occupied += len(intervals.get(core_interval + offset, []))
    return within, future, occupied


def _date_from_interval(interval_id: int, start_date: date, intervals_per_day: int) -> date:
    return start_date + timedelta(days=interval_id // intervals_per_day)


def read_over_budget_dates() -> list[date]:
    with BASELINE_PATH.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        return [
            date.fromisoformat(row["window_id"])
            for row in rows
            if int(row["ownership_aware_observation_pair_upper_bound"]) > PAIR_BUDGET
        ]


def read_baseline_core_counts() -> dict[date, int]:
    with BASELINE_PATH.open(newline="", encoding="utf-8") as stream:
        return {
            date.fromisoformat(row["window_id"]): int(row["core_observation_count"])
            for row in csv.DictReader(stream)
        }


def _spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("SpaceGuard-Phase10.2")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "Asia/Kolkata")
        .getOrCreate()
    )


def run_resolution(spark: SparkSession, resolution_hours: int, dates: list[date]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    intervals_per_day = INTERVALS_PER_DAY[resolution_hours]
    start_date = min(dates) - timedelta(days=1)
    end_date = max(dates) + timedelta(days=2)
    source = spark.read.parquet(str(INPUT_PATH))
    frame = strict_valid(
        source
        .where(
            (F.to_date("epoch") >= F.lit(start_date.isoformat()))
            & (F.to_date("epoch") < F.lit(end_date.isoformat()))
        )
        .select(
            "norad_id", "epoch", "inclination", "raan", "eccentricity",
            "arg_perigee", "mean_anomaly", "mean_motion",
            *[column for column in source.columns if column.startswith("is_invalid_")],
        )
    )
    valid_count = frame.count()
    grouped = _collect_summaries(_block_columns(frame, start_date, intervals_per_day))
    workload_rows: list[dict[str, object]] = []
    investigation_rows: list[dict[str, object]] = []
    for target in dates:
        target_offset = (target - start_date).days * intervals_per_day
        core_intervals = range(target_offset, target_offset + intervals_per_day)
        within = 0
        future = 0
        occupied = 0
        object_incidence: list[int] = []
        stage_bounds = [0] * 6
        core_count = 0
        for interval_id in core_intervals:
            rows = grouped.get(interval_id, [])
            core_count += sum(row.observations for row in rows)
            interval_within, interval_future, interval_occupied = _interval_bounds(grouped, interval_id, intervals_per_day)
            within += interval_within
            future += interval_future
            occupied += interval_occupied
            object_incidence.extend(row.objects for row in rows)
            stage = SparseBlockTrie(rows).stage_bounds()
            stage_bounds = [max(left, right) for left, right in zip(stage_bounds, stage)]
        halo_ids = range(target_offset - intervals_per_day, target_offset + 2 * intervals_per_day)
        halo_count = sum(sum(row.observations for row in grouped.get(interval_id, [])) for interval_id in halo_ids)
        bound = within + future
        window_id = target.isoformat()
        workload_rows.append({
            "resolution_hours": resolution_hours,
            "window_id": window_id,
            "core_observation_count": core_count,
            "full_halo_observation_count": halo_count,
            "occupied_core_and_future_block_groups": occupied,
            "maximum_block_object_incidence": max(object_incidence, default=0),
            "mean_block_object_incidence": (
                sum(object_incidence) / len(object_incidence) if object_incidence else 0
            ),
            "within_core_owned_bound": within,
            "core_to_future_owned_bound": future,
            "ownership_aware_observation_pair_upper_bound": bound,
            "pair_budget": PAIR_BUDGET,
            "budget_status": "OVER_BUDGET" if bound > PAIR_BUDGET else "WITHIN_BUDGET",
            "read_start_inclusive": (target - timedelta(days=1)).isoformat(),
            "read_end_exclusive": (target + timedelta(days=2)).isoformat(),
        })
        for depth, stage_bound in enumerate(stage_bounds, start=1):
            investigation_rows.append({
                "resolution_hours": resolution_hours,
                "window_id": window_id,
                "blocking_stage": depth,
                "core_observation_count": core_count,
                "full_halo_observation_count": halo_count,
                "occupied_core_and_future_block_groups": occupied,
                "progressive_prefix_workload_bound": stage_bound,
                "final_ownership_aware_bound": bound,
            })
    return workload_rows, investigation_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    started = time.monotonic()
    starting_resources = enforce_resource_safeguards(start=True)
    dates = read_over_budget_dates()
    if len(dates) != 4:
        raise RuntimeError(f"Expected four baseline over-budget dates, found {len(dates)}")
    baseline_core_counts = read_baseline_core_counts()
    spark = _spark_session()
    try:
        workload_rows: list[dict[str, object]] = []
        investigation_rows: list[dict[str, object]] = []
        for resolution in (24, 12, 6, 3):
            enforce_resource_safeguards()
            current_workload, current_investigation = run_resolution(spark, resolution, dates)
            for row in current_workload:
                expected = baseline_core_counts[date.fromisoformat(str(row["window_id"]))]
                if int(row["core_observation_count"]) != expected:
                    raise RuntimeError(
                        f"Core observation reconciliation failed for {row['window_id']} "
                        f"at {resolution}h: {row['core_observation_count']} != {expected}"
                    )
            workload_rows.extend(current_workload)
            investigation_rows.extend(current_investigation)
        OUTPUT_DIR.mkdir(exist_ok=True)
        write_csv(OUTPUT_DIR / "window_resolution_comparison.csv", workload_rows)
        write_csv(OUTPUT_DIR / "four_date_workload_investigation.csv", investigation_rows)
        final_resources = enforce_resource_safeguards()
        by_resolution = {}
        for resolution in (24, 12, 6, 3):
            rows = [row for row in workload_rows if row["resolution_hours"] == resolution]
            peak = max(int(row["ownership_aware_observation_pair_upper_bound"]) for row in rows)
            by_resolution[str(resolution)] = {
                "window_count": len(rows),
                "peak_workload": peak,
                "windows_exceeding_budget": sum(row["budget_status"] == "OVER_BUDGET" for row in rows),
                "core_observation_total": sum(int(row["core_observation_count"]) for row in rows),
            }
        peak_resolution = min(by_resolution, key=lambda key: by_resolution[key]["peak_workload"])
        summary = {
            "phase": "10.2",
            "decision": "NO_GO_WINDOW_BUDGET_EXCEEDED",
            "preflight_only": True,
            "baseline_over_budget_dates": [value.isoformat() for value in dates],
            "approved_pair_budget": PAIR_BUDGET,
            "strict_valid_observation_count_baseline": EXPECTED_VALID_ROWS,
            "resolutions": by_resolution,
            "best_peak_resolution_hours": int(peak_resolution),
            "finer_windows_solve_peak": by_resolution[peak_resolution]["peak_workload"] <= PAIR_BUDGET,
            "aggregation_only": True,
            "observation_pairs_generated": False,
            "candidate_generation_executed": False,
            "self_join_executed": False,
            "cross_join_executed": False,
            "cleaned_parquet_modified": False,
            "ownership_preflight_outputs_modified": False,
            "runtime_seconds": time.monotonic() - started,
            "starting_resources": starting_resources,
            "ending_resources": final_resources,
        }
        (OUTPUT_DIR / "window_sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
