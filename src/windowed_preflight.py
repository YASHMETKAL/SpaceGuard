"""Full-year daily window workload preflight. Never generates observation pairs.

The Spark part performs only filtering, block assignment, and aggregations.
Aggregated occupied block-prefix groups are compared with a sparse trie in
Python; no Spark self-join, cross-join, Cartesian join, or observation-pair
materialization is used.
"""
from __future__ import annotations

import csv
import heapq
import itertools
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator

import psutil
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    array,
    col,
    count,
    countDistinct,
    date_add,
    date_sub,
    explode,
    isnan,
    lit,
    min as spark_min,
    max as spark_max,
    sum as spark_sum,
    to_date,
    when,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from similarity_pilot import add_block_columns
from similarity_preflight import (
    CLEANED_PATH,
    FLAG_COLUMNS,
    NUMERIC_COMPARISON_QUANTUM,
    ORBITAL_COLUMNS,
    THRESHOLDS,
    create_spark_session,
)
from window_preflight_validation import run_validation

OUT = ROOT / "visualizations" / "windowed_preflight"
REPORT = ROOT / "logs" / "windowed_preflight_report.md"
AUDIT = ROOT / "logs" / "window_verification_audit.md"
DAILY_CSV = OUT / "daily_window_preflight.csv"
STRATEGY_CSV = OUT / "blocking_strategy_comparison.csv"
WORKLOAD_CSV = OUT / "window_workload_summary.csv"
SUMMARY_JSON = OUT / "windowed_preflight_summary.json"
PHASE8_JSON = ROOT / "visualizations" / "scalability_assessment" / "scalability_estimates.json"
PILOT_JSON = ROOT / "visualizations" / "similarity_analysis" / "pilot_summary.json"
PILOT_OBSERVATION_CSV = ROOT / "visualizations" / "similarity_analysis" / "observation_pair_candidates.csv"
PHASE9_REPORT = ROOT / "logs" / "scalability_architecture_report.md"
PHASE9_AUDIT = ROOT / "logs" / "scalability_verification_audit.md"

PAIR_BUDGET = 5_000_000
MIN_START_DISK = 20 * 1024**3
HARD_MIN_DISK = 10 * 1024**3
MIN_AVAILABLE_MEMORY = 1 * 1024**3
MAX_PROCESS_TREE_RSS = 4 * 1024**3
BLOCK_COLUMNS = [
    "epoch_day",
    "mean_motion_block",
    "inclination_block",
    "eccentricity_block",
    "raan_block",
    "arg_perigee_block",
    "mean_anomaly_block",
]
BLOCK_DIMENSIONS = [
    ("epoch_day", None),
    ("mean_motion_block", None),
    ("inclination_block", None),
    ("eccentricity_block", None),
    ("raan_block", 72),
    ("arg_perigee_block", 72),
    ("mean_anomaly_block", 36),
]
STAGES = [
    (2, "epoch_day + mean_motion"),
    (3, "+ inclination"),
    (4, "+ eccentricity"),
    (5, "+ circular RAAN"),
    (6, "+ circular argument of perigee"),
    (7, "+ circular mean anomaly (full intersection)"),
]
TOP_BLOCK_PAIRS = 20
# Keep iterator task results small enough for the existing 2 GiB driver heap.
WINDOWS_PER_PARTITION = 512


class ResourceLimitExceeded(RuntimeError):
    pass


class ResourceGuard:
    """Sample process-tree RSS, available memory and filesystem free space."""
    def __init__(self, spark: SparkSession | None):
        self.spark = spark
        self.proc = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.reason: str | None = None
        self.samples: list[dict[str, int]] = []
        self.peak_rss = 0
        self.min_available = 2**63 - 1
        self.min_free_disk = 2**63 - 1
        self._thread: threading.Thread | None = None

    def sample(self) -> dict[str, int]:
        rss = self.proc.memory_info().rss
        for child in self.proc.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        available = int(psutil.virtual_memory().available)
        free = int(shutil.disk_usage(ROOT).free)
        self.peak_rss = max(self.peak_rss, rss)
        self.min_available = min(self.min_available, available)
        self.min_free_disk = min(self.min_free_disk, free)
        sample = {"process_tree_rss_bytes": rss, "available_memory_bytes": available, "free_disk_bytes": free}
        # Keep bounded telemetry; extrema carry the full-run summary.
        if len(self.samples) < 2_000:
            self.samples.append(sample)
        if free < HARD_MIN_DISK:
            self.reason = f"free disk below hard floor: {free} bytes"
        elif available < MIN_AVAILABLE_MEMORY:
            self.reason = f"available system memory below 1 GiB: {available} bytes"
        elif rss > MAX_PROCESS_TREE_RSS:
            self.reason = f"process-tree RSS above 4 GiB: {rss} bytes"
        if self.reason:
            if self.spark is not None:
                try:
                    self.spark.sparkContext.cancelAllJobs()
                except Exception:
                    pass
            raise ResourceLimitExceeded(self.reason)
        return sample

    def _watch(self) -> None:
        while not self.stop_event.wait(2.0):
            try:
                self.sample()
            except ResourceLimitExceeded:
                return

    def start(self) -> None:
        self.sample()
        self._thread = threading.Thread(target=self._watch, name="windowed-resource-guard", daemon=True)
        self._thread.start()

    def check(self) -> None:
        if self.reason:
            raise ResourceLimitExceeded(self.reason)
        self.sample()

    def close(self) -> None:
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)


class TrieNode:
    __slots__ = ("children", "observations", "object_incidence")

    def __init__(self) -> None:
        self.children: dict[int, TrieNode] = {}
        self.observations = 0
        # Sum of per-full-block distinct NORAD counts. This may double-count
        # an object across block leaves, so it is conservative for object pairs.
        self.object_incidence = 0


class SparseBlockTrie:
    def __init__(self) -> None:
        self.root = TrieNode()
        self.leaf_count = 0
        self.depth_counts: Counter[int] = Counter()

    def insert(self, key: tuple[int, ...], observations: int, objects: int) -> None:
        node = self.root
        node.observations += observations
        node.object_incidence += objects
        for depth, value in enumerate(key, start=1):
            child = node.children.get(value)
            if child is None:
                child = node.children[value] = TrieNode()
                self.depth_counts[depth] += 1
            node = child
            node.observations += observations
            node.object_incidence += objects
        self.leaf_count += 1

    @staticmethod
    def neighbor_values(dimension: int, value: int) -> tuple[int, ...]:
        if dimension in (4, 5):
            return tuple(sorted({(value - 1) % 72, value % 72, (value + 1) % 72}))
        if dimension == 6:
            return tuple(sorted({(value - 1) % 36, value % 36, (value + 1) % 36}))
        return (value - 1, value, value + 1)

    def neighbors(self, key: tuple[int, ...], depth: int) -> Iterator[tuple[tuple[int, ...], TrieNode]]:
        """Walk only occupied trie branches; never materialize a neighbor-bin product."""
        prefix: list[int] = []

        def walk(node: TrieNode, level: int) -> Iterator[tuple[tuple[int, ...], TrieNode]]:
            if level == depth:
                yield tuple(prefix), node
                return
            for value in self.neighbor_values(level, key[level]):
                child = node.children.get(value)
                if child is not None:
                    prefix.append(value)
                    yield from walk(child, level + 1)
                    prefix.pop()

        yield from walk(self.root, 0)

    def nodes_at_depth(self, depth: int) -> Iterator[tuple[tuple[int, ...], TrieNode]]:
        prefix: list[int] = []

        def walk(node: TrieNode, level: int) -> Iterator[tuple[tuple[int, ...], TrieNode]]:
            if level == depth:
                yield tuple(prefix), node
                return
            for value, child in node.children.items():
                prefix.append(value)
                yield from walk(child, level + 1)
                prefix.pop()

        yield from walk(self.root, 0)

    def hierarchical_bounds(self, object_cap: int, check: Any = None) -> tuple[dict[int, dict[str, int]], list[dict[str, Any]]]:
        """Visit each compatible occupied prefix-pair once, extending only compatible children."""
        totals: dict[int, dict[str, int]] = {
            depth: {"compatible_block_pair_combinations": 0, "observation_pair_upper_bound": 0, "unique_object_pair_upper_bound": 0}
            for depth, _ in STAGES
        }
        top: list[tuple[int, tuple[int, ...], tuple[int, ...], int, int, int]] = []
        visited = 0

        def descend(node_a: TrieNode, node_b: TrieNode, level: int, same_prefix: bool, key_a: tuple[int, ...], key_b: tuple[int, ...]) -> None:
            nonlocal visited
            dimension = level
            children_a = node_a.children
            children_b = node_b.children
            for value_a, child_a in children_a.items():
                for value_b in self.neighbor_values(dimension, value_a):
                    child_b = children_b.get(value_b)
                    if child_b is None or (same_prefix and value_b < value_a):
                        continue
                    next_same = same_prefix and value_a == value_b
                    next_a = key_a + (value_a,)
                    next_b = key_b + (value_b,)
                    depth = level + 1
                    if depth >= 2:
                        same = next_same
                        obs_pairs = child_a.observations * (child_a.observations - 1) // 2 if same else child_a.observations * child_b.observations
                        obj_pairs = child_a.object_incidence * (child_a.object_incidence - 1) // 2 if same else child_a.object_incidence * child_b.object_incidence
                        stage = totals[depth]
                        stage["compatible_block_pair_combinations"] += 1
                        stage["observation_pair_upper_bound"] += obs_pairs
                        stage["unique_object_pair_upper_bound"] += obj_pairs
                        visited += 1
                        if check is not None and visited % 200_000 == 0:
                            check()
                        if depth == 7:
                            item = (obs_pairs, next_a, next_b, obj_pairs, child_a.observations, child_b.observations)
                            if len(top) < TOP_BLOCK_PAIRS:
                                heapq.heappush(top, item)
                            elif item > top[0]:
                                heapq.heapreplace(top, item)
                    if depth < 7:
                        descend(child_a, child_b, depth, next_same, next_a, next_b)

        descend(self.root, self.root, 0, True, (), ())
        for depth, _stage_name in STAGES:
            totals[depth]["occupied_prefix_groups"] = self.depth_counts[depth]
            totals[depth]["unique_object_pair_upper_bound"] = min(totals[depth]["unique_object_pair_upper_bound"], object_cap)
        ranked = sorted(top, reverse=True)
        top_rows = [
            {
                "rank": rank,
                "left_block_key": list(key_a),
                "right_block_key": list(key_b),
                "observation_pair_contribution_upper_bound": contribution,
                "unique_object_pair_contribution_upper_bound": object_contribution,
                "left_block_observations": left_obs,
                "right_block_observations": right_obs,
            }
            for rank, (contribution, key_a, key_b, object_contribution, left_obs, right_obs) in enumerate(ranked, start=1)
        ]
        return totals, top_rows

    def stage_bound(self, depth: int, object_cap: int, check: Any = None) -> tuple[dict[str, int], list[tuple[int, tuple[int, ...], int, int, int]]]:
        directed_observations = 0
        directed_objects = 0
        directed_groups = 0
        sum_observations = 0
        sum_objects = 0
        node_count = 0
        max_neighbor_rows: list[tuple[int, tuple[int, ...], int, int, int]] = []
        for position, (key, node) in enumerate(self.nodes_at_depth(depth), start=1):
            if check is not None and position % 2000 == 0:
                check()
            neighbor_obs = neighbor_obj = neighbor_groups = max_neighbor_obs = 0
            for _neighbor_key, neighbor in self.neighbors(key, depth):
                neighbor_obs += neighbor.observations
                neighbor_obj += neighbor.object_incidence
                neighbor_groups += 1
                max_neighbor_obs = max(max_neighbor_obs, neighbor.observations)
            directed_observations += node.observations * neighbor_obs
            directed_objects += node.object_incidence * neighbor_obj
            directed_groups += neighbor_groups
            sum_observations += node.observations
            sum_objects += node.object_incidence
            node_count += 1
            if depth == 7:
                max_neighbor_rows.append((
                    node.observations * max_neighbor_obs,
                    key,
                    node.observations,
                    node.object_incidence,
                    max_neighbor_obs,
                ))
        if directed_observations < sum_observations or directed_objects < sum_objects:
            raise ArithmeticError("Directed compatible-bin aggregation underflow")
        compatible_group_pairs = (directed_groups + node_count) // 2
        observation_upper_bound = (directed_observations - sum_observations) // 2
        object_upper_bound = min((directed_objects - sum_objects) // 2, object_cap)
        return ({
            "occupied_prefix_groups": node_count,
            "compatible_block_pair_combinations": compatible_group_pairs,
            "observation_pair_upper_bound": observation_upper_bound,
            "unique_object_pair_upper_bound": object_upper_bound,
        }, max_neighbor_rows)

    def largest_leaf_pairs(self, max_neighbor_rows: list[tuple[int, tuple[int, ...], int, int, int]], check: Any = None) -> list[dict[str, Any]]:
        heap: list[tuple[int, tuple[int, ...], tuple[int, ...], int, int, int]] = []
        # A source's observations × largest compatible neighbor is a valid
        # upper bound on any individual pair contribution involving that leaf.
        max_neighbor_rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
        for source_position, (possible_max, key_a, obs_a, obj_a, _max_neighbor) in enumerate(max_neighbor_rows, start=1):
            if check is not None and source_position % 1000 == 0:
                check()
            if len(heap) == TOP_BLOCK_PAIRS and possible_max < heap[0][0]:
                break
            for key_b, node_b in self.neighbors(key_a, 7):
                if key_b < key_a:
                    continue
                contribution = obs_a * (obs_a - 1) // 2 if key_a == key_b else obs_a * node_b.observations
                object_contribution = obj_a * (obj_a - 1) // 2 if key_a == key_b else obj_a * node_b.object_incidence
                item = (contribution, key_a, key_b, object_contribution, obs_a, node_b.observations)
                if len(heap) < TOP_BLOCK_PAIRS:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        ranked = sorted(heap, reverse=True)
        return [
            {
                "rank": rank,
                "left_block_key": list(key_a),
                "right_block_key": list(key_b),
                "observation_pair_contribution_upper_bound": contribution,
                "unique_object_pair_contribution_upper_bound": object_contribution,
                "left_block_observations": left_obs,
                "right_block_observations": right_obs,
            }
            for rank, (contribution, key_a, key_b, object_contribution, left_obs, right_obs) in enumerate(ranked, start=1)
        ]


def _strict_valid(spark: SparkSession) -> DataFrame:
    """Mirror Phase 5 strict analytical filters; preserve duplicates and quality flags."""
    raw = spark.read.parquet(str(CLEANED_PATH)).select(
        "norad_id", "epoch", *ORBITAL_COLUMNS, *FLAG_COLUMNS
    )
    frame = raw.filter(col("norad_id").isNotNull() & col("epoch").isNotNull())
    for name in ORBITAL_COLUMNS:
        frame = frame.filter(col(name).isNotNull())
        frame = frame.filter(~isnan(col(name)))
    for name in FLAG_COLUMNS:
        if name.startswith("is_invalid_"):
            frame = frame.filter(~col(name))
    return frame.filter(col("mean_motion") > 0)


def _validate_trie_aggregation() -> dict[str, Any]:
    """Compare sparse recursive aggregation with exhaustive small block-key enumeration."""
    records = [
        ((0, 10, 20, 3, 71, 71, 35), 3, 2),
        ((1, 11, 21, 4, 0, 0, 0), 2, 2),
        ((1, 12, 21, 4, 1, 1, 1), 5, 3),
        ((3, 30, 40, 9, 20, 20, 10), 4, 1),
        ((3, 30, 40, 9, 20, 20, 10), 2, 1),
        ((2, 11, 22, 4, 0, 71, 35), 1, 1),
    ]
    tree = SparseBlockTrie()
    for key, observations, objects in records:
        tree.insert(key, observations, objects)
    actual, _ = tree.hierarchical_bounds(10**18)
    expected: dict[int, dict[str, int]] = {}
    for depth, _ in STAGES:
        groups: dict[tuple[int, ...], list[int]] = {}
        for key, observations, objects in records:
            prefix = key[:depth]
            if prefix not in groups:
                groups[prefix] = [0, 0]
            groups[prefix][0] += observations
            groups[prefix][1] += objects
        keys = sorted(groups)
        count_pairs = obs_pairs = obj_pairs = 0
        for i, left in enumerate(keys):
            for right in keys[i:]:
                if not all(right[d] in SparseBlockTrie.neighbor_values(d, left[d]) for d in range(depth)):
                    continue
                same = left == right
                lo, lx = groups[left]
                ro, rx = groups[right]
                count_pairs += 1
                obs_pairs += lo * (lo - 1) // 2 if same else lo * ro
                obj_pairs += lx * (lx - 1) // 2 if same else lx * rx
        expected[depth] = {
            "compatible_block_pair_combinations": count_pairs,
            "observation_pair_upper_bound": obs_pairs,
            "unique_object_pair_upper_bound": obj_pairs,
        }
        for metric, value in expected[depth].items():
            if actual[depth][metric] != value:
                raise RuntimeError(f"Trie aggregation self-test mismatch at depth {depth}: {metric}={actual[depth][metric]} expected {value}")
    return {"status": "PASS", "fixture_group_count": len(records), "depths_checked": len(STAGES), "enumerated_compatible_prefix_pairs": sum(row["compatible_block_pair_combinations"] for row in expected.values())}


def _aggregate_block_partition(rows: Iterator[Any], object_counts: dict[str, int]) -> Iterator[dict[str, Any]]:
    """Build per-window sparse tries in Spark Python workers; return compact summaries only."""
    for window_value, grouped_rows in itertools.groupby(rows, key=lambda row: _as_date(row["window_date"])):
        window_id = _iso(window_value)
        tree = SparseBlockTrie()
        observations_total = 0
        for row in grouped_rows:
            key = tuple(int(row[name]) for name in BLOCK_COLUMNS)
            observations = int(row["observations"])
            objects = int(row["object_incidence"])
            observations_total += observations
            tree.insert(key, observations, objects)
        distinct_objects = int(object_counts.get(window_id, 0))
        bounds, top_pairs = tree.hierarchical_bounds(distinct_objects * (distinct_objects - 1) // 2)
        yield {
            "window_id": window_id,
            "window_observations_from_blocks": observations_total,
            "full_window_distinct_norad_count": distinct_objects,
            "stage_results": bounds,
            "top_block_pairs": top_pairs,
        }


def _iso(value: date) -> str:
    return value.isoformat()


def _as_date(value: Any) -> date:
    return value.date() if hasattr(value, "date") else value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _write_outputs(
    daily_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    workload_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(DAILY_CSV, [
        "window_id", "core_start_inclusive", "core_end_exclusive",
        "read_start_inclusive", "read_end_exclusive",
        "core_observation_count", "full_window_observation_count",
        "core_distinct_norad_count", "full_window_distinct_norad_count",
        "full_feature_occupied_block_groups", "compatible_block_pair_combinations",
        "observation_pair_upper_bound", "unique_object_pair_upper_bound",
        "pair_budget", "budget_status", "core_density_flag",
        "estimated_csv_equivalent_bytes_planning_scenario",
        "largest_block_pair_contributions_json", "window_status",
    ], daily_rows)
    _write_csv(STRATEGY_CSV, [
        "window_id", "stage_order", "blocking_stage", "occupied_prefix_groups",
        "compatible_block_pair_combinations", "observation_pair_upper_bound",
        "unique_object_pair_upper_bound", "estimate_semantics",
    ], stage_rows)
    _write_csv(WORKLOAD_CSV, [
        "summary_type", "window_id", "window_count", "observation_pair_upper_bound",
        "unique_object_pair_upper_bound", "compatible_block_pair_combinations",
        "core_observation_count", "full_window_observation_count",
        "full_window_distinct_norad_count", "budget_exceedance_count",
        "budget_exceedance_percent", "density_flag", "definition",
    ], workload_rows)
    temp = SUMMARY_JSON.with_suffix(SUMMARY_JSON.suffix + ".tmp")
    temp.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(SUMMARY_JSON)
    # Validate artifacts from disk before generating the narrative reports.
    with DAILY_CSV.open(newline="", encoding="utf-8") as stream:
        daily_file = list(csv.DictReader(stream))
    with STRATEGY_CSV.open(newline="", encoding="utf-8") as stream:
        strategy_file = list(csv.DictReader(stream))
    with WORKLOAD_CSV.open(newline="", encoding="utf-8") as stream:
        workload_file = list(csv.DictReader(stream))
    saved_summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    expected_windows = int(summary["validated_coverage"]["core_window_count"])
    if len(daily_file) != expected_windows or len(strategy_file) != expected_windows * len(STAGES):
        raise ValueError("Persisted daily or stage CSV row count validation failed")
    if sum(int(row["core_observation_count"]) for row in daily_file) != int(summary["dataset_reconciliation"]["valid_observation_count"]):
        raise ValueError("Persisted daily core counts do not reconcile to strict observation count")
    if sum(int(row["observation_pair_upper_bound"]) > PAIR_BUDGET for row in daily_file) != int(summary["window_workload"]["windows_exceeding_5m"]):
        raise ValueError("Persisted budget exceedance count does not reconcile")
    if not workload_file or saved_summary["status"] != summary["status"]:
        raise ValueError("Persisted workload CSV or JSON summary validation failed")


def _add_workload_distribution(workload_rows: list[dict[str, Any]], daily_rows: list[dict[str, Any]]) -> None:
    values = sorted(int(row["observation_pair_upper_bound"]) for row in daily_rows)
    if not values:
        return
    def rank_percentile(p: float) -> int:
        return values[max(0, math.ceil(p * len(values)) - 1)]
    common = {
        "window_id": "", "window_count": len(values), "unique_object_pair_upper_bound": "",
        "compatible_block_pair_combinations": "", "core_observation_count": "",
        "full_window_observation_count": "", "full_window_distinct_norad_count": "",
        "budget_exceedance_count": "", "budget_exceedance_percent": "", "density_flag": "",
    }
    for name, value, definition in (
        ("daily_bound_minimum", values[0], "Minimum daily full-feature observation-pair upper bound."),
        ("daily_bound_mean", sum(values) / len(values), "Mean daily full-feature observation-pair upper bound."),
        ("daily_bound_p90", rank_percentile(0.90), "Nearest-rank 90th percentile daily full-feature upper bound."),
        ("daily_bound_p95", rank_percentile(0.95), "Nearest-rank 95th percentile daily full-feature upper bound."),
    ):
        workload_rows.append({"summary_type": name, **common, "observation_pair_upper_bound": value, "definition": definition})


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    phase8 = json.loads(PHASE8_JSON.read_text(encoding="utf-8"))
    pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    if pilot.get("status") != "PASS":
        raise ValueError("Phase 5 pilot summary is not PASS")
    pilot_exact_rows = int(pilot["observation_pairs"]["after_exact_final_predicate"])
    pilot_csv_bytes = PILOT_OBSERVATION_CSV.stat().st_size
    for feature, value in pilot["thresholds_project_defined"].items():
        if THRESHOLDS.get(feature) != value:
            raise ValueError(f"Phase 5 pilot threshold mismatch for {feature}: {value} != {THRESHOLDS.get(feature)}")
    pilot_csv_bytes_per_row = pilot_csv_bytes / pilot_exact_rows
    if not PHASE9_REPORT.exists() or not PHASE9_AUDIT.exists():
        raise FileNotFoundError("Use the actual Phase 9 report and audit filenames before Phase 10")
    coverage = phase8["scope"]["date_coverage"]
    coverage_start = date.fromisoformat(coverage[0])
    coverage_end = date.fromisoformat(coverage[1])
    declared_coverage = (coverage_start, coverage_end)

    disk_start = shutil.disk_usage(ROOT).free
    if disk_start < MIN_START_DISK:
        raise ResourceLimitExceeded(f"preflight start requires >=20 GiB free disk; observed {disk_start} bytes")
    guard = ResourceGuard(None)
    guard.start()
    spark: SparkSession | None = None
    strict: DataFrame | None = None
    windowed_blocks: DataFrame | None = None
    daily_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    status = "PASS"
    stop_reason: str | None = None
    synthetic: dict[str, Any] | None = None
    operation_seconds: dict[str, float] = {}
    dataset_evidence: dict[str, Any] = {}
    start_wall = time.perf_counter()
    try:
        synthetic = run_validation()
        if synthetic["status"] != "PASS" or synthetic["missing_pair_ids"] or synthetic["unexpected_pair_ids"]:
            status = "NO_GO_BLOCKING_RECALL_UNPROVEN"
            raise RuntimeError("Synthetic blocked/reference pair identities did not match")
        synthetic["sparse_trie_aggregation_check"] = _validate_trie_aggregation()

        spark = create_spark_session()
        guard.spark = spark
        spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
        spark.sparkContext.setLogLevel("ERROR")
        strict = _strict_valid(spark).persist(StorageLevel.DISK_ONLY)

        t0 = time.perf_counter()
        quality_aggs = [
            count("*").alias("valid_observation_count"),
            countDistinct("norad_id").alias("distinct_norad_count"),
            spark_min("epoch").alias("minimum_epoch"),
            spark_max("epoch").alias("maximum_epoch"),
        ]
        for flag in ("is_negative_altitude", "is_extreme_altitude", "has_duplicate_norad_epoch"):
            quality_aggs.append(spark_sum(when(col(flag), 1).otherwise(0)).alias(f"{flag}_count"))
        ds = strict.agg(*quality_aggs).first().asDict()
        operation_seconds["strict_validation_and_disk_materialization"] = time.perf_counter() - t0
        valid_count = int(ds["valid_observation_count"])
        distinct_norad = int(ds["distinct_norad_count"])
        actual_min_day = ds["minimum_epoch"].date()
        actual_max_day = ds["maximum_epoch"].date()
        dataset_evidence = {
            "valid_observation_count": valid_count,
            "distinct_norad_count": distinct_norad,
            "minimum_epoch": ds["minimum_epoch"].isoformat(),
            "maximum_epoch": ds["maximum_epoch"].isoformat(),
            "minimum_observation_date": _iso(actual_min_day),
            "maximum_observation_date": _iso(actual_max_day),
            "negative_altitude_flagged_observation_count": int(ds["is_negative_altitude_count"] or 0),
            "extreme_altitude_flagged_observation_count": int(ds["is_extreme_altitude_count"] or 0),
            "duplicate_norad_epoch_flagged_observation_count": int(ds["has_duplicate_norad_epoch_count"] or 0),
        }
        if valid_count != int(phase8["scope"]["valid_observations"]):
            raise ValueError(f"Strict observation count does not reconcile to Phase 8: {valid_count}")
        if distinct_norad != int(phase8["scope"]["distinct_norad_ids"]):
            raise ValueError(f"NORAD count does not reconcile to Phase 8: {distinct_norad}")
        # Phase 8 labeled the upper date as exclusive, but its own report says
        # observations extend through 2026-01-01. Derive effective daily cores
        # from observed dates so that no valid date is silently dropped.
        coverage_start = min(coverage_start, actual_min_day)
        coverage_end = max(coverage_end, actual_max_day + timedelta(days=1))
        core_dates = []
        d = coverage_start
        while d < coverage_end:
            core_dates.append(d)
            d += timedelta(days=1)

        guard.check()
        t0 = time.perf_counter()
        daily_counts_rows = (
            strict.withColumn("observation_date", to_date("epoch"))
            .groupBy("observation_date")
            .agg(count("*").alias("observations"))
            .collect()
        )
        daily_counts = {_as_date(r["observation_date"]): int(r["observations"]) for r in daily_counts_rows}
        daily_objects = (
            strict.select(to_date("epoch").alias("observation_date"), "norad_id")
            .dropDuplicates(["observation_date", "norad_id"])
            .persist(StorageLevel.DISK_ONLY)
        )
        daily_core_object_rows = daily_objects.groupBy("observation_date").agg(count("*").alias("objects")).collect()
        daily_object_counts = {_as_date(r["observation_date"]): int(r["objects"]) for r in daily_core_object_rows}
        window_object_rows = (
            daily_objects
            .withColumn("window_date", explode(array(
                date_sub(col("observation_date"), 1),
                col("observation_date"),
                date_add(col("observation_date"), 1),
            )))
            .filter((col("window_date") >= lit(coverage_start.isoformat()).cast("date")) & (col("window_date") < lit(coverage_end.isoformat()).cast("date")))
            .groupBy("window_date")
            .agg(countDistinct("norad_id").alias("distinct_norad_ids"))
            .collect()
        )
        window_object_counts = {_as_date(r["window_date"]): int(r["distinct_norad_ids"]) for r in window_object_rows}
        daily_objects.unpersist(blocking=False)
        operation_seconds["daily_core_and_window_object_counts"] = time.perf_counter() - t0

        guard.check()
        t0 = time.perf_counter()
        blocked = add_block_columns(strict).withColumn("observation_date", to_date("epoch"))
        daily_block_groups = blocked.groupBy("observation_date", *BLOCK_COLUMNS).agg(
            count("*").alias("observations"),
            countDistinct("norad_id").alias("distinct_norad_in_block"),
        )
        windowed_blocks = (
            daily_block_groups
            .withColumn("window_date", explode(array(
                date_sub(col("observation_date"), 1),
                col("observation_date"),
                date_add(col("observation_date"), 1),
            )))
            .filter((col("window_date") >= lit(coverage_start.isoformat()).cast("date")) & (col("window_date") < lit(coverage_end.isoformat()).cast("date")))
            .groupBy("window_date", *BLOCK_COLUMNS)
            .agg(
                spark_sum("observations").alias("observations"),
                # Summing block-local distinct counts is exact for a full key;
                # at coarser trie prefixes it can overcount, which is safe.
                spark_sum("distinct_norad_in_block").alias("object_incidence"),
            )
            .repartition(WINDOWS_PER_PARTITION, col("window_date"))
            .sortWithinPartitions("window_date", *BLOCK_COLUMNS)
            .persist(StorageLevel.DISK_ONLY)
        )
        aggregated_block_rows = windowed_blocks.count()
        operation_seconds["windowed_all_feature_block_aggregation"] = time.perf_counter() - t0
        strict.unpersist(blocking=False)
        strict = None

        guard.check()
        t0 = time.perf_counter()
        object_counts_broadcast = spark.sparkContext.broadcast({_iso(d): n for d, n in window_object_counts.items()})
        selection = windowed_blocks.select("window_date", *BLOCK_COLUMNS, "observations", "object_incidence").sortWithinPartitions("window_date", *BLOCK_COLUMNS)
        partition_results = selection.rdd.mapPartitions(
            lambda rows: _aggregate_block_partition(rows, object_counts_broadcast.value)
        ).collect()
        object_counts_broadcast.destroy()
        processed: set[date] = set()
        for result in partition_results:
            window_date = date.fromisoformat(result["window_id"])
            guard.check()
            window_obs = sum(daily_counts.get(window_date + timedelta(days=offset), 0) for offset in (-1, 0, 1))
            window_obs_by_block = int(result["window_observations_from_blocks"])
            if window_obs_by_block != window_obs:
                raise ValueError(f"Window observation aggregation mismatch on {window_date}: {window_obs_by_block} != {window_obs}")
            window_distinct = int(result["full_window_distinct_norad_count"])
            stage_results = {int(depth): values for depth, values in result["stage_results"].items()}
            top_pairs = result["top_block_pairs"]
            for depth, stage_name in STAGES:
                stage_rows.append({
                    "window_id": _iso(window_date),
                    "stage_order": depth,
                    "blocking_stage": stage_name,
                    **stage_results[depth],
                    "estimate_semantics": "Exact aggregation of occupied prefix-bin neighborhoods; conservative observation/object-pair upper bound; no final predicate or same-NORAD exclusion.",
                })
            full = stage_results[7]
            if full["observation_pair_upper_bound"] > window_obs * (window_obs - 1) // 2:
                raise ArithmeticError("Pair upper bound exceeds all unordered observation pairs in the window")
            core_obs = daily_counts.get(window_date, 0)
            core_objects = daily_object_counts.get(window_date, 0)
            budget_status = "WITHIN_BUDGET" if full["observation_pair_upper_bound"] <= PAIR_BUDGET else "NO_GO"
            daily_rows.append({
                "window_id": _iso(window_date),
                "core_start_inclusive": _iso(window_date),
                "core_end_exclusive": _iso(window_date + timedelta(days=1)),
                "read_start_inclusive": _iso(window_date - timedelta(days=1)),
                "read_end_exclusive": _iso(window_date + timedelta(days=2)),
                "core_observation_count": core_obs,
                "full_window_observation_count": window_obs,
                "core_distinct_norad_count": core_objects,
                "full_window_distinct_norad_count": window_distinct,
                "full_feature_occupied_block_groups": full["occupied_prefix_groups"],
                "compatible_block_pair_combinations": full["compatible_block_pair_combinations"],
                "observation_pair_upper_bound": full["observation_pair_upper_bound"],
                "unique_object_pair_upper_bound": full["unique_object_pair_upper_bound"],
                "pair_budget": PAIR_BUDGET,
                "budget_status": budget_status,
                "core_density_flag": "PENDING_P95",
                "estimated_csv_equivalent_bytes_planning_scenario": round(full["observation_pair_upper_bound"] * pilot_csv_bytes_per_row),
                "largest_block_pair_contributions_json": json.dumps(top_pairs, separators=(",", ":")),
                "window_status": "COMPLETE",
            })
            processed.add(window_date)
        operation_seconds["sparse_trie_window_intersection"] = time.perf_counter() - t0
        windowed_blocks.unpersist(blocking=False)
        windowed_blocks = None

        # A missing date is explicitly represented as an empty fully bounded window.
        for window_date in core_dates:
            if window_date in processed:
                continue
            window_obs = sum(daily_counts.get(window_date + timedelta(days=o), 0) for o in (-1, 0, 1))
            daily_rows.append({
                "window_id": _iso(window_date), "core_start_inclusive": _iso(window_date),
                "core_end_exclusive": _iso(window_date + timedelta(days=1)),
                "read_start_inclusive": _iso(window_date - timedelta(days=1)),
                "read_end_exclusive": _iso(window_date + timedelta(days=2)),
                "core_observation_count": daily_counts.get(window_date, 0),
                "full_window_observation_count": window_obs,
                "core_distinct_norad_count": daily_object_counts.get(window_date, 0),
                "full_window_distinct_norad_count": window_object_counts.get(window_date, 0),
                "full_feature_occupied_block_groups": 0,
                "compatible_block_pair_combinations": 0,
                "observation_pair_upper_bound": 0,
                "unique_object_pair_upper_bound": 0,
                "pair_budget": PAIR_BUDGET, "budget_status": "WITHIN_BUDGET",
                "core_density_flag": "PENDING_P95",
                "estimated_csv_equivalent_bytes_planning_scenario": 0,
                "largest_block_pair_contributions_json": "[]", "window_status": "COMPLETE_EMPTY_BLOCK_SET",
            })
        daily_rows.sort(key=lambda r: r["window_id"])
        stage_rows.sort(key=lambda r: (r["window_id"], int(r["stage_order"])))

        core_counts = [int(r["core_observation_count"]) for r in daily_rows]
        p95_index = max(0, math.ceil(0.95 * len(core_counts)) - 1)
        density_cutoff = sorted(core_counts)[p95_index]
        for row in daily_rows:
            row["core_density_flag"] = "HIGH_DENSITY_P95" if int(row["core_observation_count"]) >= density_cutoff and density_cutoff > 0 else "NORMAL"

        upper_bounds = [int(r["observation_pair_upper_bound"]) for r in daily_rows]
        object_bounds = [int(r["unique_object_pair_upper_bound"]) for r in daily_rows]
        exceeded = [r for r in daily_rows if int(r["observation_pair_upper_bound"]) > PAIR_BUDGET]
        busiest = sorted(daily_rows, key=lambda r: (-int(r["observation_pair_upper_bound"]), r["window_id"]))[:10]
        median_bound = float(sorted(upper_bounds)[len(upper_bounds) // 2]) if len(upper_bounds) % 2 else (sorted(upper_bounds)[len(upper_bounds)//2-1] + sorted(upper_bounds)[len(upper_bounds)//2]) / 2
        median_object = float(sorted(object_bounds)[len(object_bounds) // 2]) if len(object_bounds) % 2 else (sorted(object_bounds)[len(object_bounds)//2-1] + sorted(object_bounds)[len(object_bounds)//2]) / 2
        overall_stage = []
        for depth, stage_name in STAGES:
            rows = [r for r in stage_rows if int(r["stage_order"]) == depth]
            values = [int(r["observation_pair_upper_bound"]) for r in rows]
            overall_stage.append({
                "stage_order": depth,
                "blocking_stage": stage_name,
                "median_observation_pair_upper_bound": float(sorted(values)[len(values)//2]) if len(values)%2 else (sorted(values)[len(values)//2-1]+sorted(values)[len(values)//2])/2,
                "maximum_observation_pair_upper_bound": max(values, default=0),
                "windows_over_5m": sum(v > PAIR_BUDGET for v in values),
                "semantics": "Per-window nested compatible-bin intersection; stage values are direct aggregates, never multiplied selectivities.",
            })
        exceed_pct = (len(exceeded) / len(core_dates) * 100) if core_dates else 0.0
        if len(daily_rows) != len(core_dates) or [r["window_id"] for r in daily_rows] != [_iso(x) for x in core_dates]:
            status = "NO_GO_IMPLEMENTATION_VALIDATION_FAILED"
            raise ValueError("Daily coverage validation failed")
        if any(int(r["full_window_observation_count"]) != sum(daily_counts.get(w + timedelta(days=o), 0) for o in (-1, 0, 1)) for w, r in zip(core_dates, daily_rows)):
            status = "NO_GO_IMPLEMENTATION_VALIDATION_FAILED"
            raise ValueError("Window observation totals do not reconcile")
        if exceeded:
            status = "NO_GO_WINDOW_BUDGET_EXCEEDED"
        else:
            status = "GO_FOR_SEPARATELY_APPROVED_BOUNDED_PILOT"

        guard.check()
        workload_rows: list[dict[str, Any]] = []
        for row in sorted(daily_rows, key=lambda r: (-int(r["observation_pair_upper_bound"]), r["window_id"]))[:20]:
            workload_rows.append({
                "summary_type": "highest_observation_pair_upper_bound_window",
                "window_id": row["window_id"], "window_count": 1,
                "observation_pair_upper_bound": row["observation_pair_upper_bound"],
                "unique_object_pair_upper_bound": row["unique_object_pair_upper_bound"],
                "compatible_block_pair_combinations": row["compatible_block_pair_combinations"],
                "core_observation_count": row["core_observation_count"],
                "full_window_observation_count": row["full_window_observation_count"],
                "full_window_distinct_norad_count": row["full_window_distinct_norad_count"],
                "budget_exceedance_count": int(int(row["observation_pair_upper_bound"]) > PAIR_BUDGET),
                "budget_exceedance_percent": "",
                "density_flag": row["core_density_flag"],
                "definition": "Top 20 daily full-feature block-intersection upper bounds; not candidate counts.",
            })
        workload_rows.extend([
            {"summary_type":"overall","window_id":"","window_count":len(daily_rows),"observation_pair_upper_bound":max(upper_bounds,default=0),"unique_object_pair_upper_bound":max(object_bounds,default=0),"compatible_block_pair_combinations":"","core_observation_count":valid_count,"full_window_observation_count":"","full_window_distinct_norad_count":"","budget_exceedance_count":len(exceeded),"budget_exceedance_percent":round(exceed_pct,4),"density_flag":"","definition":"Year-wide summary across all daily core windows; upper bounds are not actual candidate counts."},
            {"summary_type":"median_daily_window","window_id":"","window_count":len(daily_rows),"observation_pair_upper_bound":median_bound,"unique_object_pair_upper_bound":median_object,"compatible_block_pair_combinations":"","core_observation_count":"","full_window_observation_count":"","full_window_distinct_norad_count":"","budget_exceedance_count":"","budget_exceedance_percent":"","density_flag":"","definition":"Median daily full-feature upper bound."},
            {"summary_type":"p95_core_density_cutoff","window_id":"","window_count":len(daily_rows),"observation_pair_upper_bound":"","unique_object_pair_upper_bound":"","compatible_block_pair_combinations":"","core_observation_count":density_cutoff,"full_window_observation_count":"","full_window_distinct_norad_count":"","budget_exceedance_count":"","budget_exceedance_percent":"","density_flag":"HIGH_DENSITY_P95","definition":"Core dates at or above empirical 95th percentile of daily valid observation count are flagged high-density."},
        ])
        _add_workload_distribution(workload_rows, daily_rows)
        peak = max(upper_bounds, default=0)
        phase10 = {
            "phase": 10, "status": status, "preflight_only": True,
            "candidate_generation_executed": False, "observation_pairs_generated": False,
            "object_pairs_generated": False, "self_join_executed": False,
            "cross_join_executed": False, "cleaned_parquet_modified": False,
            "prior_outputs_modified": False, "cloud_resources_created": False,
            "dataset_path_read": str(CLEANED_PATH),
            "validated_coverage": {"start_inclusive": _iso(coverage_start), "end_exclusive": _iso(coverage_end), "core_window_count": len(core_dates), "declared_start_inclusive": _iso(declared_coverage[0]), "declared_end_exclusive": _iso(declared_coverage[1]), "phase8_upper_boundary_mismatch": actual_max_day >= declared_coverage[1]},
            "dataset_reconciliation": dataset_evidence,
            "thresholds_project_defined": THRESHOLDS,
            "window_design": {"core_days":1,"pre_halo_days":1,"post_halo_days":1,"read_interval":"[d−1 day, d+2 days)","date_owner":"earlier (epoch, occurrence_id) endpoint date"},
            "synthetic_validation": synthetic,
            "window_workload": {
                "window_count":len(daily_rows),"max_observation_pair_upper_bound":peak,
                "median_observation_pair_upper_bound":median_bound,
                "max_unique_object_pair_upper_bound":max(object_bounds,default=0),
                "median_unique_object_pair_upper_bound":median_object,
                "windows_exceeding_5m":len(exceeded),"percent_windows_exceeding_5m":round(exceed_pct,4),
                "top_workload_dates":[{"date":r["window_id"],"observation_pair_upper_bound":int(r["observation_pair_upper_bound"]),"unique_object_pair_upper_bound":int(r["unique_object_pair_upper_bound"]),"compatible_block_pair_combinations":int(r["compatible_block_pair_combinations"])} for r in busiest],
                "stage_comparison":overall_stage,
                "independent_feature_selectivities_multiplied":False,
            },
            "planning_storage_scenario": {
                "pilot_csv_path": str(PILOT_OBSERVATION_CSV.relative_to(ROOT)),
                "pilot_csv_bytes": pilot_csv_bytes,
                "pilot_exact_rows": pilot_exact_rows,
                "pilot_csv_bytes_per_exact_row":pilot_csv_bytes_per_row,
                "largest_window_upper_bound_times_pilot_csv_bytes_per_row":round(peak*pilot_csv_bytes_per_row),
                "interpretation":"Illustrative CSV-equivalent stress sizing only; upper bound is not a candidate count and actual filtering/output format is unknown.",
            },
            "resource_observations": {
                "runtime_seconds":round(time.perf_counter()-start_wall,3),
                "operation_seconds":operation_seconds,
                "starting_free_disk_bytes":disk_start,
                "minimum_observed_free_disk_bytes":guard.min_free_disk,
                "ending_free_disk_bytes":shutil.disk_usage(ROOT).free,
                "peak_process_tree_rss_bytes":guard.peak_rss,
                "minimum_available_system_memory_bytes":guard.min_available,
                "spill_metrics":"Not exposed by the existing local PySpark metrics path; free disk monitored as an indirect safety signal, not a spill-byte measurement.",
                "spark":{"master":spark.sparkContext.master,"driver_memory":spark.conf.get("spark.driver.memory","Spark default"),"shuffle_partitions":spark.conf.get("spark.sql.shuffle.partitions"),"adaptive_execution":spark.conf.get("spark.sql.adaptive.enabled"),"timezone":spark.conf.get("spark.sql.session.timeZone")},
            },
            "cloud_resource_planning_estimates": {
                "small_cloud":"Managed Spark 36 vCPU/144 GiB planning shape; no cluster provisioned; Phase 9 compute/service-only envelope about $105–$633 for assumed 50–300 active hours, excludes storage/network and is not a runtime prediction.",
                "larger_cloud":"Managed Spark 264 vCPU/1,056 GiB planning shape; no cluster provisioned; Phase 9 compute/service-only envelope about $309–$3,092 for assumed 20–200 active hours, excludes storage/network and is not a runtime prediction.",
                "hpc":"32–64 cores, 128–256 GiB RAM, 1–2 TiB scratch per node; 768–7,680 core-hour planning envelope; institutional cash rate unavailable.",
            },
            "decision_reason":status,
        }
        _write_outputs(daily_rows, stage_rows, workload_rows, phase10)
        _write_report_and_audit(phase10, daily_rows, stage_rows, workload_rows)
    except ResourceLimitExceeded as exc:
        status = "NO_GO_RESOURCE_LIMITS"
        stop_reason = str(exc)
    except Exception as exc:
        if status not in ("NO_GO_BLOCKING_RECALL_UNPROVEN", "NO_GO_RESOURCE_LIMITS"):
            status = "NO_GO_IMPLEMENTATION_VALIDATION_FAILED"
        stop_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if windowed_blocks is not None:
                windowed_blocks.unpersist(blocking=False)
            if strict is not None:
                strict.unpersist(blocking=False)
            if spark is not None:
                spark.stop()
        finally:
            guard.close()
    if stop_reason:
        print(json.dumps({"status":status,"stop_reason":stop_reason,"completed_windows":len(daily_rows),"runtime_seconds":round(time.perf_counter()-started,3)},indent=2))
        return


def _write_report_and_audit(summary: dict[str, Any], daily: list[dict[str, Any]], stages: list[dict[str, Any]], workload: list[dict[str, Any]]) -> None:
    from statistics import median

    resource = summary["resource_observations"]
    data = summary["dataset_reconciliation"]
    bounds = [int(row["observation_pair_upper_bound"]) for row in daily]
    exceeded = sum(value > PAIR_BUDGET for value in bounds)
    busiest = sorted(daily, key=lambda row: (-int(row["observation_pair_upper_bound"]), row["window_id"]))[:10]
    stage_table = ["| Blocking stage | Median upper bound | Maximum upper bound | Windows over 5m |", "|---|---:|---:|---:|"]
    for row in summary["window_workload"]["stage_comparison"]:
        stage_table.append(f"| {row['blocking_stage']} | {float(row['median_observation_pair_upper_bound']):,.1f} | {int(row['maximum_observation_pair_upper_bound']):,} | {row['windows_over_5m']:,} |")
    top_table = ["| Date | Core observations | 3-day observations | Compatible block pairs | Observation-pair upper bound | Unique object-pair upper bound |", "|---|---:|---:|---:|---:|---:|"]
    for row in busiest:
        top_table.append(f"| {row['window_id']} | {int(row['core_observation_count']):,} | {int(row['full_window_observation_count']):,} | {int(row['compatible_block_pair_combinations']):,} | {int(row['observation_pair_upper_bound']):,} | {int(row['unique_object_pair_upper_bound']):,} |")
    decision = summary["status"]
    density_cutoff = next((int(row["core_observation_count"]) for row in workload if row["summary_type"] == "p95_core_density_cutoff"), 0)
    high_density = [row for row in daily if row["core_density_flag"] == "HIGH_DENSITY_P95"]
    density_table = ["| Date | Core observations | 3-day observations | Pair upper bound |", "|---|---:|---:|---:|"]
    for row in sorted(daily, key=lambda item: (-int(item["core_observation_count"]), item["window_id"]))[:5]:
        density_table.append(f"| {row['window_id']} | {int(row['core_observation_count']):,} | {int(row['full_window_observation_count']):,} | {int(row['observation_pair_upper_bound']):,} |")
    report = f"""# Phase 10 Windowed Preflight Report

## Decision

**{decision}**

This read-only workload preflight does not generate candidates, evaluate physical proximity, or estimate collision probability. A GO decision permits only consideration of a separately approved bounded pilot.

## Scope and reconciliation

- Validated interval: `[{summary['validated_coverage']['start_inclusive']}, {summary['validated_coverage']['end_exclusive']})`, {len(daily)} daily core windows.
- Strict valid observations: {data['valid_observation_count']:,}; distinct NORAD IDs: {data['distinct_norad_count']:,}.
- Epoch range: {data['minimum_epoch']} through {data['maximum_epoch']}.
- Phase 8 declared `{summary['validated_coverage']['declared_start_inclusive']}` to `{summary['validated_coverage']['declared_end_exclusive']}` (exclusive), while the observed maximum is on {data['maximum_observation_date']}. To avoid omitting valid rows, effective coverage extends through that observed date, producing {len(daily)} core dates.
- Flagged observations were retained: negative altitude {data['negative_altitude_flagged_observation_count']:,}; extreme altitude {data['extreme_altitude_flagged_observation_count']:,}; duplicate NORAD/epoch {data['duplicate_norad_epoch_flagged_observation_count']:,}.
- Each daily core date `d` reads `[d−1 day, d+2 days)`, with the full halo. Window ownership follows the earlier endpoint date.

## Nested blocking bounds

Spark aggregated rows into occupied seven-dimensional blocks. A sparse trie visits only occupied neighboring prefixes for each nested blocking stage. These are direct compatible-bin workload upper bounds: no independent selectivities are multiplied, and no pair rows are materialized. Bounds do not apply all final pair predicates or exclude same-NORAD observations; they are not candidate counts.

{chr(10).join(stage_table)}

Full-feature observation-pair upper bounds have minimum **{min(bounds, default=0):,}**, mean **{sum(bounds) / max(len(bounds), 1):,.1f}**, median **{median(bounds):,.1f}**, nearest-rank p90 **{sorted(bounds)[max(0, math.ceil(0.90 * len(bounds)) - 1)]:,}**, nearest-rank p95 **{sorted(bounds)[max(0, math.ceil(0.95 * len(bounds)) - 1)]:,}**, and maximum **{max(bounds, default=0):,}**. **{exceeded:,} of {len(bounds)} ({exceeded / max(1, len(bounds)) * 100:.2f}%)** daily windows exceed the {PAIR_BUDGET:,} budget.

### Highest workload dates

{chr(10).join(top_table)}

Unique-object-pair values are separate conservative upper bounds capped by the possible distinct NORAD pairs in the 3-day window. Object incidence may overcount when an object appears in multiple blocks.

### Input density

The empirical nearest-rank p95 cutoff is **{density_cutoff:,} core observations/day**. {len(high_density)} dates are flagged at or above this cutoff (ties included). These flags describe input volume, not orbital hazard.

{chr(10).join(density_table)}

## Resources and sizing

- Runtime: {resource['runtime_seconds']:.3f} seconds; peak process-tree RSS: {resource['peak_process_tree_rss_bytes'] / 1024**3:.2f} GiB; minimum available memory: {resource['minimum_available_system_memory_bytes'] / 1024**3:.2f} GiB.
- Free disk: start {resource['starting_free_disk_bytes'] / 1024**3:.2f} GiB, minimum {resource['minimum_observed_free_disk_bytes'] / 1024**3:.2f} GiB, end {resource['ending_free_disk_bytes'] / 1024**3:.2f} GiB.
- Spark master `{resource['spark']['master']}`, driver memory `{resource['spark']['driver_memory']}`, shuffle partitions `{resource['spark']['shuffle_partitions']}`, adaptive execution `{resource['spark']['adaptive_execution']}`.
- Existing pilot CSV `{summary['planning_storage_scenario']['pilot_csv_path']}` is {summary['planning_storage_scenario']['pilot_csv_bytes']:,} bytes for {summary['planning_storage_scenario']['pilot_exact_rows']:,} exact-predicate rows ({summary['planning_storage_scenario']['pilot_csv_bytes_per_exact_row']:.2f} bytes/row). Maximum-bound CSV-equivalent stress scenario: {summary['planning_storage_scenario']['largest_window_upper_bound_times_pilot_csv_bytes_per_row']:,} bytes. This is not predicted output size.
- Spark spill byte metrics were unavailable; free disk monitoring is not measured spill.

Phase 9 infrastructure/costs remain planning-only: {summary['cloud_resource_planning_estimates']['small_cloud']} {summary['cloud_resource_planning_estimates']['larger_cloud']} No resources were provisioned.

## Synthetic blocking validation

Status **{summary['synthetic_validation']['status']}**: {summary['synthetic_validation'].get('unblocked_exact_pair_count', 'n/a')} reference pairs, {summary['synthetic_validation'].get('blocked_exact_pair_count', 'n/a')} blocked pairs, {summary['synthetic_validation'].get('missing_pair_ids', 'n/a')} missing, {summary['synthetic_validation'].get('unexpected_pair_ids', 'n/a')} unexpected. The sparse-trie vs exhaustive prefix aggregation check is {summary['synthetic_validation']['sparse_trie_aggregation_check']['status']} over {summary['synthetic_validation']['sparse_trie_aggregation_check']['depths_checked']} depths. Both checks apply only to bounded synthetic fixtures.

## Scientific limits

Orbital fields and block matches are workload-analysis inputs only. No physical proximity, conjunction, collision threat, or collision probability is inferred. A GO result does not authorize full-scale processing or a subsequent phase.

## Recommendation

{decision}: {exceeded} windows exceed the per-window 5,000,000 observation-pair upper-bound budget. Do not proceed to candidate generation under this budget.

{decision}
"""
    audit = f"""# Phase 10 Verification Audit

## Outcome

**PASS — full-year aggregation-only preflight completed; decision: `{decision}`.**

## Read-only controls

- Read the cleaned Parquet with Spark for strict filtering and aggregations only; did not modify it.
- No candidate generation, observation-pair materialization, self-join, cross-join, or Cartesian operation.
- No Phase 1–9 output modification, cloud/HPC provisioning, sampling, or Pandas conversion.
- Sparse trie processed aggregated occupied block prefixes, avoiding multidimensional neighbor-bin Cartesian expansion. Synthetic exhaustive enumeration was confined to its bounded fixture.
- Blocking widths are sourced from `similarity_preflight.THRESHOLDS` and `similarity_pilot.add_block_columns`: epoch 1 day; mean motion 0.05 rev/day; inclination 2°; eccentricity 0.02; circular RAAN 5° (72 bins); argument of perigee 5° (72 bins); mean anomaly 10° (36 bins). These match approved Phase 5 thresholds. Circular neighbor lookup is modulo bin count; wrap cases are included in the synthetic fixtures.
- Resource safeguards: start disk floor 20 GiB; hard stop below 10 GiB free, 1 GiB available memory, or above 4 GiB process-tree RSS.

## Reconciliation

Phase 8's declared exclusive end is `{summary['validated_coverage']['declared_end_exclusive']}`, but the validated strict rows include observations on {data['maximum_observation_date']}. Effective coverage therefore extends to `{summary['validated_coverage']['end_exclusive']}` exclusive; the mismatch is preserved as an explicit metadata discrepancy in the JSON summary.

| Check | Result |
|---|---:|
| Valid observations vs Phase 8 | {data['valid_observation_count']:,} |
| Distinct NORAD IDs vs Phase 8 | {data['distinct_norad_count']:,} |
| Daily core windows | {len(daily)} |
| Sum of core observations | {sum(int(r['core_observation_count']) for r in daily):,} |
| 3-day window observations | Recomputed from adjacent daily aggregates for every date |
| Daily bound rows | {len(daily)} |
| Nested stage rows | {len(stages)} (six per date expected) |
| Windows over 5m | {exceeded} |
| Synthetic blocking validation | {summary['synthetic_validation']['status']} |
| Sparse-trie prefix aggregation self-test | {summary['synthetic_validation']['sparse_trie_aggregation_check']['status']} across {summary['synthetic_validation']['sparse_trie_aggregation_check']['depths_checked']} depths |
| Final decision | `{decision}` |

Every strict-valid row is represented in exactly one core-day count; the sum matches the validated source count, and the full-window totals reconcile to the three adjacent core-day counts. The extra 2026-01-01 core date resolves the Phase 8 exclusive-end metadata discrepancy rather than dropping valid observations.

The bound is checked against `n(n−1)/2` for its full read window. The object bound is capped by `N(N−1)/2`; block-local object incidence can overcount across cells and remains an upper bound.

## Runtime and memory

- Runtime: {resource['runtime_seconds']:.3f} seconds.
- Peak process-tree RSS: {resource['peak_process_tree_rss_bytes']:,} bytes.
- Minimum available memory: {resource['minimum_available_system_memory_bytes']:,} bytes.
- Minimum free disk: {resource['minimum_observed_free_disk_bytes']:,} bytes.
- Spill bytes: not independently measured.
- One earlier driver-side partition iteration exceeded the existing Spark Java heap. That attempt wrote no Phase 10 artifacts; the final implementation processes aggregated trie summaries in Spark Python workers and completed within the unchanged memory and disk guard limits.

## Deliverable validation

The implementation validates daily coverage and summary counts before writing reports. CSV/JSON artifacts use temporary files followed by atomic replacement. No previous phase output is targeted by a write.

## Limitations

This measures workload bounds, not exact candidate counts, physical proximity, conjunctions, collision threat, or collision probability. The decision does not authorize Phase 11 or full-scale pair processing.
"""
    REPORT.write_text(report, encoding="utf-8")
    AUDIT.write_text(audit, encoding="utf-8")


if __name__ == "__main__":
    main()
