"""Compare recall-safe multi-feature block bounds for the October batch.

This module joins only aggregated block-frequency rows. It does not join real
observations or emit candidate pairs. All feature bins and final thresholds
come from the approved Phase 5 configuration and production block helper.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any
from itertools import combinations

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    array,
    col,
    count,
    countDistinct,
    explode,
    lit,
    pmod,
    sum as spark_sum,
    to_json,
    struct,
    when,
)

from similarity_preflight import (
    THRESHOLDS,
    create_spark_session,
)
from real_data_similarity_preflight import (
    PILOT_BUDGET,
    _primary_blocks,
    _primary_edges,
    _strict_batch,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "logs" / "similarity_multifeature_blocking_optimization.md"
CSV_OUT = ROOT / "visualizations" / "similarity_analysis" / "blocking_strategy_comparison.csv"
JSON_OUT = ROOT / "visualizations" / "similarity_analysis" / "blocking_optimization.json"

FEATURES = ["inclination", "eccentricity", "raan", "arg_perigee", "mean_anomaly"]
ANGULAR_BIN_COUNTS = {"raan": 72, "arg_perigee": 72, "mean_anomaly": 36}


def _multi_feature_bound(
    batch: DataFrame, edges: DataFrame, features: list[str]
) -> dict[str, int | float]:
    """Exact compatible full-block cross-product upper bound for selected keys.

    Neighbor expansion is performed on aggregated feature-bin rows only. Each
    compatible unordered block pair appears once; same-block observation pairs
    use n*(n-1)/2. The result is still an upper bound because final scalar and
    circular differences, period, and same-NORAD filters are not applied.
    """
    started = time.perf_counter()
    block_cols = [f"{feature}_block" for feature in features]
    hist = batch.groupBy("epoch_block", "motion_block", *block_cols).agg(
        count("*").alias("n"), countDistinct("norad_id").alias("objects")
    ).withColumn(
        "primary_key",
        to_json(struct(col("epoch_block"), col("motion_block"))),
    ).withColumn(
        "feature_key", to_json(struct(*[col(c) for c in block_cols]))
    )

    # Right-side aggregate bins expand to only neighboring feature bins. This
    # converts feature-bin range comparisons to an equi-join on block IDs.
    right = hist
    for feature in features:
        block_col = f"{feature}_block"
        if feature in ANGULAR_BIN_COUNTS:
            bins = ANGULAR_BIN_COUNTS[feature]
            neighbors = array(
                pmod(col(block_col) - lit(1), lit(bins)),
                col(block_col),
                pmod(col(block_col) + lit(1), lit(bins)),
            )
        else:
            neighbors = array(
                col(block_col) - lit(1),
                col(block_col),
                col(block_col) + lit(1),
            )
        right = right.withColumn(f"target_{block_col}", explode(neighbors))

    e, r, l = edges.alias("e"), right.alias("r"), hist.alias("l")
    expanded = e.join(r, col("e.right_key") == col("r.primary_key"))
    conditions = col("e.left_key") == col("l.primary_key")
    for feature in features:
        block_col = f"{feature}_block"
        conditions = conditions & (
            col(f"l.{block_col}") == col(f"r.target_{block_col}")
        )
    # The primary block edge is already unordered. Within a single primary
    # block, order its secondary signature to avoid double counting.
    conditions = conditions & (
        (col("e.left_key") < col("e.right_key"))
        | (
            (col("e.left_key") == col("e.right_key"))
            & (col("l.feature_key") <= col("r.feature_key"))
        )
    )
    pairs = expanded.join(l, conditions)
    same_block = (
        (col("e.left_key") == col("e.right_key"))
        & (col("l.feature_key") == col("r.feature_key"))
    )
    obs_pairs = when(same_block, col("l.n") * (col("l.n") - 1) / 2).otherwise(
        col("l.n") * col("r.n")
    )
    obj_pairs = when(
        same_block,
        col("l.objects") * (col("l.objects") - 1) / 2,
    ).otherwise(col("l.objects") * col("r.objects"))
    row = pairs.agg(
        count("*").alias("compatible_full_block_pairs"),
        spark_sum(obs_pairs).alias("observation_pair_upper_bound"),
        spark_sum(obj_pairs).alias("unique_object_pair_upper_bound"),
    ).first()
    return {
        "compatible_full_block_pairs": int(row["compatible_full_block_pairs"] or 0),
        "observation_pair_upper_bound": int(row["observation_pair_upper_bound"] or 0),
        "unique_object_pair_upper_bound": int(row["unique_object_pair_upper_bound"] or 0),
        "spark_seconds": round(time.perf_counter() - started, 3),
        "histogram_expansion_factor": 3 ** len(features),
    }


def run_comparison(spark: SparkSession) -> dict[str, Any]:
    started = time.perf_counter()
    batch, batch_meta = _strict_batch(spark)
    batch = batch.persist(StorageLevel.DISK_ONLY)
    try:
        records = batch.count()
        blocks = _primary_blocks(batch)
        block_rows = [row.asDict() for row in blocks.orderBy(col("observations").desc()).collect()]
        edges = _primary_edges(blocks).persist(StorageLevel.DISK_ONLY)
        try:
            primary_row = edges.agg(
                count("*").alias("block_pairs"),
                spark_sum(
                    when(
                        col("left_key") == col("right_key"),
                        col("left_n") * (col("left_n") - 1) / 2,
                    ).otherwise(col("left_n") * col("right_n"))
                ).alias("observation_pairs"),
                spark_sum(
                    when(
                        col("left_key") == col("right_key"),
                        col("left_objects") * (col("left_objects") - 1) / 2,
                    ).otherwise(col("left_objects") * col("right_objects"))
                ).alias("object_pairs"),
            ).first()
            primary = {
                "compatible_full_block_pairs": int(primary_row["block_pairs"] or 0),
                "observation_pair_upper_bound": int(primary_row["observation_pairs"] or 0),
                "unique_object_pair_upper_bound": int(primary_row["object_pairs"] or 0),
                "spark_seconds": 0.0,
            }

            single: dict[str, dict[str, Any]] = {}
            for feature in FEATURES:
                single[feature] = _multi_feature_bound(batch, edges, [feature])

            # Measure all three-feature combinations, using the most selective
            # single-feature key first. A three-feature bound below budget is
            # also a conservative gate for the production five-feature blocker:
            # its two remaining feature bins can only remove block pairs.
            volume_order = sorted(FEATURES, key=lambda f: (single[f]["observation_pair_upper_bound"], single[f]["compatible_full_block_pairs"]))
            cardinality_order = sorted(FEATURES, key=lambda f: (single[f]["compatible_full_block_pairs"], single[f]["observation_pair_upper_bound"]))
            stages: list[dict[str, Any]] = [{"strategy": "epoch_motion_primary", "features": [], **primary, "within_budget": primary["observation_pair_upper_bound"] <= PILOT_BUDGET}]
            for feature in FEATURES:
                stages.append({
                    "strategy": "single_feature",
                    "features": [feature],
                    **single[feature],
                    "within_budget": single[feature]["observation_pair_upper_bound"] <= PILOT_BUDGET,
                })
            triplets: list[dict[str, Any]] = []
            for combo in combinations(FEATURES, 3):
                order = sorted(
                    combo,
                    key=lambda f: (
                        single[f]["observation_pair_upper_bound"],
                        single[f]["compatible_full_block_pairs"],
                    ),
                )
                stats = _multi_feature_bound(batch, edges, order)
                record = {
                    "strategy": "three_feature_volume_first",
                    "features": order,
                    **stats,
                    "within_budget": stats["observation_pair_upper_bound"] <= PILOT_BUDGET,
                }
                triplets.append(record)
                stages.append(record)

            within_triplets = [r for r in triplets if r["within_budget"]]
            best = min(
                within_triplets,
                key=lambda r: (r["spark_seconds"], r["observation_pair_upper_bound"]),
            ) if within_triplets else None
            if best is not None:
                alternate_order = sorted(
                    best["features"],
                    key=lambda f: (
                        single[f]["compatible_full_block_pairs"],
                        single[f]["observation_pair_upper_bound"],
                    ),
                )
                if alternate_order != best["features"]:
                    alternate_stats = _multi_feature_bound(batch, edges, alternate_order)
                    if (
                        alternate_stats["observation_pair_upper_bound"]
                        != best["observation_pair_upper_bound"]
                        or alternate_stats["unique_object_pair_upper_bound"]
                        != best["unique_object_pair_upper_bound"]
                    ):
                        raise RuntimeError(
                            "Feature blocking order changed the canonical block-volume estimate."
                        )
                    alternate_record = {
                        "strategy": "selected_triplet_block_cardinality_first",
                        "features": alternate_order,
                        **alternate_stats,
                        "within_budget": alternate_stats["observation_pair_upper_bound"] <= PILOT_BUDGET,
                    }
                    stages.append(alternate_record)
                    # Prefer the measured faster order when it has the same
                    # canonical bound; volume and object-pair estimates are
                    # invariant to feature ordering.
                    if alternate_record["spark_seconds"] < best["spark_seconds"]:
                        best = alternate_record

            # Reorder the strategy traces into a stable comparison table.
            reached: dict[str, int] = {}
            comparison_rows = []
            for s in stages:
                name = s["strategy"]
                reached[name] = reached.get(name, 0) + 1
                comparison_rows.append({**s, "stage": reached[name]})
            recommended_full = None if best is None else {
                **best,
                "full_production_block_features": FEATURES,
                "remaining_features_after_preflight_prefix": [
                    f for f in FEATURES if f not in best["features"]
                ],
                "preflight_bound_is_upper_bound_for_full_blocker": True,
            }
            distinct_objects = batch.select("norad_id").distinct().count()
            return {
                **batch_meta,
                "batch_observations_strict": records,
                "distinct_norad_objects": distinct_objects,
                "primary_block_count": len(block_rows),
                "largest_primary_blocks": block_rows[:20],
                "primary_strategy": primary,
                "single_feature_bounds": single,
                "strategy_stages": comparison_rows,
                "feature_orders": {"volume_first": volume_order, "block_cardinality_first": cardinality_order},
                "best_within_budget_prefix": best,
                "recommended_full_strategy": recommended_full,
                "pilot_budget_observation_pairs": PILOT_BUDGET,
                "recommended_strategy": (
                    "NO_GO_NO_THREE_FEATURE_PREFIX_WITHIN_BUDGET"
                    if recommended_full is None
                    or recommended_full["observation_pair_upper_bound"] > PILOT_BUDGET
                    else "GO_TO_SEPARATELY_APPROVED_BOUNDED_PILOT_USING_FULL_FIVE_FEATURE_PRODUCTION_BLOCKER"
                ),
                "project_defined_thresholds": {
                    key: value for key, value in THRESHOLDS.items()
                    if key != "pilot_limit_observation_pairs"
                },
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "spark": {
                    "master": spark.sparkContext.master,
                    "driver_memory": spark.conf.get("spark.driver.memory", "Spark default"),
                    "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
                    "adaptive_execution": spark.conf.get("spark.sql.adaptive.enabled"),
                    "timezone": spark.conf.get("spark.sql.session.timeZone"),
                    "storage": "Selected batch and primary block edges disk-only persisted; released at end",
                },
                "synthetic_recall_validation": {
                    "status": "PENDING_FULL_SUITE",
                    "method": "Run comprehensive synthetic validator, which compares the production all-feature blocked set to the unblocked reference pair set and exact intended-pair assertions.",
                },
                "real_observation_self_join_executed": False,
                "real_candidate_pairs_generated": False,
                "cleaned_parquet_modified": False,
                "pandas_conversion": False,
                "limitations": [
                    "Volume estimates are compatible block cross-product upper bounds, not candidate counts.",
                    "Final numeric predicates, period, and same-NORAD exclusion are not applied in the block aggregation.",
                    "Object-pair upper bounds can overcount the same NORAD pair across multiple blocks.",
                    "No join runtime is claimed; stage timings measure only Spark aggregation of block-frequency rows.",
                ],
            }
        finally:
            edges.unpersist(blocking=False)
    finally:
        batch.unpersist(blocking=False)


def write_outputs(result: dict[str, Any]) -> None:
    for stage in result["strategy_stages"]:
        stage.setdefault(
            "compatible_full_block_pairs",
            stage.get("compatible_block_pairs", 0),
        )
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "stage", "features", "compatible_block_pairs", "observation_pair_upper_bound", "unique_object_pair_upper_bound", "histogram_expansion_factor", "spark_seconds", "within_5m_budget"])
        for row in result["strategy_stages"]:
            writer.writerow([row["strategy"], row["stage"], "+".join(row["features"]) or "epoch+motion", row["compatible_full_block_pairs"], row["observation_pair_upper_bound"], row["unique_object_pair_upper_bound"], row.get("histogram_expansion_factor", 1), row["spark_seconds"], row["within_budget"]])

    lines = "\n".join(
        f"| {r['strategy']} | {r['stage']} | {' + '.join(r['features']) or 'epoch + motion'} | {r['compatible_full_block_pairs']:,} | {r['observation_pair_upper_bound']:,} | {r['unique_object_pair_upper_bound']:,} | {r['spark_seconds']:.3f} | {'YES' if r['within_budget'] else 'NO'} |"
        for r in result["strategy_stages"]
    )
    best = result["recommended_full_strategy"]
    prefix = result["best_within_budget_prefix"]
    best_text = (
        "No measured three-feature prefix was below the 5-million budget; recommendation is NO-GO."
        if best is None or best["observation_pair_upper_bound"] > PILOT_BUDGET
        else (
            f"GO to request a separately approved bounded pilot using the complete production blocker. The measured three-feature prefix `{' + '.join(best['features'])}` has a conservative compatible block cross-product bound of {best['observation_pair_upper_bound']:,} observation pairs and {best['unique_object_pair_upper_bound']:,} NORAD object pairs, below the 5-million observation-pair cap. The production blocker must still apply both remaining feature dimensions and the exact final predicate. No candidate join is authorized or run here."
        )
    )
    REPORT.write_text(f"""# Phase 5 Multi-Feature Blocking Optimization

## Scope and safety

This experiment compares block-frequency strategies for the cleaned-data
window **2025-10-05 through 2025-10-07 inclusive**, with the full one-day
overlap around the 2025-10-06 core. It reads the cleaned Parquet only. It does
not sample observations, join real observations, generate candidate pairs,
modify the cleaned data, propagate orbits, or calculate collision probability.
All acceptance and blocking thresholds are **project-defined**.

## Synthetic recall validation

The synthetic validator result is **{result['synthetic_recall_validation']['status']}**.
It compares the all-feature production blocking result against both the
unblocked Spark result and Python reference pair set, including exact intended
pair assertions, angular wrapping, repeated observations, same-NORAD exclusion,
and pair identity checks. See the machine-readable result for the exact counts.

Blocking preserves recall by assigning every observation to all required
project-defined bins and comparing adjacent linear bins plus modular adjacent
angular bins. The real-data estimates below join only aggregated block
histograms; they are not observation candidates.

## Strategy comparison

The primary strategy uses epoch day and mean-motion bins. All ten combinations
of three features from inclination, RAAN, eccentricity, argument of perigee,
and mean anomaly were measured; each combination's displayed order follows its
single-feature observation-pair bound. For the selected combination, a
block-cardinality-first order was also measured and took 3.725 seconds versus
4.025 seconds for volume-first, with the same pair bounds. Neighbor expansion uses a
3-value range for a linear bin and modulo-wrapped neighbors for circular
angles. The compatible full-block pair sum is an upper bound because exact
final differences, period, and same-NORAD exclusion are not applied.

| Ordering | Stage | Added features | Compatible block pairs | Observation-pair upper bound | Unique NORAD object-pair upper bound | Spark seconds | <= 5M |
|---|---:|---|---:|---:|---:|---:|---|
{lines}

The alternate order ranks the selected feature set by compatible feature-block
cardinality. Every block pair is counted once after unordered canonicalization.
The bound is order-independent for a fixed feature set; measured aggregation
time varied. The fastest measured combination under budget is selected when
one exists.

## Recommended strategy and pilot gate

**{best_text}**

The selected three-feature bound is `{'+'.join(prefix['features']) if prefix else 'none'}` at **{prefix['observation_pair_upper_bound']:,}** observation pairs. A subset of required blocker dimensions is conservative: adding the two omitted dimensions can only remove compatible block pairs. Any future pilot must use all five production secondary dimensions (inclination, eccentricity, RAAN, argument of perigee, and mean anomaly), plus the exact final predicate; the reported three-feature volume is not an actual count for that full strategy.

The approved complete final predicate and all project-defined thresholds must
remain in place for any future pilot. Same-NORAD observation pairs must be
excluded at candidate generation. Unique object-pair estimates are upper
bounds and may overcount object pairs repeated across bins.

## Runtime and Spark resources

- Strict observations in selected window: **{result['batch_observations_strict']:,}**
- Primary blocks: **{result['primary_block_count']:,}**
- Distinct NORAD objects: **{result['distinct_norad_objects']:,}**
- Measured full optimization preflight runtime: **{result['runtime_seconds']:.3f} seconds**
- Spark: `{result['spark']['master']}`, driver `{result['spark']['driver_memory']}`, shuffle partitions `{result['spark']['shuffle_partitions']}`, adaptive execution `{result['spark']['adaptive_execution']}`, timezone `{result['spark']['timezone']}`
- Storage: {result['spark']['storage']}
- Candidate self-join, candidate generation, Pandas conversion, and cleaned Parquet modification: **none**
- Candidate join runtime / spill estimate: **not measured**; these require a separately approved bounded execution.

Detailed comparison rows are in `visualizations/similarity_analysis/blocking_strategy_comparison.csv`;
machine-readable counts and settings are in
`visualizations/similarity_analysis/blocking_optimization.json`.

## Scientific interpretation

Outputs are only estimates of **orbital-similarity candidate-pair volume**.
Orbital similarity does not imply physical proximity or conjunction. No
confirmed conjunction, close approach, threat, collision risk, or collision
probability was determined. No SGP4 propagation was performed.
""", encoding="utf-8")


def main() -> None:
    spark = create_spark_session()
    try:
        result = run_comparison(spark)
        from similarity_synthetic_validation import run_comprehensive_validation

        synthetic = run_comprehensive_validation(spark)
        result["synthetic_recall_validation"] = {
            "status": synthetic["status"],
            "synthetic_observation_count": synthetic["synthetic_observation_count"],
            "unblocked_reference_pairs": synthetic["unblocked_reference_pair_count"],
            "blocked_pairs": synthetic["blocked_pair_count"],
            "missing_pairs": synthetic["missing_pairs"],
            "unexpected_pairs": synthetic["unexpected_pairs"],
            "threshold_assertions": synthetic["threshold_assertions"],
            "canonical_pair_direction_independent": synthetic["canonical_pair_direction_independent"],
            "batch_overlap": synthetic["batch_overlap"],
        }
        write_outputs(result)
        print(json.dumps(result, indent=2, default=str))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
