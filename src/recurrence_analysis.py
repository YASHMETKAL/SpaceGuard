"""Streaming object-level summaries of the bounded Phase 5 candidate outputs.

This script never reads the cleaned Parquet and never generates candidate pairs.
It consumes only the existing Phase 5 unique object-pair CSV and pilot summary.
"""
from __future__ import annotations

import csv
import json
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE5 = ROOT / "visualizations" / "similarity_analysis"
OUT = ROOT / "visualizations" / "recurrence_analysis"
REPORT = ROOT / "logs" / "recurrence_object_analysis_report.md"
AUDIT = ROOT / "logs" / "recurrence_verification_audit.md"
PAIR_CSV = PHASE5 / "unique_object_pair_candidates.csv"
PILOT_JSON = PHASE5 / "pilot_summary.json"
TOP_CSV = OUT / "top_objects_by_candidate_frequency.csv"
CONCENTRATION_CSV = OUT / "object_pair_concentration.csv"
TOP_PNG = OUT / "top_objects_by_candidate_frequency.png"
CONCENTRATION_PNG = OUT / "candidate_concentration.png"
EXPECTED_PAIR_COLUMNS = {
    "norad_id_a", "norad_id_b", "supporting_observation_pair_count",
    "distinct_left_observations", "distinct_right_observations",
}
TOP_N = (1, 5, 10, 20, 50, 100)
TOP_ROWS = 100


def _rss_peak_bytes() -> int:
    """Return process peak RSS; ru_maxrss is bytes on macOS and KiB on Linux."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if Path("/System/Library").exists() else value * 1024)


def _require_schema(path: Path, expected: set[str]) -> list[str]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
    missing = expected.difference(columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return columns


def _make_charts(top_rows: list[dict[str, Any]], concentration: list[dict[str, Any]]) -> None:
    import os

    cache_dir = Path("/tmp/spaceguard-mpl-phase7")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, blue, teal, gold = "#16324F", "#2878B5", "#2A9D8F", "#E9A23B"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 13, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
    })

    shown = top_rows[:20]
    labels = [str(row["norad_id"]) for row in shown][::-1]
    values = [int(row["total_candidate_observations"]) for row in shown][::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(labels, values, color=blue)
    ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=8)
    ax.set_xlabel("Incident observation-pair candidate rows")
    ax.set_ylabel("NORAD object ID")
    ax.set_title("Objects with the Most Candidate-Pair Records", loc="left", color=navy, fontweight="bold")
    ax.set_xlim(0, max(values) * 1.16)
    fig.text(0.01, 0.01, "Incident counts sum a pair's supporting rows for each endpoint; objects are not classified by status.", color="#667085", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(TOP_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    points = [row for row in concentration if row["row_type"] == "top_object_union"]
    xs = [int(row["top_n_objects"]) for row in points]
    ys = [100 * float(row["share_of_all_observation_pairs"]) for row in points]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(xs, ys, marker="o", markersize=7, linewidth=2.4, color=teal)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=navy)
    ax.set_xticks(xs)
    ax.set_xlabel("Top-ranked NORAD objects included (union; each pair counted once)")
    ax.set_ylabel("Share of all observation-pair candidate rows")
    ax.set_ylim(0, min(100, max(ys) * 1.3 + 1))
    ax.set_title("Candidate-Record Concentration Among Top Objects", loc="left", color=navy, fontweight="bold")
    fig.text(0.01, 0.01, "Ranking uses total incident candidate rows. Top-object pair overlap is deduplicated in the union.", color="#667085", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CONCENTRATION_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    _require_schema(PAIR_CSV, EXPECTED_PAIR_COLUMNS)
    if not PILOT_JSON.is_file():
        raise FileNotFoundError(PILOT_JSON)
    with PILOT_JSON.open(encoding="utf-8") as stream:
        pilot = json.load(stream)

    # One scalar record per NORAD ID, and one scalar count per frequency.
    objects: dict[int, dict[str, int]] = {}
    pair_frequency_distribution: Counter[int] = Counter()
    pair_keys: set[tuple[int, int]] = set()
    pair_rows = 0
    observation_pair_rows = 0
    with PAIR_CSV.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            a, b = int(row["norad_id_a"]), int(row["norad_id_b"])
            count = int(row["supporting_observation_pair_count"])
            if a >= b:
                raise ValueError(f"Noncanonical NORAD pair order in input: {a}, {b}")
            if count <= 0:
                raise ValueError(f"Nonpositive supporting count for pair {a}, {b}")
            key = (a, b)
            if key in pair_keys:
                raise ValueError(f"Duplicate unique-object pair row: {key}")
            pair_keys.add(key)
            pair_rows += 1
            observation_pair_rows += count
            pair_frequency_distribution[count] += 1
            for obj, counterpart in ((a, b), (b, a)):
                stat = objects.setdefault(obj, {
                    "total_candidate_observations": 0,
                    "distinct_counterpart_objects": 0,
                    "max_pair_frequency": 0,
                    "sum_pair_frequency": 0,
                    "recurring_counterpart_objects": 0,
                })
                stat["total_candidate_observations"] += count
                stat["distinct_counterpart_objects"] += 1
                stat["max_pair_frequency"] = max(stat["max_pair_frequency"], count)
                stat["sum_pair_frequency"] += count
                if count >= 2:
                    stat["recurring_counterpart_objects"] += 1

    expected_observation_rows = int(pilot["observation_pairs"]["after_exact_final_predicate"])
    expected_pair_rows = int(pilot["unique_unordered_norad_object_pairs"])
    if pair_rows != expected_pair_rows or observation_pair_rows != expected_observation_rows:
        raise ValueError(
            f"Input does not reconcile: pair rows {pair_rows}/{expected_pair_rows}; "
            f"support sum {observation_pair_rows}/{expected_observation_rows}"
        )

    ranked = sorted(
        objects.items(),
        key=lambda item: (
            -item[1]["total_candidate_observations"],
            -item[1]["distinct_counterpart_objects"],
            item[0],
        ),
    )
    top_object_rows: list[dict[str, Any]] = []
    for rank, (norad, stat) in enumerate(ranked[:TOP_ROWS], start=1):
        top_object_rows.append({
            "rank": rank,
            "norad_id": norad,
            "total_candidate_observations": stat["total_candidate_observations"],
            "distinct_counterpart_objects": stat["distinct_counterpart_objects"],
            "max_pair_frequency": stat["max_pair_frequency"],
            "average_pair_frequency": stat["sum_pair_frequency"] / stat["distinct_counterpart_objects"],
            "recurring_counterpart_objects": stat["recurring_counterpart_objects"],
        })

    # Top-N union coverage: sum each unique pair once if either endpoint is in N.
    concentration: list[dict[str, Any]] = []
    selected_ns = [min(n, len(ranked)) for n in TOP_N]
    selected_sets = {
        n: {norad for norad, _ in ranked[:n]}
        for n in set(selected_ns)
    }
    union_pair_counts = Counter()
    union_observation_counts = Counter()
    with PAIR_CSV.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            a, b = int(row["norad_id_a"]), int(row["norad_id_b"])
            count = int(row["supporting_observation_pair_count"])
            for n, chosen in selected_sets.items():
                if a in chosen or b in chosen:
                    union_pair_counts[n] += 1
                    union_observation_counts[n] += count

    cumulative_observations = 0
    for frequency, unique_pairs in sorted(pair_frequency_distribution.items()):
        obs_rows = frequency * unique_pairs
        cumulative_observations += obs_rows
        concentration.append({
            "row_type": "pair_frequency_distribution",
            "top_n_objects": "",
            "pair_frequency": frequency,
            "unique_object_pair_count": unique_pairs,
            "candidate_observation_pair_count": obs_rows,
            "share_of_all_observation_pairs": obs_rows / observation_pair_rows,
            "cumulative_share_of_all_observation_pairs": cumulative_observations / observation_pair_rows,
        })
    for n in selected_ns:
        concentration.append({
            "row_type": "top_object_union",
            "top_n_objects": n,
            "pair_frequency": "",
            "unique_object_pair_count": union_pair_counts[n],
            "candidate_observation_pair_count": union_observation_counts[n],
            "share_of_all_observation_pairs": union_observation_counts[n] / observation_pair_rows,
            "cumulative_share_of_all_observation_pairs": "",
        })

    with TOP_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "rank", "norad_id", "total_candidate_observations",
            "distinct_counterpart_objects", "max_pair_frequency",
            "average_pair_frequency", "recurring_counterpart_objects",
        ])
        writer.writeheader()
        writer.writerows(top_object_rows)
    with CONCENTRATION_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "row_type", "top_n_objects", "pair_frequency",
            "unique_object_pair_count", "candidate_observation_pair_count",
            "share_of_all_observation_pairs", "cumulative_share_of_all_observation_pairs",
        ])
        writer.writeheader()
        writer.writerows(concentration)

    _make_charts(top_object_rows, concentration)

    # Re-open generated CSVs to validate row counts and ordering.
    with TOP_CSV.open(newline="", encoding="utf-8") as stream:
        written_top = list(csv.DictReader(stream))
    with CONCENTRATION_CSV.open(newline="", encoding="utf-8") as stream:
        written_concentration = list(csv.DictReader(stream))
    if len(written_top) != min(TOP_ROWS, len(objects)):
        raise ValueError("Top-object CSV row count validation failed")
    if len(written_concentration) != len(pair_frequency_distribution) + len(selected_ns):
        raise ValueError("Concentration CSV row count validation failed")
    if any(
        int(written_top[i]["total_candidate_observations"])
        < int(written_top[i + 1]["total_candidate_observations"])
        for i in range(len(written_top) - 1)
    ):
        raise ValueError("Top-object output is not sorted by total candidate observations")
    for path in (TOP_PNG, CONCENTRATION_PNG):
        if not path.is_file() or path.stat().st_size < 10_000:
            raise ValueError(f"Missing or implausibly small plot: {path}")

    all_object_incidence = sum(s["total_candidate_observations"] for s in objects.values())
    multi_recurring_objects = sum(s["recurring_counterpart_objects"] >= 2 for s in objects.values())
    recurring_pairs = sum(n for f, n in pair_frequency_distribution.items() if f >= 2)
    top10_union_share = union_observation_counts[min(10, len(ranked))] / observation_pair_rows
    runtime = time.perf_counter() - started
    peak_rss = _rss_peak_bytes()
    memory_mib = peak_rss / (1024 * 1024)
    top1 = top_object_rows[0]
    broadest_norad, broadest_stat = min(
        objects.items(),
        key=lambda item: (-item[1]["distinct_counterpart_objects"], item[0]),
    )
    top10_incidence = sum(r["total_candidate_observations"] for r in top_object_rows[:10])
    top10_incidence_share = top10_incidence / all_object_incidence
    concentration_text = "\n".join(
        f"| {n} | {union_pair_counts[n]:,} | {union_observation_counts[n]:,} | {union_observation_counts[n]/observation_pair_rows:.2%} |"
        for n in selected_ns
    )
    top_lines = "\n".join(
        f"| {r['rank']} | {r['norad_id']} | {r['total_candidate_observations']:,} | {r['distinct_counterpart_objects']:,} | {r['max_pair_frequency']:,} | {r['average_pair_frequency']:.2f} | {r['recurring_counterpart_objects']:,} |"
        for r in top_object_rows[:10]
    )
    REPORT.write_text(f"""# Phase 7 Object-Level Pattern Analysis Report

## Objective and scope

This read-only analysis summarizes how NORAD objects recur in the completed Phase 5 bounded-pilot candidate pairs. It uses only `visualizations/similarity_analysis/unique_object_pair_candidates.csv` and the existing `pilot_summary.json`; no new pairs were generated. The pilot covers `[2025-10-05, 2025-10-08)` around the 2025-10-06 core date.

## Reconciliation

The unique object-pair CSV contains **{pair_rows:,}** rows and its supporting counts sum to **{observation_pair_rows:,}** candidate observation-pair rows. Both match the Phase 5 pilot summary ({expected_pair_rows:,} unique pairs; {expected_observation_rows:,} exact-predicate observation pairs). There are **{len(objects):,}** distinct NORAD objects represented. Summed object-level incident counts equal **{all_object_incidence:,}**, exactly twice the pair-row total because each pair has two endpoints.

## Objects with the most candidate-pair records

For each object, `total_candidate_observations` sums the supporting observation-pair count for every distinct counterpart. This is an endpoint-incidence total: an observation-pair row contributes once to each of its two objects. `average_pair_frequency` is the mean supporting count across that object's distinct counterpart pairs. A recurring pair is defined here descriptively as a unique object pair with at least two supporting observation-pair rows.

| Rank | NORAD ID | Total candidate observations | Distinct counterpart objects | Max pair frequency | Average pair frequency | Recurring counterpart objects |
|---:|---:|---:|---:|---:|---:|---:|
{top_lines}

The top-ranked object is NORAD **{top1['norad_id']}**, with **{top1['total_candidate_observations']:,}** incident candidate rows over **{top1['distinct_counterpart_objects']:,}** counterpart objects. The top ten have {top10_incidence:,} combined endpoint incidences ({top10_incidence_share:.2%} of all endpoint incidences). This endpoint total double-counts candidate rows when both objects are in the group.

## Repeated-pair structure and concentration

There are **{recurring_pairs:,}** unique object pairs with frequency at least two. **{multi_recurring_objects:,}** objects participate in at least two such recurring pairs. The charts and `top_objects_by_candidate_frequency.csv` highlight objects by incident candidate-row totals; `object_pair_concentration.csv` includes the unique pair-frequency distribution and top-N union coverage. In union coverage, a candidate pair is counted once if either endpoint is among the selected top-N objects.

| Top-ranked objects | Unique pairs touched | Candidate rows in union | Share of all candidate rows |
|---:|---:|---:|---:|
{concentration_text}

The top ten objects touch {union_observation_counts[min(10, len(ranked))]:,} candidate rows ({top10_union_share:.2%} of the pilot total) when pairs are counted once. This quantifies concentration in this bounded candidate output; it is not an object importance or risk score.

By counterpart breadth, NORAD **{broadest_norad}** is the most connected object, with **{broadest_stat['distinct_counterpart_objects']:,}** distinct counterpart objects; **{broadest_stat['recurring_counterpart_objects']:,}** of those pairs have frequency ≥2. This is a descriptive count of pilot pair records, not an operational or physical property.

Pair-frequency context: **{recurring_pairs:,} of {pair_rows:,} unique pairs** are repeated (frequency ≥2), supporting **{observation_pair_rows - pair_frequency_distribution[1]:,} of {observation_pair_rows:,}** candidate rows. The complete frequency-by-pair-count data is in `object_pair_concentration.csv`.

## Interpretation and limitations

These results describe recurring orbital-similarity candidate records within the bounded pilot, based on stored orbital elements and epochs. They do not identify physical proximity, conjunctions, collision threats, probability, operational status, or object classifications. Repeated appearances can reflect repeated source observations and this materialization's pair multiplicity; they do not independently establish a physical or operational pattern. The project-defined candidate thresholds and pilot time window limit generalization. No full dataset was processed.

## Runtime and resource observation

Script wall-clock runtime: **{runtime:.2f} seconds**. Process peak RSS measured via the standard-library resource interface: approximately **{memory_mib:.1f} MiB**. This is process peak resident memory, not total system memory.

## Recommendation

**NO-GO for Phase 8 pending review.** This report covers only the existing bounded pilot and does not authorize full-dataset processing.
""", encoding="utf-8")

    recurring_pair_obs = observation_pair_rows - pair_frequency_distribution[1]
    AUDIT.write_text(f"""# Phase 7 Verification Audit

## Read-only controls

- Inputs: existing Phase 5 `unique_object_pair_candidates.csv` and `pilot_summary.json` only.
- The cleaned Parquet, observation-pair detail CSV, and Phase 6 images were not required or read by the analysis.
- No candidate-generation code, Spark, self-join, Pandas, classification lookup, or source-data write was used.
- Output writes were limited to the requested Phase 7 source, CSV, PNG, report, and audit paths.

## Count validation

| Validation | Result |
|---|---|
| Unique object-pair input rows | {pair_rows:,}; expected {expected_pair_rows:,}: **{'PASS' if pair_rows == expected_pair_rows else 'FAIL'}** |
| Sum of supporting observation-pair counts | {observation_pair_rows:,}; expected {expected_observation_rows:,}: **{'PASS' if observation_pair_rows == expected_observation_rows else 'FAIL'}** |
| Unique unordered NORAD pair keys | {len(pair_keys):,}; duplicate keys rejected during streaming |
| Canonical pair ordering | PASS; all rows satisfy NORAD A < NORAD B |
| Endpoint incidence reconciliation | {all_object_incidence:,} = 2 × {observation_pair_rows:,}: **{'PASS' if all_object_incidence == 2 * observation_pair_rows else 'FAIL'}** |
| Frequency distribution | {sum(pair_frequency_distribution.values()):,} unique pairs and {sum(f*n for f,n in pair_frequency_distribution.items()):,} supporting rows |
| Recurring-pair count (frequency ≥2) | {recurring_pairs:,} unique pairs, supporting {recurring_pair_obs:,} candidate rows |
| Objects with at least two recurring counterparts | {multi_recurring_objects:,} |
| Top-object CSV | {len(written_top):,} rows; sorted descending by incident candidate observations |
| Concentration CSV | {len(written_concentration):,} rows; {len(pair_frequency_distribution):,} frequency rows plus {len(selected_ns):,} top-N union rows |
| Concentration union check | Top-N rows count each object pair once if either endpoint is in the group; top-10 coverage {union_observation_counts[min(10,len(ranked))]:,} / {observation_pair_rows:,} = {top10_union_share:.2%} |
| PNG outputs | Both requested PNGs exist and exceed minimum size; generated at 300 DPI |

## Resources

- Wall-clock runtime: **{runtime:.2f} seconds**.
- Peak process RSS: approximately **{memory_mib:.1f} MiB** ({peak_rss:,} bytes, process peak).
- The CSV was streamed twice; memory held scalar aggregates per unique NORAD object, a set of unique object-pair keys for duplicate detection, and bounded chart summaries. No full observation-pair table was loaded.

## Scientific limits and decision

The output reports candidate-record recurrence only. It does not infer physical proximity, conjunction, collision risk, object status, or object classification. **PASS — outputs reconcile with the Phase 5 pilot summary. Recommendation: NO-GO for Phase 8 until review.**
""", encoding="utf-8")

    # Final audit-output and image integrity checks.
    from PIL import Image
    for path in (TOP_PNG, CONCENTRATION_PNG):
        with Image.open(path) as image:
            image.verify()

    print(json.dumps({
        "runtime_seconds": round(runtime, 3),
        "peak_rss_bytes": peak_rss,
        "norad_objects": len(objects),
        "unique_object_pairs": pair_rows,
        "observation_pair_rows": observation_pair_rows,
        "recurring_pairs": recurring_pairs,
        "objects_in_multiple_recurring_pairs": multi_recurring_objects,
        "top1_norad": top1["norad_id"],
        "top10_union_share": top10_union_share,
        "outputs": [str(p.relative_to(ROOT)) for p in (TOP_CSV, CONCENTRATION_CSV, TOP_PNG, CONCENTRATION_PNG, REPORT, AUDIT)],
    }, indent=2))


if __name__ == "__main__":
    main()
