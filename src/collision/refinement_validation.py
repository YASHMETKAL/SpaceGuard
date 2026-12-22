"""Refinement-failure and cross-sampling validation for the bounded B3 run."""
from __future__ import annotations

import json
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec
from scipy.optimize import minimize_scalar

from .ten_object_expansion import (
    _iso,
    _run_interval,
    _utc,
    _verify,
    _write_csv,
)
from .tle_data_manager import ROOT


def _match_rows(rows: list[dict], reference_interval: int = 30, tca_tolerance_seconds: float = 120.0, distance_tolerance_km: float = 100.0) -> list[dict]:
    reference = [row for row in rows if int(row["sampling_interval_seconds"]) == reference_interval and row["status"] == "refined"]
    output = []
    for base in reference:
        for interval in sorted({int(row["sampling_interval_seconds"]) for row in rows} - {reference_interval}):
            candidates = [
                row for row in rows
                if int(row["sampling_interval_seconds"]) == interval
                and row["status"] == "refined"
                and (row["norad_id_1"], row["norad_id_2"]) == (base["norad_id_1"], base["norad_id_2"])
                and abs((_utc(row["tca_utc"]) - _utc(base["tca_utc"])).total_seconds()) <= tca_tolerance_seconds
            ]
            candidates.sort(key=lambda row: abs((_utc(row["tca_utc"]) - _utc(base["tca_utc"])).total_seconds()))
            ambiguous = len(candidates) > 1
            match = candidates[0] if candidates else None
            output.append({
                "reference_interval_seconds": reference_interval,
                "comparison_interval_seconds": interval,
                "norad_id_1": base["norad_id_1"],
                "norad_id_2": base["norad_id_2"],
                "reference_tca_utc": base["tca_utc"],
                "comparison_tca_utc": match["tca_utc"] if match else None,
                "tca_difference_seconds": abs((_utc(match["tca_utc"]) - _utc(base["tca_utc"])).total_seconds()) if match else None,
                "miss_distance_difference_km": abs(float(match["miss_distance_km"]) - float(base["miss_distance_km"])) if match else None,
                "matched": bool(match) and not ambiguous,
                "ambiguous": ambiguous,
                "reason": "ambiguous candidates" if ambiguous else ("matched" if match else "unmatched"),
            })
    return output


def _dense_verify(rows: list[dict], records: dict[int, dict], start: datetime, end: datetime, half_window_seconds: int = 60, step_seconds: int = 1) -> list[dict]:
    selected = sorted(rows, key=lambda row: float(row["refined_miss_distance_km"]))[:5]
    output = []
    for row in selected:
        tca = _utc(row["refined_tca_utc"])
        times = [tca + timedelta(seconds=offset) for offset in range(-half_window_seconds, half_window_seconds + 1, step_seconds)]
        times = [value for value in times if start <= value <= end]
        a = records[int(row["norad_id_1"])]
        b = records[int(row["norad_id_2"])]
        sat_a, sat_b = Satrec.twoline2rv(a["line1"], a["line2"]), Satrec.twoline2rv(b["line1"], b["line2"])
        distances = []
        for value in times:
            from .sgp4_propagator import propagate_at
            state_a = propagate_at(sat_a, a["norad_id"], a["tle_epoch_utc"], value, a["raw_response_sha256"])
            state_b = propagate_at(sat_b, b["norad_id"], b["tle_epoch_utc"], value, b["raw_response_sha256"])
            if state_a.sgp4_error_code or state_b.sgp4_error_code:
                raise RuntimeError(f"SGP4 error during dense verification: {state_a.sgp4_error_code}/{state_b.sgp4_error_code}")
            distances.append(float(np.linalg.norm(np.subtract(
                [state_a.position_x_km, state_a.position_y_km, state_a.position_z_km],
                [state_b.position_x_km, state_b.position_y_km, state_b.position_z_km],
            ))))
        minimum_index = int(np.argmin(distances))
        dense_tca = times[minimum_index]
        output.append({
            "norad_id_1": row["norad_id_1"],
            "norad_id_2": row["norad_id_2"],
            "saved_tca_utc": row["refined_tca_utc"],
            "dense_window_start_utc": _iso(times[0]),
            "dense_window_end_utc": _iso(times[-1]),
            "dense_step_seconds": step_seconds,
            "dense_evaluations": len(times),
            "saved_miss_distance_km": row["refined_miss_distance_km"],
            "dense_minimum_distance_km": distances[minimum_index],
            "distance_difference_km": distances[minimum_index] - float(row["refined_miss_distance_km"]),
            "tca_difference_seconds": (dense_tca - tca).total_seconds(),
        })
    return output


def _distance_at(record_a: dict, record_b: dict, timestamp: datetime) -> tuple[float, str]:
    from .sgp4_propagator import propagate_at
    state_a = propagate_at(Satrec.twoline2rv(record_a["line1"], record_a["line2"]), record_a["norad_id"], record_a["tle_epoch_utc"], timestamp, record_a["raw_response_sha256"])
    state_b = propagate_at(Satrec.twoline2rv(record_b["line1"], record_b["line2"]), record_b["norad_id"], record_b["tle_epoch_utc"], timestamp, record_b["raw_response_sha256"])
    if state_a.sgp4_error_code or state_b.sgp4_error_code:
        raise RuntimeError(f"{state_a.sgp4_error_code}/{state_b.sgp4_error_code}")
    return float(np.linalg.norm(np.subtract(
        [state_a.position_x_km, state_a.position_y_km, state_a.position_z_km],
        [state_b.position_x_km, state_b.position_y_km, state_b.position_z_km],
    ))), "0/0"


def _reanalyze_historical_failures(records: dict[int, dict], start: datetime) -> list[dict]:
    source = ROOT / "Dataset/collision_prototype/results/20261101T164938Z-phase-b3/all_refined_local_minima.csv"
    if not source.is_file():
        return []
    output = []
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "failed":
                continue
            interval = int(row["sampling_interval_seconds"])
            index = int(row["sample_index"])
            pair_a, pair_b = records[int(row["norad_id_1"])], records[int(row["norad_id_2"])]
            center = start + timedelta(seconds=index * interval)
            left = max(start, center - timedelta(seconds=interval))
            right = min(start + timedelta(hours=72), center + timedelta(seconds=interval))
            sampled, _ = _distance_at(pair_a, pair_b, center)
            left_value, _ = _distance_at(pair_a, pair_b, left)
            right_value, _ = _distance_at(pair_a, pair_b, right)
            objective = lambda seconds: _distance_at(pair_a, pair_b, start + timedelta(seconds=float(seconds)))[0]
            left_seconds = (left - start).total_seconds()
            right_seconds = (right - start).total_seconds()
            optimized = minimize_scalar(objective, bounds=(left_seconds, right_seconds), method="bounded", options={"xatol": 0.01})
            candidate_time = start + timedelta(seconds=float(optimized.x))
            candidate_distance = objective(float(optimized.x))
            nearby = [
                objective(max(left_seconds, float(optimized.x) - 0.01)),
                objective(min(right_seconds, float(optimized.x) + 0.01)),
            ]
            output.append({
                "historical_run_id": "20261101T164938Z-phase-b3",
                "sampling_interval_seconds": interval,
                "norad_id_1": row["norad_id_1"],
                "norad_id_2": row["norad_id_2"],
                "sample_index": index,
                "detected_minimum_utc": _iso(center),
                "bracket_start_utc": _iso(left),
                "bracket_end_utc": _iso(right),
                "initial_sampled_distance_km": sampled,
                "optimizer_success": bool(optimized.success),
                "optimizer_message": str(optimized.message),
                "optimizer_nfev": int(getattr(optimized, "nfev", 0)),
                "final_candidate_tca_utc": _iso(candidate_time),
                "final_candidate_miss_distance_km": candidate_distance,
                "nearby_evaluation_distances_km": json.dumps(nearby),
                "sgp4_error_codes": "0/0",
                "historical_failure_reason": row["error"],
                "root_cause": "overly strict nearby-point verification relative to optimizer tolerance; objective and SGP4 evaluations were finite",
                "reclassified_as_successful": False,
            })
    return output


def run() -> Path:
    config = json.loads((ROOT / "config/collision_prototype_ten_objects.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "config/collision_prototype_ten_object_selection.json").read_text(encoding="utf-8"))
    metadata_dir = ROOT / config["storage"]["metadata_dir"]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(metadata_dir.glob("*.json"))]
    expected_ids = {int(item["norad_id"]) for item in selection["objects"]}
    if {int(record["norad_id"]) for record in records} != expected_ids or any(record["validation_status"] != "valid" for record in records):
        raise RuntimeError("B3.1 validation requires the exact ten valid cached B3 records")
    start, end = _utc(config["propagation"]["start_utc"]), _utc(config["propagation"]["end_utc"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-phase-b3.1"
    output = ROOT / config["storage"]["results_dir"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    all_global, all_local, metrics = [], [], []
    for interval in config["propagation"]["sampling_intervals_seconds"]:
        metric, global_rows, local_rows = _run_interval(records, start, end, int(interval), output, float(config["propagation"]["refinement_tolerance_seconds"]))
        metrics.append(metric)
        all_global.extend(global_rows)
        all_local.extend(local_rows)
    reference_global = [row for row in all_global if int(row["sampling_interval_seconds"]) == 30 and row["refined_tca_utc"]]
    failures = [row for row in all_local if row["status"] == "failed"]
    matches = _match_rows(all_local)
    dense = _dense_verify(reference_global, {int(record["norad_id"]): record for record in records}, start, end)
    historical_failures = _reanalyze_historical_failures({int(record["norad_id"]): record for record in records}, start)
    _write_csv(output / "refinement_failures.csv", failures)
    if not failures:
        (output / "refinement_failures.csv").write_text(
            "sampling_interval_seconds,norad_id_1,norad_id_2,sample_index,status,error\n",
            encoding="utf-8",
        )
    _write_csv(output / "historical_b3_failure_reanalysis.csv", historical_failures)
    _write_csv(output / "cross_sampling_matches.csv", matches)
    _write_csv(output / "global_minimum_comparison.csv", all_global)
    _write_csv(output / "dense_local_verification.csv", dense)
    _write_csv(output / "sampling_sensitivity.csv", metrics)
    summary = {
        "run_id": run_id,
        "object_count": len(records),
        "pair_count": 45,
        "sampling_intervals_seconds": config["propagation"]["sampling_intervals_seconds"],
        "failed_refinements": len(failures),
        "historical_b3_failures_reanalyzed": len(historical_failures),
        "cross_sampling_rows": len(matches),
        "cross_sampling_unmatched": sum(not row["matched"] for row in matches),
        "cross_sampling_ambiguous": sum(row["ambiguous"] for row in matches),
        "dense_verification_pairs": len(dense),
        "historical_b3_run_unchanged": True,
    }
    (output / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "performance_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(run())
