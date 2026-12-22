"""Bounded ten-object, 72-hour SGP4 close-approach experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import psutil
from sgp4.api import Satrec

from .close_approach import analyze_pair, result_dict
from .sgp4_propagator import propagate_at
from .tle_data_manager import ROOT


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_parquet(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    import pandas as pd
    pd.DataFrame(rows).to_parquet(path, index=False)


def _pairs(records: list[dict]) -> list[tuple[dict, dict]]:
    ordered = sorted(records, key=lambda record: int(record["norad_id"]))
    return list(combinations(ordered, 2))


def _run_interval(records: list[dict], start: datetime, end: datetime, interval: int, output: Path, tolerance: float) -> tuple[dict, list[dict], list[dict]]:
    expected_steps = int((end - start).total_seconds() // interval)
    timestamps = [start + timedelta(seconds=index * interval) for index in range(expected_steps + 1)]
    if timestamps[-1] != end:
        raise ValueError("Sampling interval must divide the configured 72-hour UTC interval exactly")
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    started = perf_counter()
    global_rows: list[dict] = []
    local_rows: list[dict] = []
    for record_1, record_2 in _pairs(records):
        pair_local: list[dict] = []
        result = analyze_pair(record_1, record_2, timestamps, refinement_tolerance_seconds=tolerance, local_minima_output=pair_local)
        row = result_dict(result)
        row.update({"sampling_interval_seconds": interval, "run_id": output.name})
        global_rows.append(row)
        for local in pair_local:
            local["sampling_interval_seconds"] = interval
            local["run_id"] = output.name
        local_rows.extend(pair_local)
    elapsed = perf_counter() - started
    rss_peak = process.memory_info().rss
    metrics = {
        "run_id": output.name,
        "sampling_interval_seconds": interval,
        "pair_count": len(global_rows),
        "timestamp_count": len(timestamps),
        "detected_local_minima": sum(int(row["detected_local_minima"]) for row in global_rows),
        "boundary_minima": sum(int(row["boundary_minima_detected"]) for row in global_rows),
        "refined_local_minima": sum(int(row["refined_local_minima_count"]) for row in global_rows),
        "failed_refinements": sum(int(row["refinement_failed_count"]) for row in global_rows),
        "runtime_seconds": elapsed,
        "rss_before_bytes": rss_before,
        "peak_process_rss_bytes": rss_peak,
        "memory_increase_bytes": max(0, rss_peak - rss_before),
        "propagation_grid_evaluations": len(records) * len(timestamps),
        "close_approach_refinement_evaluations": len(local_rows),
        "interval_start_utc": _iso(start),
        "interval_end_utc": _iso(end),
    }
    return metrics, global_rows, local_rows


def _verify(rows: list[dict], records_by_id: dict[int, dict]) -> list[dict]:
    verified = []
    for row in rows:
        a, b = records_by_id[int(row["norad_id_1"])], records_by_id[int(row["norad_id_2"])]
        tca = _utc(row["refined_tca_utc"])
        state_a = propagate_at(Satrec.twoline2rv(a["line1"], a["line2"]), a["norad_id"], a["tle_epoch_utc"], tca, a["raw_response_sha256"])
        state_b = propagate_at(Satrec.twoline2rv(b["line1"], b["line2"]), b["norad_id"], b["tle_epoch_utc"], tca, b["raw_response_sha256"])
        import numpy as np
        distance = float(np.linalg.norm(np.subtract(
            [state_a.position_x_km, state_a.position_y_km, state_a.position_z_km],
            [state_b.position_x_km, state_b.position_y_km, state_b.position_z_km])))
        speed = float(np.linalg.norm(np.subtract(
            [state_a.velocity_x_km_s, state_a.velocity_y_km_s, state_a.velocity_z_km_s],
            [state_b.velocity_x_km_s, state_b.velocity_y_km_s, state_b.velocity_z_km_s])))
        verified.append({
            "sampling_interval_seconds": row["sampling_interval_seconds"],
            "norad_id_1": row["norad_id_1"], "norad_id_2": row["norad_id_2"],
            "tca_utc": row["refined_tca_utc"],
            "saved_miss_distance_km": row["refined_miss_distance_km"],
            "independent_miss_distance_km": distance,
            "miss_distance_abs_error_km": abs(distance - row["refined_miss_distance_km"]),
            "saved_relative_speed_km_s": row["refined_relative_speed_km_s"],
            "independent_relative_speed_km_s": speed,
            "relative_speed_abs_error_km_s": abs(speed - row["refined_relative_speed_km_s"]),
            "sgp4_error_codes": f"{state_a.sgp4_error_code}/{state_b.sgp4_error_code}",
        })
    return verified


def run(config_path: Path = ROOT / "config/collision_prototype_ten_objects.json") -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "config/collision_prototype_ten_object_selection.json").read_text(encoding="utf-8"))
    base = ROOT / config["storage"]["raw_tle_dir"]
    metadata_dir = ROOT / config["storage"]["metadata_dir"]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(metadata_dir.glob("*.json"))]
    required = config["limits"]["required_object_count"]
    if len(records) != required or any(record.get("validation_status") != "valid" for record in records):
        raise RuntimeError("B3 propagation gate closed: exactly ten valid metadata records are required")
    ids = [int(record["norad_id"]) for record in records]
    if sorted(ids) != sorted({int(item["norad_id"]) for item in selection["objects"]}) or len(set(ids)) != required:
        raise RuntimeError("B3 metadata does not match the ten-object selection")
    start, end = _utc(config["propagation"]["start_utc"]), _utc(config["propagation"]["end_utc"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-phase-b3"
    output = ROOT / config["storage"]["results_dir"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    interval_metrics, all_global, all_local = [], [], []
    for interval in config["propagation"]["sampling_intervals_seconds"]:
        metrics, global_rows, local_rows = _run_interval(records, start, end, int(interval), output, float(config["propagation"]["refinement_tolerance_seconds"]))
        interval_metrics.append(metrics)
        all_global.extend(global_rows)
        all_local.extend(local_rows)
    reference = [row for row in all_global if int(row["sampling_interval_seconds"]) == config["propagation"]["reference_interval_seconds"]]
    _write_csv(output / "pairwise_global_minima.csv", reference)
    _write_csv(output / "pairwise_global_minima_all_intervals.csv", all_global)
    _write_csv(output / "all_refined_local_minima.csv", all_local)
    _write_csv(output / "sampling_sensitivity.csv", interval_metrics)
    _write_csv(output / "object_metadata.csv", records)
    _write_csv(output / "independent_verification.csv", _verify(reference, {int(r["norad_id"]): r for r in records}))
    _write_parquet(output / "pairwise_global_minima.parquet", reference)
    _write_parquet(output / "all_refined_local_minima.parquet", all_local)
    (output / "performance_metrics.json").write_text(json.dumps(interval_metrics, indent=2) + "\n", encoding="utf-8")
    from importlib.metadata import version
    summary = {
        "run_id": run_id, "selection_path": str(ROOT / "config/collision_prototype_ten_object_selection.json"),
        "config_path": str(config_path), "object_count": len(records), "pair_count": len(reference),
        "propagation_start_utc": _iso(start), "propagation_end_utc": _iso(end),
        "sampling_intervals_seconds": config["propagation"]["sampling_intervals_seconds"],
        "tle_raw_sha256": {
            str(r["norad_id"]): hashlib.sha256(
                (base / f"{int(r['norad_id'])}.tle").read_bytes()
            ).hexdigest()
            for r in records
        },
        "software": {
            "python": os.sys.version,
            "sgp4": version("sgp4"),
            "scipy": version("scipy"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "pyarrow": version("pyarrow"),
        },
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["outputs"] = sorted(path.name for path in output.iterdir())
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    validation = {"run_id": run_id, "all_pairs_present": len(reference) == 45, "all_tcas_inside_interval": all(start <= _utc(r["refined_tca_utc"]) <= end for r in reference), "independent_verification_rows": len(reference)}
    (output / "validation_summary.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(run())
