"""Reproducible Phase B2 sampling and independent numerical validation.

The runner uses the already captured five-object metadata and a fixed UTC
window. It never refreshes TLEs and never changes earlier result directories.
"""
from __future__ import annotations

import json
import platform
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sgp4.api import Satrec

from .close_approach import analyze_pair, result_dict
from .sgp4_propagator import datetime_to_julian
from .tle_data_manager import ROOT

WINDOW_START = datetime.fromisoformat("2026-11-01T16:14:58.679459+00:00")
WINDOW_END = WINDOW_START + timedelta(hours=24)
INTERVALS = (120, 60, 30)


def timestamps(step_seconds: int) -> list[datetime]:
    count = int((WINDOW_END - WINDOW_START).total_seconds() // step_seconds)
    return [WINDOW_START + timedelta(seconds=step_seconds * index) for index in range(count + 1)]


def records() -> list[dict]:
    selection = json.loads((ROOT / "config/collision_prototype_objects.json").read_text())
    return [
        json.loads((ROOT / "Dataset/collision_prototype/metadata" / f"{item['norad_id']}.json").read_text())
        for item in selection["objects"]
    ]


def direct_verify(record_1: dict, record_2: dict, result: dict) -> dict:
    """Recalculate the saved TCA state without close_approach helpers."""
    tca = datetime.fromisoformat(result["refined_tca_utc"].replace("Z", "+00:00"))
    sat_1 = Satrec.twoline2rv(record_1["line1"], record_1["line2"])
    sat_2 = Satrec.twoline2rv(record_2["line1"], record_2["line2"])
    jd, fraction = datetime_to_julian(tca)
    error_1, position_1, velocity_1 = sat_1.sgp4(jd, fraction)
    error_2, position_2, velocity_2 = sat_2.sgp4(jd, fraction)
    if error_1 or error_2:
        raise RuntimeError(f"independent verification SGP4 error: {error_1}/{error_2}")
    relative_position = np.asarray(position_1) - np.asarray(position_2)
    relative_velocity = np.asarray(velocity_1) - np.asarray(velocity_2)
    distance = float(np.sqrt(np.sum(relative_position * relative_position)))
    speed = float(np.sqrt(np.sum(relative_velocity * relative_velocity)))
    return {
        "distance_abs_error_km": abs(distance - result["refined_miss_distance_km"]),
        "speed_abs_error_km_s": abs(speed - result["refined_relative_speed_km_s"]),
        "independent_tca_inside_window": WINDOW_START <= tca <= WINDOW_END,
        "independent_error_codes": [error_1, error_2],
    }


def run() -> Path:
    all_records = records()
    pairs = [(all_records[i], all_records[j]) for i in range(len(all_records)) for j in range(i + 1, len(all_records))]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-phase-b2-" + uuid.uuid4().hex[:8]
    output = ROOT / "Dataset/collision_prototype/results" / run_id
    output.mkdir(parents=True, exist_ok=False)
    sensitivity_rows: list[dict] = []
    verification_rows: list[dict] = []
    for interval in INTERVALS:
        started = time.perf_counter()
        rss_before = psutil.Process().memory_info().rss
        results = [result_dict(analyze_pair(a, b, timestamps(interval))) for a, b in pairs]
        runtime = time.perf_counter() - started
        rss_after = psutil.Process().memory_info().rss
        for result in results:
            sensitivity_rows.append({
                "sampling_interval_seconds": interval,
                "norad_id_1": result["norad_id_1"],
                "norad_id_2": result["norad_id_2"],
                "detected_local_minima": result["detected_local_minima"],
                "boundary_minima_detected": result["boundary_minima_detected"],
                "refined_local_minima_count": result["refined_local_minima_count"],
                "refinement_failed_count": result["refinement_failed_count"],
                "refined_tca_utc": result["refined_tca_utc"],
                "refined_miss_distance_km": result["refined_miss_distance_km"],
                "refined_relative_speed_km_s": result["refined_relative_speed_km_s"],
                "refinement_status": result["refinement_status"],
                "runtime_seconds": runtime,
                "rss_delta_bytes": max(0, rss_after - rss_before),
            })
            if interval == 30:
                record_1 = next(item for item in all_records if item["norad_id"] == result["norad_id_1"])
                record_2 = next(item for item in all_records if item["norad_id"] == result["norad_id_2"])
                verification = direct_verify(record_1, record_2, result)
                verification_rows.append({**result, **verification})
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(output / "sampling_sensitivity.csv", index=False)
    verification = pd.DataFrame(verification_rows)
    verification.to_csv(output / "independent_verification_30s.csv", index=False)
    summary = {
        "run_id": run_id,
        "fixed_tle_metadata": "Dataset/collision_prototype/metadata/*.json",
        "object_ids": [item["norad_id"] for item in all_records],
        "window_start_utc": WINDOW_START.isoformat().replace("+00:00", "Z"),
        "window_end_utc": WINDOW_END.isoformat().replace("+00:00", "Z"),
        "sampling_intervals_seconds": list(INTERVALS),
        "pair_count": len(pairs),
        "reference_interval_seconds": 30,
        "independent_verification": {
            "max_distance_abs_error_km": float(verification["distance_abs_error_km"].max()),
            "max_speed_abs_error_km_s": float(verification["speed_abs_error_km_s"].max()),
            "all_tca_inside_window": bool(verification["independent_tca_inside_window"].all()),
            "all_sgp4_error_codes_zero": bool((verification["independent_error_codes"].map(str) == "[0, 0]").all()),
        },
        "software_versions": {
            "python": platform.python_version(),
            "sgp4": version("sgp4"),
            "scipy": version("scipy"),
            "numpy": version("numpy"),
        },
        "scientific_note": "30-second sampling is the bounded comparison reference, not mathematical ground truth; all results remain TLE/SGP4 model estimates.",
    }
    (output / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return output


if __name__ == "__main__":
    print(run())
