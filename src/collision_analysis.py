"""Run the bounded SGP4 geometric close-approach prototype.

This entry point deliberately excludes collision probability, covariance, and
hard-body-radius calculations.
"""
from __future__ import annotations

import json
import os
import platform
import time
import uuid
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import psutil

from collision.close_approach import analyze_pair, result_dict
from collision.sgp4_propagator import propagate_record, state_dicts
from collision.tle_data_manager import ROOT, fetch_and_validate


def _timestamps(start: datetime, end: datetime, step_seconds: int) -> list[datetime]:
    if step_seconds <= 0 or end <= start:
        raise ValueError("Propagation interval must be positive")
    count = int((end - start).total_seconds() // step_seconds)
    return [start + timedelta(seconds=step_seconds * i) for i in range(count + 1)]


def main() -> int:
    started = time.perf_counter()
    records = fetch_and_validate()
    valid = [record for record in records if record.validation_status == "valid"]
    config = json.loads((ROOT / "config/collision_prototype.json").read_text(encoding="utf-8"))
    minimum = config["limits"]["minimum_valid_objects"]
    if len(valid) < minimum:
        print(f"Propagation gate closed: {len(valid)}/{minimum} valid TLE records")
        return 2
    retrieval_times = [datetime.fromisoformat(record.retrieved_at_utc.replace("Z", "+00:00")) for record in valid]
    start = max(retrieval_times).astimezone(timezone.utc)
    horizon_hours = config["propagation"]["default_horizon_hours"]
    max_hours = config["propagation"]["maximum_horizon_hours"]
    if not 0 < horizon_hours <= max_hours:
        raise ValueError("Configured horizon exceeds the prototype maximum")
    timestamps = _timestamps(start, start + timedelta(hours=horizon_hours), config["propagation"]["sampling_interval_seconds"])
    pairs = [(valid[i], valid[j]) for i in range(len(valid)) for j in range(i + 1, len(valid))]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "Dataset/collision_prototype/results" / run_id
    output.mkdir(parents=True, exist_ok=False)
    propagation_states = []
    for record in valid:
        propagation_states.extend(state_dicts(propagate_record(record.__dict__, timestamps)))
    results = [result_dict(analyze_pair(a.__dict__, b.__dict__, timestamps)) for a, b in pairs]
    pd.DataFrame(propagation_states).to_parquet(output / "propagation_states.parquet", index=False)
    pd.DataFrame(results).to_parquet(output / "close_approaches.parquet", index=False)
    tle_epochs = [datetime.fromisoformat(record.tle_epoch_utc.replace("Z", "+00:00")) for record in valid]
    age_at_start_days = [(timestamps[0] - epoch).total_seconds() / 86400 for epoch in tle_epochs]
    age_at_end_days = [(timestamps[-1] - epoch).total_seconds() / 86400 for epoch in tle_epochs]
    summary = {
        "run_id": run_id,
        "prototype_name": "Bounded SGP4-Based Geometric Close-Approach Analysis Prototype",
        "selected_objects": [record.norad_id for record in valid],
        "valid_tle_records": len(valid),
        "object_pairs": len(pairs),
        "propagation_start_utc": timestamps[0].isoformat().replace("+00:00", "Z"),
        "propagation_end_utc": timestamps[-1].isoformat().replace("+00:00", "Z"),
        "sampling_interval_seconds": config["propagation"]["sampling_interval_seconds"],
        "refinement_method": "scipy.optimize.minimize_scalar(method='bounded')",
        "refinement_tolerance_seconds": 0.01,
        "configuration_path": "config/collision_prototype.json",
        "object_selection_path": "config/collision_prototype_objects.json",
        "output_directory": str(output.relative_to(ROOT)),
        "tle_provenance": [
            {
                "norad_id": record.norad_id,
                "tle_epoch_utc": record.tle_epoch_utc,
                "retrieved_at_utc": record.retrieved_at_utc,
                "source_url": record.source_url,
                "raw_response_sha256": record.raw_response_sha256,
            }
            for record in valid
        ],
        "software_versions": {
            "python": platform.python_version(),
            "sgp4": version("sgp4"),
            "scipy": version("scipy"),
            "numpy": version("numpy"),
        },
        "propagation_evaluations": len(valid) * len(timestamps),
        "pair_formula": "n(n-1)/2",
        "coarse_sample_count_per_pair": len(timestamps),
        "refined_results": sum(result["refinement_status"] == "converged" for result in results),
        "detected_local_minima": sum(result["detected_local_minima"] for result in results),
        "tle_age_at_propagation_start_days": {"minimum": min(age_at_start_days), "maximum": max(age_at_start_days)},
        "tle_age_at_propagation_end_days": {"minimum": min(age_at_end_days), "maximum": max(age_at_end_days)},
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_bytes": psutil.Process(os.getpid()).memory_info().rss,
        "collision_probability": "unavailable — required covariance and hard-body-radius data is missing",
        "scientific_limitations": "Geometric close-approach screening identifies potentially close orbital encounters within the selected object set and propagation horizon. It does not establish collision probability or guarantee complete conjunction detection.",
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
