"""Generate a bounded, machine-readable Phase D feasibility report."""
from __future__ import annotations

import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil

from .collision_probability import STATE_UNITS

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "Dataset" / "collision_prototype" / "results"


def _files_and_schema(path: Path) -> dict[str, object]:
    frame = pd.read_parquet(path, engine="pyarrow")
    return {"path": str(path.relative_to(ROOT)), "rows": len(frame), "columns": list(frame.columns)}


def build_report() -> dict[str, object]:
    result_dirs = sorted(path for path in RESULTS_DIR.iterdir() if path.is_dir())
    b1_b2 = result_dirs[:3]
    b3 = [path for path in result_dirs if "phase-b3" in path.name and "phase-b3.1" not in path.name]
    b31 = [path for path in result_dirs if "phase-b3.1" in path.name]
    propagation = next((path / "propagation_states.parquet" for path in b1_b2 if (path / "propagation_states.parquet").exists()), None)
    close_approach = next((path / "close_approaches.parquet" for path in b1_b2 if (path / "close_approaches.parquet").exists()), None)
    b3_minima = next((path / "pairwise_global_minima.parquet" for path in b3 if (path / "pairwise_global_minima.parquet").exists()), None)
    b31_summary = next(
        (path / "validation_summary.json" for path in reversed(b31) if (path / "validation_summary.json").exists()),
        None,
    )
    metadata = sorted((ROOT / "Dataset/collision_prototype/b3_tle/metadata").glob("*.json"))
    metadata_keys = set(json.loads(metadata[0].read_text(encoding="utf-8")).keys()) if metadata else set()
    files = [item for item in (propagation, close_approach, b3_minima) if item is not None]
    b31_validation = json.loads(b31_summary.read_text(encoding="utf-8")) if b31_summary else {}
    return {
        "decision": "BLOCKED",
        "phase": "D",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": "Saved bounded artifacts only; no downloads and no full-year processing",
        "historical_artifacts": {
            "b1_b2_result_directories": [path.name for path in b1_b2],
            "b3_result_directories": [path.name for path in b3],
            "b3_1_result_directories": [path.name for path in b31],
            "b3_1_validation_summary": str(b31_summary.relative_to(ROOT)) if b31_summary else None,
            "b3_1_validation": b31_validation,
        },
        "available_scientific_inputs": {
            "states_at_saved_samples": bool(propagation),
            "state_units": STATE_UNITS,
            "coordinate_frame": "TEME",
            "time_system": "UTC",
            "relative_geometry_and_miss_distance": bool(close_approach or b3_minima),
            "relative_velocity": bool(propagation or b3_minima),
            "tle_provenance": bool(metadata),
        },
        "missing_scientific_inputs": [
            "Validated 6x6 covariance for each object at the encounter timestamp",
            "Covariance provenance, units, coordinate frame, time system, and transformation rules",
            "Trustworthy hard-body radius or physical dimensions for each object",
            "Selected and independently validated encounter-plane Pc method",
        ],
        "metadata_fields_found": sorted(metadata_keys),
        "inspected_parquet_schemas": [_files_and_schema(path) for path in files],
        "safety_boundary": {
            "module": "src/collision/collision_probability.py",
            "behavior": "Reject missing or invalid inputs; never return a Pc value",
        },
        "limitations": [
            "TLE/SGP4 model error is not a covariance.",
            "Geometric miss distance is not collision probability.",
            "The bounded prototype is not operational conjunction screening.",
        ],
        "software": {"python": platform.python_version(), "pandas": pd.__version__},
    }


def write_report(output_root: Path = RESULTS_DIR) -> Path:
    started = time.perf_counter()
    output = output_root / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-phase-d-feasibility-"
        + uuid.uuid4().hex[:8]
    )
    output.mkdir(parents=True, exist_ok=False)
    report = build_report()
    report["runtime_seconds"] = time.perf_counter() - started
    report["peak_rss_bytes"] = psutil.Process().memory_info().rss
    path = output / "phase_d_feasibility_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_report())
