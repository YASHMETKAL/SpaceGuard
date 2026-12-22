"""Small-artifact loaders and bounded streaming access to the Phase 5 pilot."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]


def artifact_path(relative_path: str, root: Path = ROOT) -> Path:
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required SpaceGuard artifact is missing: {path}")
    return path


def load_json(relative_path: str, root: Path = ROOT) -> dict[str, Any]:
    path = artifact_path(relative_path, root)
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_small_csv(relative_path: str, root: Path = ROOT) -> pd.DataFrame:
    """Load a known compact summary CSV, never the cleaned Parquet or large pilot CSV."""
    path = artifact_path(relative_path, root)
    if path.stat().st_size > 25 * 1024 * 1024:
        raise ValueError(f"Refusing to load a large CSV into memory: {path}")
    return pd.read_csv(path)


def load_orbital_object_summary(root: Path = ROOT) -> pd.DataFrame:
    """Load the compact one-row-per-object orbital summary."""
    frame = load_small_csv("visualizations/orbital_analysis/object_level_statistics.csv", root)
    frame["norad_id"] = pd.to_numeric(frame["norad_id"], errors="coerce").astype("Int64")
    return frame.dropna(subset=["norad_id"]).copy()


def load_selected_orbital_elements(norad_ids: list[int], root: Path = ROOT) -> pd.DataFrame:
    """Read only selected object rows from the cleaned Parquet dataset.

    The dashboard never materializes the full observation dataset. Arrow's
    predicate filter limits the read to the selected NORAD IDs and the
    orbital-element columns needed for geometry.
    """
    if not norad_ids:
        return pd.DataFrame()
    parquet_path = root / "Dataset/processed/cleaned_tle"
    if not parquet_path.is_dir():
        raise FileNotFoundError(f"Cleaned Parquet directory is missing: {parquet_path}")
    dataset = ds.dataset(parquet_path, format="parquet")
    columns = ["norad_id", "epoch", "inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion"]
    table = dataset.to_table(
        columns=columns,
        filter=ds.field("norad_id").isin([int(value) for value in norad_ids]),
    )
    frame = table.to_pandas()
    if frame.empty:
        return frame
    frame["epoch"] = pd.to_datetime(frame["epoch"], errors="coerce")
    frame = frame.sort_values("epoch").drop_duplicates("norad_id", keep="last")
    return frame.reset_index(drop=True)


def _candidate_pair_exists(norad_a: int, norad_b: int | None, pair_path: Path) -> bool:
    wanted = None if norad_b is None else tuple(sorted((norad_a, norad_b)))
    with pair_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            a, b = int(row["norad_id_a"]), int(row["norad_id_b"])
            if wanted is not None:
                if (a, b) == wanted:
                    return True
            elif norad_a in (a, b):
                return True
    return False


def stream_pilot_matches(
    norad_a: int,
    norad_b: int | None,
    limit: int = 500,
    root: Path = ROOT,
) -> tuple[int, list[dict[str, str]], bool]:
    """Search the existing pilot CSV in one pass without loading it into memory.

    Returns exact matching-row count, at most ``limit`` rows, and whether the
    large candidate file was scanned. A small unique-pair file can prove that
    a requested pair has no pilot records without scanning the 896 MB detail.
    """
    if not 1 <= limit <= 2_000:
        raise ValueError("Display limit must be between 1 and 2,000 rows")
    pair_path = artifact_path("visualizations/similarity_analysis/unique_object_pair_candidates.csv", root)
    if not _candidate_pair_exists(norad_a, norad_b, pair_path):
        return 0, [], False

    detail_path = artifact_path("visualizations/similarity_analysis/observation_pair_candidates.csv", root)
    count = 0
    matches: list[dict[str, str]] = []
    selected = (
        "norad_id_left", "norad_id_right", "epoch_left", "epoch_right",
        "epoch_separation_seconds", "mean_motion_difference_rev_day",
        "period_difference_minutes", "inclination_difference_degrees",
        "eccentricity_difference", "raan_circular_difference_degrees",
        "arg_perigee_circular_difference_degrees", "mean_anomaly_circular_difference_degrees",
        "altitude_difference_km", "is_negative_altitude_left", "is_negative_altitude_right",
        "is_extreme_altitude_left", "is_extreme_altitude_right",
    )
    with detail_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = set(selected).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Pilot detail CSV is missing columns: {sorted(missing)}")
        for row in reader:
            left, right = int(row["norad_id_left"]), int(row["norad_id_right"])
            if norad_a not in (left, right):
                continue
            if norad_b is not None and norad_b not in (left, right):
                continue
            count += 1
            if len(matches) < limit:
                matches.append({column: row[column] for column in selected})
    return count, matches, True
