"""Synthetic-only recall check for Phase 10 blocking bins.

The exhaustive pair enumeration in this module is deliberately limited to a
small hand-built fixture. It never reads the cleaned dataset or writes pairs.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from similarity_pilot import add_block_columns  # validated shared Spark bin logic
from similarity_preflight import THRESHOLDS, create_spark_session


def _period(motion: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 40
        return (Decimal("1440") / Decimal(str(motion))).quantize(
            Decimal("0.000000000000001"), rounding=ROUND_HALF_UP
        )


def _circ(a: float, b: float) -> Decimal:
    delta = abs(Decimal(str(a)) - Decimal(str(b))) % Decimal("360")
    return min(delta, Decimal("360") - delta)


def _epoch_micros(value: datetime) -> int:
    origin = datetime(1970, 1, 1)
    delta = value - origin
    return ((delta.days * 86400 + delta.seconds) * 1_000_000) + delta.microseconds


def _passes_exact(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["norad_id"] == b["norad_id"]:
        return False
    tol = THRESHOLDS
    with localcontext() as ctx:
        ctx.prec = 40
        dec = lambda x: Decimal(str(x)).quantize(Decimal("0.000000000000001"), rounding=ROUND_HALF_UP)
        if abs(_epoch_micros(a["epoch"]) - _epoch_micros(b["epoch"])) > int(tol["epoch_window_days"] * 86_400_000_000):
            return False
        if abs(dec(a["mean_motion"]) - dec(b["mean_motion"])) > dec(tol["mean_motion_difference_revolutions_per_day"]):
            return False
        if abs(_period(a["mean_motion"]) - _period(b["mean_motion"])) > dec(tol["period_difference_minutes"]):
            return False
        for feature, threshold in (
            ("inclination", tol["inclination_difference_degrees"]),
            ("eccentricity", tol["eccentricity_difference"]),
        ):
            if abs(dec(a[feature]) - dec(b[feature])) > dec(threshold):
                return False
        for feature, threshold in (
            ("raan", tol["raan_circular_difference_degrees"]),
            ("arg_perigee", tol["arg_perigee_circular_difference_degrees"]),
            ("mean_anomaly", tol["mean_anomaly_circular_difference_degrees"]),
        ):
            if _circ(a[feature], b[feature]) > dec(threshold):
                return False
    return True


def _keys_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if abs(int(a["epoch_day"]) - int(b["epoch_day"])) > 1:
        return False
    for name in ("mean_motion_block", "inclination_block", "eccentricity_block"):
        if abs(int(a[name]) - int(b[name])) > 1:
            return False
    for feature, bins in (("raan_block", 72), ("arg_perigee_block", 72), ("mean_anomaly_block", 36)):
        delta = abs(int(a[feature]) - int(b[feature]))
        if min(delta, bins - delta) > 1:
            return False
    return True


def build_fixtures() -> tuple[list[dict[str, Any]], list[str]]:
    """Construct boundary, repeated, dense and sparse cases."""
    rows: list[dict[str, Any]] = []
    case_names: list[str] = []
    base_time = datetime(2025, 6, 10, 12, 0, 0)
    n_joint = (-0.05 + math.sqrt(720.0025)) / 2.0  # Δn=.05 and Δperiod=.40 together

    def add_case(name: str, delta: dict[str, Any] | None = None, *, same_norad: bool = False, dense: int = 2) -> None:
        idx = len(case_names)
        case_names.append(name)
        common = {
            "epoch": base_time,
            "mean_motion": 13.0,
            "inclination": 10.0 + idx * 3.0,
            "eccentricity": 0.1,
            "raan": 100.0,
            "arg_perigee": 120.0,
            "mean_anomaly": 150.0,
            "altitude_km": 500.0,
        }
        left, right = dict(common), dict(common)
        for key, value in (delta or {}).items():
            right[key] = value(left[key]) if callable(value) else value
        norad_a = 90_000 + idx * 10
        norad_b = norad_a if same_norad else norad_a + 1
        for j in range(dense):
            record = dict(left, norad_id=norad_a, observation_id=f"fixture-{idx}-left-{j}")
            rows.append(record)
        for j in range(dense):
            record = dict(right, norad_id=norad_b, observation_id=f"fixture-{idx}-right-{j}")
            rows.append(record)

    add_case("all_equal_equal_epoch")
    add_case("epoch_exact_one_day", {"epoch": base_time + timedelta(days=1)})
    add_case("epoch_just_over_one_day", {"epoch": base_time + timedelta(days=1, microseconds=1)})
    add_case("mean_motion_and_period_joint_exact", {"mean_motion": n_joint})
    add_case("mean_motion_just_below", {"mean_motion": n_joint - 1e-8})
    add_case("mean_motion_just_above", {"mean_motion": n_joint + 1e-8})
    add_case("period_just_below", {"mean_motion": n_joint + 1e-7})
    add_case("period_just_above", {"mean_motion": n_joint - 1e-7})
    add_case("inclination_just_below", {"inclination": lambda x: x + 2.0 - 1e-8})
    add_case("inclination_exact", {"inclination": lambda x: x + 2.0})
    add_case("inclination_just_above", {"inclination": lambda x: x + 2.0 + 1e-8})
    add_case("eccentricity_just_below", {"eccentricity": 0.1 + 0.02 - 1e-10})
    add_case("eccentricity_exact", {"eccentricity": 0.12})
    add_case("eccentricity_just_above", {"eccentricity": 0.1 + 0.02 + 1e-8})
    add_case("raan_wrap_exact", {"raan": 105.0})
    add_case("raan_0_360_wrap", {"raan": 95.0})
    add_case("arg_perigee_exact", {"arg_perigee": 125.0})
    add_case("arg_perigee_just_over", {"arg_perigee": 125.0 + 1e-8})
    add_case("mean_anomaly_exact", {"mean_anomaly": 160.0})
    add_case("mean_anomaly_just_over", {"mean_anomaly": 160.0 + 1e-8})
    add_case("all_angles_359_to_zero", {"raan": 4.0, "arg_perigee": 4.0, "mean_anomaly": 8.0})
    add_case("same_norad_same_epoch_exclusion", same_norad=True)
    add_case("dense_group", dense=5)
    add_case("sparse_group")
    add_case("midnight_transition", {"epoch": datetime(2025, 6, 11, 0, 0, 0)})

    # Move selected angular cases to the circular seam after case construction.
    for row in rows:
        if row["observation_id"].startswith("fixture-15-"):
            row["raan"] = 359.9 if "left" in row["observation_id"] else 4.9
        if row["observation_id"].startswith("fixture-20-"):
            row["raan"] = 359.9 if "left" in row["observation_id"] else 0.1
            row["arg_perigee"] = 359.9 if "left" in row["observation_id"] else 0.1
            row["mean_anomaly"] = 359.9 if "left" in row["observation_id"] else 0.1
    return rows, case_names


def run_validation() -> dict[str, Any]:
    rows, case_names = build_fixtures()
    spark = create_spark_session()
    spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
    spark.sparkContext.setLogLevel("ERROR")
    try:
        schema = ["norad_id", "epoch", "inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion", "altitude_km", "observation_id"]
        frame = spark.createDataFrame([[row[k] for k in schema] for row in rows], schema=schema)
        selected = add_block_columns(frame).select(
            "observation_id", "norad_id", "epoch", "mean_motion", "inclination", "eccentricity",
            "raan", "arg_perigee", "mean_anomaly", "epoch_day", "mean_motion_block",
            "inclination_block", "eccentricity_block", "raan_block", "arg_perigee_block", "mean_anomaly_block",
        )
        binned_rows = selected.collect()
        by_id = {r["observation_id"]: r.asDict() for r in binned_rows}
        blocked_ids: set[tuple[str, str]] = set()
        reference_ids: set[tuple[str, str]] = set()
        compatible_group_observation_comparisons = 0
        for i, left in enumerate(rows):
            for right in rows[i + 1:]:
                pair_id = tuple(sorted((left["observation_id"], right["observation_id"])))
                exact = _passes_exact(left, right)
                if exact:
                    reference_ids.add(pair_id)
                if _keys_compatible(by_id[left["observation_id"]], by_id[right["observation_id"]]):
                    compatible_group_observation_comparisons += 1
                    if exact:
                        blocked_ids.add(pair_id)
        missing = sorted(reference_ids - blocked_ids)
        unexpected = sorted(blocked_ids - reference_ids)
        if missing or unexpected or not reference_ids:
            raise RuntimeError(f"Synthetic recall mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        return {
            "status": "PASS",
            "fixture_observation_count": len(rows),
            "fixture_case_count": len(case_names),
            "fixture_cases": case_names,
            "unblocked_reference_comparisons": len(rows) * (len(rows) - 1) // 2,
            "block_compatible_fixture_comparisons": compatible_group_observation_comparisons,
            "unblocked_exact_pair_count": len(reference_ids),
            "blocked_exact_pair_count": len(blocked_ids),
            "missing_pair_ids": 0,
            "unexpected_pair_ids": 0,
            "binning_reused_from": "similarity_pilot.add_block_columns / similarity_preflight.THRESHOLDS",
            "comparison_semantics": "Small-fixture exhaustive Python reference; Spark-generated approved block bins; same-NORAD excluded; altitude secondary only.",
            "full_year_guarantee": False,
        }
    finally:
        spark.stop()


if __name__ == "__main__":
    print(json.dumps(run_validation(), indent=2))
