"""Geometric close-approach calculations for bounded SGP4 pilots."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec

from .sgp4_propagator import datetime_to_julian, propagate_at


@dataclass(frozen=True)
class CloseApproachResult:
    norad_id_1: int
    norad_id_2: int
    tle_checksum_1: str
    tle_checksum_2: str
    propagation_start_utc: str
    propagation_end_utc: str
    coarse_tca_utc: str
    coarse_minimum_separation_km: float
    coarse_relative_speed_km_s: float
    detected_local_minima: int
    boundary_minima_detected: int
    refined_local_minima_count: int
    refinement_failed_count: int
    refined_tca_utc: str | None
    refined_miss_distance_km: float | None
    refined_relative_speed_km_s: float | None
    refinement_method: str
    refinement_tolerance_seconds: float
    refinement_status: str
    propagation_status: str
    error: str | None


def relative_position(position_1: np.ndarray, position_2: np.ndarray) -> np.ndarray:
    return np.asarray(position_1, dtype=float) - np.asarray(position_2, dtype=float)


def relative_velocity(velocity_1: np.ndarray, velocity_2: np.ndarray) -> np.ndarray:
    return np.asarray(velocity_1, dtype=float) - np.asarray(velocity_2, dtype=float)


def separation_km(position_1: np.ndarray, position_2: np.ndarray) -> float:
    return float(np.linalg.norm(relative_position(position_1, position_2)))


def relative_speed_km_s(velocity_1: np.ndarray, velocity_2: np.ndarray) -> float:
    return float(np.linalg.norm(relative_velocity(velocity_1, velocity_2)))


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _local_minimum_indices(values: np.ndarray) -> list[int]:
    if len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Separation samples must be finite and non-empty")
    if len(values) == 1:
        return [0]
    result = []
    if values[0] <= values[1]:
        result.append(0)
    result.extend(
        i for i in range(1, len(values) - 1)
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]
    )
    if values[-1] <= values[-2]:
        result.append(len(values) - 1)
    global_index = int(np.nanargmin(values))
    return sorted(set(result + [global_index]))


def analyze_pair(
    record_1: dict,
    record_2: dict,
    timestamps: list[datetime],
    *,
    refinement_tolerance_seconds: float = 0.01,
    local_minima_output: list[dict] | None = None,
) -> CloseApproachResult:
    """Find the sampled minimum and refine local minima using bounded SGP4 calls."""
    id_1, id_2 = int(record_1["norad_id"]), int(record_2["norad_id"])
    if id_1 == id_2:
        raise ValueError("Same-NORAD pairs are excluded")
    if len(timestamps) < 2:
        raise ValueError("At least two common timestamps are required")
    if any(timestamp.tzinfo is None for timestamp in timestamps):
        raise ValueError("All timestamps must be timezone-aware")
    sat_1, sat_2 = Satrec.twoline2rv(record_1["line1"], record_1["line2"]), Satrec.twoline2rv(record_2["line1"], record_2["line2"])
    states_1 = [propagate_at(sat_1, id_1, record_1["tle_epoch_utc"], t, record_1["raw_response_sha256"]) for t in timestamps]
    states_2 = [propagate_at(sat_2, id_2, record_2["tle_epoch_utc"], t, record_2["raw_response_sha256"]) for t in timestamps]
    if any(s.sgp4_error_code or t.sgp4_error_code for s, t in zip(states_1, states_2)):
        return CloseApproachResult(
            id_1, id_2, record_1["raw_response_sha256"], record_2["raw_response_sha256"],
            _iso(timestamps[0]), _iso(timestamps[-1]), _iso(timestamps[0]),
            float("nan"), float("nan"), 0, 0, 0, 0, None, None, None,
            "scipy.optimize.minimize_scalar(method='bounded')",
            refinement_tolerance_seconds, "not_run", "sgp4_error",
            "One or more coarse propagation evaluations returned a non-zero SGP4 error code",
        )
    positions_1 = np.array([[s.position_x_km, s.position_y_km, s.position_z_km] for s in states_1])
    positions_2 = np.array([[s.position_x_km, s.position_y_km, s.position_z_km] for s in states_2])
    velocities_1 = np.array([[s.velocity_x_km_s, s.velocity_y_km_s, s.velocity_z_km_s] for s in states_1])
    velocities_2 = np.array([[s.velocity_x_km_s, s.velocity_y_km_s, s.velocity_z_km_s] for s in states_2])
    distances = np.linalg.norm(positions_1 - positions_2, axis=1)
    speeds = np.linalg.norm(velocities_1 - velocities_2, axis=1)
    coarse_index = int(np.argmin(distances))
    coarse_step = (timestamps[1] - timestamps[0]).total_seconds()
    best: tuple[float, float, datetime] | None = None
    refined_count = 0
    failed_count = 0

    def evaluate(seconds: float) -> tuple[float, float]:
        evaluation_count[0] += 1
        timestamp = timestamps[0] + timedelta(seconds=float(seconds))
        a = propagate_at(sat_1, id_1, record_1["tle_epoch_utc"], timestamp, record_1["raw_response_sha256"])
        b = propagate_at(sat_2, id_2, record_2["tle_epoch_utc"], timestamp, record_2["raw_response_sha256"])
        if a.sgp4_error_code or b.sgp4_error_code:
            raise RuntimeError(f"SGP4 error during refinement: {a.sgp4_error_code}/{b.sgp4_error_code}")
        p1 = np.array([a.position_x_km, a.position_y_km, a.position_z_km])
        p2 = np.array([b.position_x_km, b.position_y_km, b.position_z_km])
        v1 = np.array([a.velocity_x_km_s, a.velocity_y_km_s, a.velocity_z_km_s])
        v2 = np.array([b.velocity_x_km_s, b.velocity_y_km_s, b.velocity_z_km_s])
        return separation_km(p1, p2), relative_speed_km_s(v1, v2)

    minima = _local_minimum_indices(distances)
    errors: list[str] = []
    evaluation_count = [0]
    try:
        for index in minima:
            left = max(0.0, index * coarse_step - coarse_step)
            right = min((len(timestamps) - 1) * coarse_step, index * coarse_step + coarse_step)
            sampled_distance = float(distances[index])
            bracket_diagnostics = {
                "bracket_start_utc": _iso(timestamps[0] + timedelta(seconds=left)),
                "bracket_end_utc": _iso(timestamps[0] + timedelta(seconds=right)),
                "initial_sampled_distance_km": sampled_distance,
                "optimizer_success": None,
                "optimizer_message": None,
                "optimizer_nfev": None,
                "final_candidate_tca_utc": None,
                "final_candidate_miss_distance_km": None,
                "nearby_evaluation_distances_km": [],
                "sgp4_error_codes": "0/0",
            }
            try:
                if left > right:
                    raise ValueError("invalid refinement bracket: left endpoint exceeds right endpoint")
                left_value, left_speed = evaluate(left)
                right_value, right_speed = evaluate(right)
                if left == right or (index == 0 and left_value <= right_value) or (index == len(timestamps) - 1 and right_value <= left_value):
                    refined_count += 1
                    candidate = (
                        (left_value, left_speed, timestamps[0] + timedelta(seconds=left))
                        if left_value <= right_value
                        else (right_value, right_speed, timestamps[0] + timedelta(seconds=right))
                    )
                    bracket_diagnostics["optimizer_success"] = True
                    bracket_diagnostics["optimizer_message"] = "one-sided boundary or degenerate bracket"
                else:
                    probe_seconds = np.linspace(left, right, 9)
                    probe_values = [evaluate(float(value))[0] for value in probe_seconds]
                    probe_minimum = int(np.argmin(probe_values))
                    probe_bracket_left = float(probe_seconds[max(0, probe_minimum - 1)])
                    probe_bracket_right = float(probe_seconds[min(len(probe_seconds) - 1, probe_minimum + 1)])
                    optimized = minimize_scalar(
                        lambda value: evaluate(value)[0],
                        bounds=(probe_bracket_left, probe_bracket_right),
                        method="bounded",
                        options={"xatol": refinement_tolerance_seconds},
                    )
                    bracket_diagnostics["optimizer_success"] = bool(optimized.success)
                    bracket_diagnostics["optimizer_message"] = str(optimized.message)
                    bracket_diagnostics["optimizer_nfev"] = int(getattr(optimized, "nfev", 0))
                    if not optimized.success or not np.isfinite(optimized.x):
                        raise RuntimeError(f"bounded refinement did not converge: {optimized.message}")
                    distance, speed = evaluate(float(optimized.x))
                    nearby = [
                        evaluate(float(value))[0]
                        for value in (
                            max(left, float(optimized.x) - refinement_tolerance_seconds),
                            min(right, float(optimized.x) + refinement_tolerance_seconds),
                        )
                    ]
                    bracket_diagnostics["nearby_evaluation_distances_km"] = [
                        *[float(value) for value in nearby],
                        *[float(value) for value in probe_values],
                    ]
                    if not np.isfinite(distance) or not np.all(np.isfinite(bracket_diagnostics["nearby_evaluation_distances_km"])):
                        raise RuntimeError("non-finite objective value during refinement")
                    if distance <= min(probe_values) + 1e-7:
                        candidate = (distance, speed, timestamps[0] + timedelta(seconds=float(optimized.x)))
                    else:
                        best_probe = int(np.argmin(probe_values))
                        probe_time = float(probe_seconds[best_probe])
                        probe_distance, probe_speed = evaluate(probe_time)
                        candidate = (probe_distance, probe_speed, timestamps[0] + timedelta(seconds=probe_time))
                        bracket_diagnostics["optimizer_message"] += "; selected best finite sub-bracket probe"
                    refined_count += 1
                bracket_diagnostics["final_candidate_tca_utc"] = _iso(candidate[2])
                bracket_diagnostics["final_candidate_miss_distance_km"] = float(candidate[0])
                bracket_diagnostics["function_evaluations"] = evaluation_count[0]
                if local_minima_output is not None:
                    local_minima_output.append({
                        "norad_id_1": id_1,
                        "norad_id_2": id_2,
                        "sample_index": index,
                        "boundary": index in (0, len(timestamps) - 1),
                        "tca_utc": _iso(candidate[2]),
                        "miss_distance_km": candidate[0],
                        "relative_speed_km_s": candidate[1],
                        "status": "refined",
                        **bracket_diagnostics,
                    })
                if best is None or candidate[0] < best[0]:
                    best = candidate
            except (RuntimeError, ValueError) as exc:
                failed_count += 1
                errors.append(f"sample_index={index}: {exc}")
                bracket_diagnostics["function_evaluations"] = evaluation_count[0]
                if "SGP4 error during refinement:" in str(exc):
                    bracket_diagnostics["sgp4_error_codes"] = str(exc).split(":", 1)[1].strip()
                if local_minima_output is not None:
                    local_minima_output.append({
                        "norad_id_1": id_1,
                        "norad_id_2": id_2,
                        "sample_index": index,
                        "boundary": index in (0, len(timestamps) - 1),
                        "tca_utc": None,
                        "miss_distance_km": None,
                        "relative_speed_km_s": None,
                        "status": "failed",
                        "error": str(exc),
                        **bracket_diagnostics,
                    })
        if best is None:
            raise RuntimeError("no local minimum could be refined")
        boundary_count = int(0 in minima) + int((len(timestamps) - 1) in minima)
        return CloseApproachResult(
            id_1, id_2, record_1["raw_response_sha256"], record_2["raw_response_sha256"],
            _iso(timestamps[0]), _iso(timestamps[-1]), _iso(timestamps[coarse_index]),
            float(distances[coarse_index]), float(speeds[coarse_index]), len(minima),
            boundary_count, refined_count, failed_count, _iso(best[2]), best[0], best[1],
            "scipy.optimize.minimize_scalar(method='bounded')",
            refinement_tolerance_seconds,
            "converged" if not errors else "partial",
            "ok" if not errors else "refinement_error",
            "; ".join(errors) if errors else None,
        )
    except (RuntimeError, ValueError) as exc:
        failed_count = len(minima) - refined_count
        return CloseApproachResult(
            id_1, id_2, record_1["raw_response_sha256"], record_2["raw_response_sha256"],
            _iso(timestamps[0]), _iso(timestamps[-1]), _iso(timestamps[coarse_index]),
            float(distances[coarse_index]), float(speeds[coarse_index]), len(minima),
            int(0 in minima) + int((len(timestamps) - 1) in minima),
            refined_count, failed_count, None, None, None,
            "scipy.optimize.minimize_scalar(method='bounded')",
            refinement_tolerance_seconds, "failed", "refinement_error", str(exc),
        )


def result_dict(result: CloseApproachResult) -> dict:
    return asdict(result)
