"""Safety boundary for collision-probability inputs.

The current SpaceGuard artifacts contain deterministic SGP4 states and
geometric miss distances, but not the uncertainty and physical-size inputs
needed for a defensible collision probability.  This module validates the
future input contract and deliberately refuses to produce a Pc value.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


STATE_UNITS = "km,km,km,km/s,km/s,km/s"
SUPPORTED_FRAME = "TEME"


class CollisionProbabilityInputError(ValueError):
    """Raised when an input is absent, malformed, or scientifically invalid."""


class CollisionProbabilityUnavailable(RuntimeError):
    """Raised because validated project inputs do not yet support Pc."""


@dataclass(frozen=True)
class ValidatedCollisionProbabilityInputs:
    """Validated inputs retained for a future, explicitly selected Pc method."""

    state_1: Mapping[str, object]
    state_2: Mapping[str, object]
    covariance_1: np.ndarray
    covariance_2: np.ndarray
    hard_body_radius_1_km: float
    hard_body_radius_2_km: float
    coordinate_frame: str
    time_system: str


def _finite_state(state: Mapping[str, object], name: str) -> None:
    required = (
        "position_x_km",
        "position_y_km",
        "position_z_km",
        "velocity_x_km_s",
        "velocity_y_km_s",
        "velocity_z_km_s",
    )
    missing = [key for key in required if key not in state]
    if missing:
        raise CollisionProbabilityInputError(f"{name} is missing state fields: {', '.join(missing)}")
    values = np.asarray([state[key] for key in required], dtype=float)
    if not np.all(np.isfinite(values)):
        raise CollisionProbabilityInputError(f"{name} contains non-finite state values")
    if state.get("coordinate_frame") != SUPPORTED_FRAME:
        raise CollisionProbabilityInputError(
            f"{name} coordinate frame must be {SUPPORTED_FRAME}"
        )


def _covariance(value: Sequence[Sequence[float]] | None, name: str) -> np.ndarray:
    if value is None:
        raise CollisionProbabilityInputError(f"{name} covariance is required; Pc cannot be inferred")
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (6, 6):
        raise CollisionProbabilityInputError(f"{name} covariance must have shape (6, 6)")
    if not np.all(np.isfinite(matrix)):
        raise CollisionProbabilityInputError(f"{name} covariance contains non-finite values")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise CollisionProbabilityInputError(f"{name} covariance must be symmetric")
    if float(np.min(np.linalg.eigvalsh(matrix))) < -1e-10:
        raise CollisionProbabilityInputError(f"{name} covariance must be positive semidefinite")
    return matrix


def validate_collision_probability_inputs(
    state_1: Mapping[str, object],
    state_2: Mapping[str, object],
    covariance_1: Sequence[Sequence[float]] | None,
    covariance_2: Sequence[Sequence[float]] | None,
    hard_body_radius_1_km: float | None,
    hard_body_radius_2_km: float | None,
    *,
    covariance_units: str | None = None,
    hard_body_radius_units: str = "km",
    time_system: str = "UTC",
) -> ValidatedCollisionProbabilityInputs:
    """Validate a future Pc input contract without calculating probability."""
    _finite_state(state_1, "state_1")
    _finite_state(state_2, "state_2")
    if state_1.get("coordinate_frame") != state_2.get("coordinate_frame"):
        raise CollisionProbabilityInputError("Both states must use the same coordinate frame")
    if state_1.get("timestamp_utc") != state_2.get("timestamp_utc"):
        raise CollisionProbabilityInputError("Both states must have the same encounter timestamp")
    if time_system != "UTC":
        raise CollisionProbabilityInputError("Only explicitly UTC-tagged encounter times are supported")
    if covariance_units != STATE_UNITS:
        raise CollisionProbabilityInputError(
            f"Covariance units must be explicitly declared as {STATE_UNITS!r}"
        )
    if hard_body_radius_units != "km":
        raise CollisionProbabilityInputError("Hard-body radii must be supplied in km")
    covariance_1_array = _covariance(covariance_1, "state_1")
    covariance_2_array = _covariance(covariance_2, "state_2")
    radii = (hard_body_radius_1_km, hard_body_radius_2_km)
    if any(radius is None for radius in radii):
        raise CollisionProbabilityInputError("Both hard-body radii are required; Pc cannot be inferred")
    if any(not np.isfinite(float(radius)) or float(radius) <= 0 for radius in radii):
        raise CollisionProbabilityInputError("Hard-body radii must be finite and greater than zero")
    return ValidatedCollisionProbabilityInputs(
        state_1=state_1,
        state_2=state_2,
        covariance_1=covariance_1_array,
        covariance_2=covariance_2_array,
        hard_body_radius_1_km=float(hard_body_radius_1_km),
        hard_body_radius_2_km=float(hard_body_radius_2_km),
        coordinate_frame=SUPPORTED_FRAME,
        time_system=time_system,
    )


def calculate_collision_probability(*args: Any, **kwargs: Any) -> float:
    """Refuse Pc until project data and a documented method are available."""
    validate_collision_probability_inputs(*args, **kwargs)
    raise CollisionProbabilityUnavailable(
        "Pc is blocked: SpaceGuard has no validated covariance/radius dataset "
        "and no selected encounter-plane probability method"
    )
