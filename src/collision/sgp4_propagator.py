"""Bounded SGP4 propagation with explicit TEME units and error status."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Iterable

from sgp4.api import Satrec, jday


@dataclass(frozen=True)
class PropagationState:
    norad_id: int
    timestamp_utc: str
    tle_epoch_utc: str
    position_x_km: float | None
    position_y_km: float | None
    position_z_km: float | None
    velocity_x_km_s: float | None
    velocity_y_km_s: float | None
    velocity_z_km_s: float | None
    coordinate_frame: str
    sgp4_error_code: int
    source_tle_checksum: str


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Propagation timestamps must be timezone-aware UTC values")
    return value.astimezone(timezone.utc)


def datetime_to_julian(value: datetime) -> tuple[float, float]:
    """Convert an aware UTC datetime to the split Julian date used by sgp4."""
    value = _utc(value)
    return jday(
        value.year, value.month, value.day, value.hour, value.minute,
        value.second + value.microsecond / 1_000_000,
    )


def propagate_at(
    satrec: Satrec,
    norad_id: int,
    tle_epoch_utc: str,
    timestamp: datetime,
    source_tle_checksum: str,
) -> PropagationState:
    """Propagate one original TLE at one UTC timestamp in TEME."""
    timestamp = _utc(timestamp)
    jd, fr = datetime_to_julian(timestamp)
    error, position, velocity = satrec.sgp4(jd, fr)
    values = (*position, *velocity) if error == 0 else (None,) * 6
    return PropagationState(
        norad_id=norad_id,
        timestamp_utc=timestamp.isoformat().replace("+00:00", "Z"),
        tle_epoch_utc=tle_epoch_utc,
        position_x_km=values[0],
        position_y_km=values[1],
        position_z_km=values[2],
        velocity_x_km_s=values[3],
        velocity_y_km_s=values[4],
        velocity_z_km_s=values[5],
        coordinate_frame="TEME",
        sgp4_error_code=int(error),
        source_tle_checksum=source_tle_checksum,
    )


def propagate_record(record: dict, timestamps: Iterable[datetime]) -> list[PropagationState]:
    """Propagate a validated metadata record at requested common timestamps."""
    if record.get("validation_status") != "valid":
        raise ValueError(f"NORAD {record.get('norad_id')} does not have a valid TLE")
    satrec = Satrec.twoline2rv(record["line1"], record["line2"])
    checksum = record.get("raw_response_sha256")
    if not checksum:
        raise ValueError("Validated record is missing raw response provenance")
    return [
        propagate_at(
            satrec, int(record["norad_id"]), record["tle_epoch_utc"], timestamp, checksum
        )
        for timestamp in timestamps
    ]


def state_dicts(states: Iterable[PropagationState]) -> list[dict]:
    return [asdict(state) for state in states]
