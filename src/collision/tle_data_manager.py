"""Controlled CelesTrak TLE retrieval and validation for the prototype gate.

This module intentionally stops at validated, provenance-preserved TLE input.
It does not reconstruct TLEs from SpaceGuard's derived orbital fields and does
not perform propagation.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "Dataset" / "collision_prototype" / "raw_tle"
METADATA_DIR = ROOT / "Dataset" / "collision_prototype" / "metadata"
REPORT_DIR = ROOT / "docs" / "collision_extension"
REPORT_PATH = REPORT_DIR / "CELESTRAK_DATA_VALIDATION.md"
NORAD_PATTERN = re.compile(r"^[12] \d{5}")


@dataclass(frozen=True)
class TleRecord:
    norad_id: int
    label: str
    line1: str | None
    line2: str | None
    tle_epoch_utc: str | None
    retrieved_at_utc: str
    source_name: str
    source_url: str
    raw_response_sha256: str | None
    validation_status: str
    validation_errors: tuple[str, ...]
    stale_warning: str | None
    cache_used: bool


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _checksum_valid(line: str) -> bool:
    if len(line) < 69 or not line[68].isdigit():
        return False
    total = sum(int(char) if char.isdigit() else 1 if char == "-" else 0 for char in line[:68])
    return total % 10 == int(line[68])


def _extract_tle_epoch(satrec: Satrec) -> str:
    year = 2000 + satrec.epochyr if satrec.epochyr < 57 else 1900 + satrec.epochyr
    epoch = datetime(year, 1, 1, tzinfo=timezone.utc)
    return _iso(epoch + timedelta(days=float(satrec.epochdays) - 1))


def validate_tle_lines(
    norad_id: int,
    line1: str,
    line2: str,
    *,
    label: str = "",
    retrieved_at_utc: datetime | None = None,
    source_name: str = "CelesTrak GP data service",
    source_url: str = "",
    raw_response_sha256: str | None = None,
    stale_warning_age_days: int | None = None,
) -> TleRecord:
    """Validate original TLE lines without normalizing or rewriting them."""
    errors: list[str] = []
    line1, line2 = line1.rstrip("\r\n"), line2.rstrip("\r\n")
    if not NORAD_PATTERN.match(line1):
        errors.append("line 1 does not start with the required identifier and five-digit catalog field")
    if not NORAD_PATTERN.match(line2):
        errors.append("line 2 does not start with the required identifier and five-digit catalog field")
    if len(line1) != 69 or len(line2) != 69:
        errors.append("TLE lines must each contain exactly 69 characters")
    if len(line1) >= 7 and line1[2:7].strip().isdigit() and int(line1[2:7]) != norad_id:
        errors.append("line 1 NORAD ID does not match requested catalog number")
    if len(line2) >= 7 and line2[2:7].strip().isdigit() and int(line2[2:7]) != norad_id:
        errors.append("line 2 NORAD ID does not match requested catalog number")
    if len(line1) >= 69 and not _checksum_valid(line1):
        errors.append("line 1 checksum is invalid")
    if len(line2) >= 69 and not _checksum_valid(line2):
        errors.append("line 2 checksum is invalid")
    epoch: str | None = None
    if not errors:
        try:
            satrec = Satrec.twoline2rv(line1, line2)
            epoch = _extract_tle_epoch(satrec)
        except Exception as exc:
            errors.append(f"sgp4 Satrec construction failed: {type(exc).__name__}: {exc}")
    stale_warning = None
    if epoch and stale_warning_age_days is not None:
        age_days = (_utc_now() - datetime.fromisoformat(epoch.replace("Z", "+00:00"))).total_seconds() / 86400
        if age_days > stale_warning_age_days:
            stale_warning = f"TLE epoch is {age_days:.1f} days old at validation time; policy warning threshold is {stale_warning_age_days} days"
    return TleRecord(
        norad_id=norad_id,
        label=label,
        line1=line1 if line1 else None,
        line2=line2 if line2 else None,
        tle_epoch_utc=epoch,
        retrieved_at_utc=_iso(retrieved_at_utc or _utc_now()),
        source_name=source_name,
        source_url=source_url,
        raw_response_sha256=raw_response_sha256,
        validation_status="valid" if not errors else "invalid",
        validation_errors=tuple(errors),
        stale_warning=stale_warning,
        cache_used=False,
    )


def _source_url(base_url: str, norad_id: int, output_format: str) -> str:
    return f"{base_url}?{urlencode({'CATNR': norad_id, 'FORMAT': output_format})}"


def _parse_response(body: str, norad_id: int) -> tuple[str, str]:
    lines = [line.rstrip("\r\n") for line in body.splitlines() if line.strip()]
    tle_lines = [line for line in lines if line.startswith(("1 ", "2 "))]
    if len(tle_lines) != 2:
        raise ValueError(f"expected exactly two TLE lines for NORAD {norad_id}, received {len(tle_lines)}")
    if not tle_lines[0].startswith("1 ") or not tle_lines[1].startswith("2 "):
        raise ValueError("TLE response lines are not in line 1 then line 2 order")
    return tle_lines[0], tle_lines[1]


def _fetch(url: str, config: dict[str, Any]) -> str:
    request = Request(url, headers={"User-Agent": config["user_agent"], "Accept": "text/plain"})
    with urlopen(request, timeout=max(config["connect_timeout_seconds"], config["read_timeout_seconds"])) as response:
        return response.read().decode("utf-8")


def _write_json(path: Path, record: TleRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")


def fetch_and_validate(
    selection_path: Path = ROOT / "config" / "collision_prototype_objects.json",
    config_path: Path = ROOT / "config" / "collision_prototype.json",
    *,
    raw_dir: Path = RAW_DIR,
    metadata_dir: Path = METADATA_DIR,
    report_path: Path = REPORT_PATH,
) -> list[TleRecord]:
    """Fetch configured catalog numbers and write isolated raw/metadata artifacts."""
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    objects = selection.get("objects", [])
    limits = config["limits"]
    if not limits["minimum_valid_objects"] <= len(objects) <= limits["maximum_selected_objects"]:
        raise ValueError("Configured object count must be between the prototype limits")
    retrieval = config["retrieval"]
    source = config["source"]
    results: list[TleRecord] = []
    for item in objects:
        norad_id, label = int(item["norad_id"]), str(item.get("label", f"NORAD-{item['norad_id']}"))
        url = _source_url(source["base_url"], norad_id, source["format"])
        retrieved = _utc_now()
        raw_path = raw_dir / f"{norad_id}.tle"
        cached = raw_path.is_file()
        errors: list[str] = []
        body: str | None = None
        for attempt in range(1, retrieval["max_attempts"] + 1):
            try:
                body = _fetch(url, retrieval)
                break
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
                if attempt < retrieval["max_attempts"]:
                    time.sleep(retrieval["backoff_seconds"] * (2 ** (attempt - 1)))
        digest: str | None = None
        if body is not None:
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            try:
                line1, line2 = _parse_response(body, norad_id)
                record = validate_tle_lines(
                    norad_id, line1, line2, label=label, retrieved_at_utc=retrieved,
                    source_name=source["name"], source_url=url, raw_response_sha256=digest,
                    stale_warning_age_days=config["freshness"]["warning_age_days_at_retrieval"],
                )
                if record.validation_status == "valid":
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(f"{line1}\n{line2}\n", encoding="ascii")
            except ValueError as exc:
                record = TleRecord(norad_id, label, None, None, None, _iso(retrieved), source["name"], url, digest, "invalid", tuple(errors + [str(exc)]), None, False)
        else:
            record = TleRecord(norad_id, label, None, None, None, _iso(retrieved), source["name"], url, None, "unavailable", tuple(errors), None, cached)
        if cached and record.validation_status != "valid":
            record = TleRecord(**{**asdict(record), "cache_used": True})
        _write_json(metadata_dir / f"{norad_id}.json", record)
        results.append(record)
    _write_report(results, config, report_path)
    return results


def _write_report(records: list[TleRecord], config: dict[str, Any], report_path: Path = REPORT_PATH) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    valid = sum(record.validation_status == "valid" for record in records)
    lines = [
        "# CelesTrak TLE Data Validation",
        "",
        "This report is generated by `src/collision/tle_data_manager.py`. It is an input-validation gate only; it does not propagate or predict collisions.",
        "",
        f"- Valid records: **{valid}/{len(records)}**",
        f"- Minimum required before propagation: **{config['limits']['minimum_valid_objects']}**",
        f"- Propagation gate: **{'OPEN' if valid >= config['limits']['minimum_valid_objects'] else 'CLOSED'}**",
        "",
        "| NORAD | Status | TLE epoch (UTC) | Retrieved (UTC) | Warnings/errors |",
        "|---:|---|---|---|---|",
    ]
    for record in records:
        details = "; ".join(record.validation_errors) or (record.stale_warning or "")
        lines.append(f"| {record.norad_id} | {record.validation_status} | {record.tle_epoch_utc or ''} | {record.retrieved_at_utc} | {details.replace('|', '/')} |")
    lines += [
        "",
        "## Scientific gate",
        "",
        "Propagation is not run unless at least five configured objects have valid, provenance-preserved TLE line pairs. The existing SpaceGuard orbital-element Parquet is never used to reconstruct TLE lines.",
        "",
        "The approved source is the official CelesTrak GP service using `gp.php?CATNR=<NORAD>&FORMAT=TLE`. Network, HTTP, malformed-response, checksum, NORAD-consistency, and SGP4-construction failures remain explicit.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    records = fetch_and_validate()
    print(json.dumps({"valid_records": sum(r.validation_status == "valid" for r in records), "records": [asdict(r) for r in records]}, indent=2))
