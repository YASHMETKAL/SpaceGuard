import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.collision.tle_data_manager import _checksum_valid, _parse_response, validate_tle_lines

ROOT = Path(__file__).resolve().parents[2]


class TleDataManagerTests(unittest.TestCase):
    def test_checksum_rejects_malformed_line(self):
        self.assertFalse(_checksum_valid("1 not a TLE"))

    def test_response_requires_exactly_two_lines(self):
        with self.assertRaises(ValueError):
            _parse_response("no TLE here\n", 25544)

    def test_norad_mismatch_is_rejected_without_rewriting(self):
        line1 = "1 25544U 98067A   24100.50000000  .00010000  00000-0  20000-3 0  9999"
        line2 = "2 25544  51.6400 100.0000 0005000  10.0000  20.0000 15.50000000123456"
        record = validate_tle_lines(1, line1, line2, retrieved_at_utc=datetime.now(timezone.utc))
        self.assertEqual(record.validation_status, "invalid")
        self.assertIn("NORAD ID", " ".join(record.validation_errors))
        self.assertEqual(record.line1, line1)

    def test_source_url_and_status_are_provenance_fields(self):
        record = validate_tle_lines(
            25544,
            "bad",
            "bad",
            source_url="https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE",
        )
        self.assertEqual(record.source_url, "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE")
        self.assertEqual(record.validation_status, "invalid")

    def test_valid_cached_celestrak_record_parses_without_reconstruction(self):
        source = json.loads((ROOT / "Dataset/collision_prototype/metadata/25544.json").read_text())
        record = validate_tle_lines(
            source["norad_id"], source["line1"], source["line2"],
            source_url=source["source_url"], raw_response_sha256=source["raw_response_sha256"],
        )
        self.assertEqual(record.validation_status, "valid")
        self.assertEqual(record.tle_epoch_utc, source["tle_epoch_utc"])

    def test_checksum_failure_is_reported(self):
        source = json.loads((ROOT / "Dataset/collision_prototype/metadata/25544.json").read_text())
        bad_line = source["line1"][:-1] + str((int(source["line1"][-1]) + 1) % 10)
        record = validate_tle_lines(source["norad_id"], bad_line, source["line2"])
        self.assertEqual(record.validation_status, "invalid")
        self.assertIn("checksum", " ".join(record.validation_errors))

    def test_stale_warning_is_configurable(self):
        source = json.loads((ROOT / "Dataset/collision_prototype/metadata/25544.json").read_text())
        record = validate_tle_lines(
            source["norad_id"], source["line1"], source["line2"],
            stale_warning_age_days=0,
        )
        self.assertIsNotNone(record.stale_warning)


if __name__ == "__main__":
    unittest.main()
