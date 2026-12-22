import json
import unittest
from itertools import combinations
from pathlib import Path

from src.collision.refinement_validation import _match_rows
from src.collision.ten_object_expansion import _pairs


ROOT = Path(__file__).resolve().parents[2]


class PhaseB3ConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config/collision_prototype_ten_objects.json").read_text())
        cls.selection = json.loads((ROOT / "config/collision_prototype_ten_object_selection.json").read_text())

    def test_exactly_ten_unique_objects_and_expected_intervals(self):
        ids = [item["norad_id"] for item in self.selection["objects"]]
        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(self.config["propagation"]["sampling_intervals_seconds"], [120, 60, 30])
        self.assertEqual(self.config["propagation"]["default_horizon_hours"], 72)

    def test_pair_generation_is_deterministic_and_has_45_pairs(self):
        records = [{"norad_id": value} for value in reversed([item["norad_id"] for item in self.selection["objects"]])]
        first = [(a["norad_id"], b["norad_id"]) for a, b in _pairs(records)]
        second = [(a["norad_id"], b["norad_id"]) for a, b in _pairs(records)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 45)
        self.assertEqual(first, sorted(first))
        self.assertEqual(first, [(a, b) for a, b in combinations(sorted(value["norad_id"] for value in records), 2)])

    def test_cross_sampling_match_is_pair_specific_and_deterministic(self):
        rows = [
            {"sampling_interval_seconds": 30, "status": "refined", "norad_id_1": 1, "norad_id_2": 2, "tca_utc": "2026-01-01T00:00:00Z", "miss_distance_km": 10},
            {"sampling_interval_seconds": 60, "status": "refined", "norad_id_1": 1, "norad_id_2": 2, "tca_utc": "2026-01-01T00:00:30Z", "miss_distance_km": 11},
            {"sampling_interval_seconds": 60, "status": "refined", "norad_id_1": 3, "norad_id_2": 4, "tca_utc": "2026-01-01T00:00:30Z", "miss_distance_km": 1},
        ]
        matches = _match_rows(rows)
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["matched"])
        self.assertEqual(matches[0]["norad_id_1"], 1)
        self.assertEqual(matches[0]["norad_id_2"], 2)


if __name__ == "__main__":
    unittest.main()
