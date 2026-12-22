import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.collision.close_approach import (
    _local_minimum_indices,
    analyze_pair,
    relative_position,
    relative_speed_km_s,
    relative_velocity,
    separation_km,
)
from src.collision.sgp4_propagator import datetime_to_julian, propagate_record
from src.collision.sgp4_propagator import PropagationState


ROOT = Path(__file__).resolve().parents[2]


class PropagationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((ROOT / "Dataset/collision_prototype/metadata/25544.json").read_text())

    def test_julian_conversion_is_split_and_utc_aware(self):
        jd, fraction = datetime_to_julian(datetime(2026, 11, 1, tzinfo=timezone.utc))
        self.assertTrue(np.isfinite(jd + fraction))

    def test_sgp4_returns_teme_km_and_km_per_second(self):
        timestamp = datetime.fromisoformat(self.record["retrieved_at_utc"].replace("Z", "+00:00"))
        state = propagate_record(self.record, [timestamp])[0]
        self.assertEqual(state.coordinate_frame, "TEME")
        self.assertEqual(state.sgp4_error_code, 0)
        self.assertGreater(np.linalg.norm([state.position_x_km, state.position_y_km, state.position_z_km]), 6000)
        self.assertGreater(np.linalg.norm([state.velocity_x_km_s, state.velocity_y_km_s, state.velocity_z_km_s]), 0)

    def test_relative_state_units_and_values(self):
        p1, p2 = np.array([1.0, 2.0, 3.0]), np.array([.5, 1.0, 1.5])
        v1, v2 = np.array([2.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(relative_position(p1, p2), [.5, 1, 1.5])
        np.testing.assert_allclose(relative_velocity(v1, v2), [1, 0, 0])
        self.assertAlmostEqual(separation_km(p1, p2), np.sqrt(3.5))
        self.assertAlmostEqual(relative_speed_km_s(v1, v2), 1.0)

    def test_multiple_and_boundary_minima_are_detected(self):
        indices = _local_minimum_indices(np.array([1.0, 2.0, 0.5, 2.0, 1.0]))
        self.assertEqual(indices, [0, 2, 4])

    def test_nonfinite_objective_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            _local_minimum_indices(np.array([1.0, np.nan, 2.0]))

    def test_same_norad_pair_is_rejected(self):
        timestamp = datetime.fromisoformat(self.record["retrieved_at_utc"].replace("Z", "+00:00"))
        with self.assertRaises(ValueError):
            analyze_pair(self.record, self.record, [timestamp, timestamp + timedelta(seconds=60)])

    def test_refinement_failure_is_reported_without_silent_success(self):
        timestamp = datetime.fromisoformat(self.record["retrieved_at_utc"].replace("Z", "+00:00"))
        times = [timestamp + timedelta(seconds=60 * index) for index in range(5)]
        with patch("src.collision.close_approach._local_minimum_indices", return_value=[1]), patch(
            "src.collision.close_approach.minimize_scalar",
            return_value=type("FailedOptimization", (), {"success": False, "x": 60.0, "message": "test failure"})(),
        ):
            result = analyze_pair(self.record, {**self.record, "norad_id": 33591}, times)
        self.assertEqual(result.refinement_status, "failed")
        self.assertEqual(result.refinement_failed_count, 1)

    def test_sgp4_error_during_refinement_is_reported(self):
        timestamp = datetime.fromisoformat(self.record["retrieved_at_utc"].replace("Z", "+00:00"))
        times = [timestamp + timedelta(seconds=60 * index) for index in range(5)]
        calls = [0]

        def fake_propagation(*args, **kwargs):
            calls[0] += 1
            error = 6 if calls[0] > 10 else 0
            return PropagationState(
                norad_id=args[1], timestamp_utc=timestamp.isoformat().replace("+00:00", "Z"),
                tle_epoch_utc=self.record["tle_epoch_utc"],
                position_x_km=7000.0, position_y_km=0.0, position_z_km=0.0,
                velocity_x_km_s=0.0, velocity_y_km_s=7.0, velocity_z_km_s=0.0,
                coordinate_frame="TEME", sgp4_error_code=error, source_tle_checksum="test",
            )

        with patch("src.collision.close_approach.propagate_at", side_effect=fake_propagation):
            result = analyze_pair(self.record, {**self.record, "norad_id": 33591}, times)
        self.assertEqual(result.refinement_status, "failed")
        self.assertEqual(result.propagation_status, "refinement_error")
        self.assertIsNotNone(result.error)


if __name__ == "__main__":
    unittest.main()
