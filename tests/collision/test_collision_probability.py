import unittest
from pathlib import Path

import numpy as np

from src.collision.collision_probability import (
    CollisionProbabilityInputError,
    CollisionProbabilityUnavailable,
    calculate_collision_probability,
    validate_collision_probability_inputs,
)


ROOT = Path(__file__).resolve().parents[2]


class CollisionProbabilityBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = {
            "timestamp_utc": "2026-11-01T16:36:47Z",
            "position_x_km": 1.0,
            "position_y_km": 2.0,
            "position_z_km": 3.0,
            "velocity_x_km_s": 1.0,
            "velocity_y_km_s": 2.0,
            "velocity_z_km_s": 3.0,
            "coordinate_frame": "TEME",
        }
        cls.covariance = np.eye(6).tolist()

    def valid_kwargs(self):
        return {
            "covariance_1": self.covariance,
            "covariance_2": self.covariance,
            "hard_body_radius_1_km": 0.01,
            "hard_body_radius_2_km": 0.02,
            "covariance_units": "km,km,km,km/s,km/s,km/s",
        }

    def test_missing_covariance_is_rejected(self):
        kwargs = self.valid_kwargs()
        kwargs["covariance_1"] = None
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)

    def test_invalid_covariance_is_rejected(self):
        kwargs = self.valid_kwargs()
        kwargs["covariance_1"] = [[1.0, 2.0], [2.0, 1.0]]
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)

    def test_non_psd_covariance_is_rejected(self):
        kwargs = self.valid_kwargs()
        kwargs["covariance_1"] = np.diag([1, 1, 1, 1, 1, -1]).tolist()
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)

    def test_invalid_radius_units_and_values_are_rejected(self):
        kwargs = self.valid_kwargs()
        kwargs["hard_body_radius_1_km"] = 0
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)
        kwargs = self.valid_kwargs()
        kwargs["hard_body_radius_units"] = "m"
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)

    def test_invalid_frame_units_and_nonfinite_state_are_rejected(self):
        bad_state = {**self.state, "coordinate_frame": "ITRF"}
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(bad_state, self.state, **self.valid_kwargs())
        bad_state = {**self.state, "position_x_km": float("nan")}
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(bad_state, self.state, **self.valid_kwargs())
        kwargs = self.valid_kwargs()
        kwargs["covariance_units"] = "BSTAR"
        with self.assertRaises(CollisionProbabilityInputError):
            validate_collision_probability_inputs(self.state, self.state, **kwargs)

    def test_complete_inputs_still_do_not_create_pc(self):
        with self.assertRaises(CollisionProbabilityUnavailable):
            calculate_collision_probability(self.state, self.state, **self.valid_kwargs())


if __name__ == "__main__":
    unittest.main()
