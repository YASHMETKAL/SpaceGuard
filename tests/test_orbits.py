import numpy as np
import pandas as pd
import unittest

from dashboard.orbits import EARTH_RADIUS_KM, EARTH_TEXTURE_PATH, orbit_coordinates, orbital_figure, semi_major_axis_km


class OrbitGeometryTests(unittest.TestCase):
    def test_circular_equatorial_orbit_has_constant_radius(self):
        coordinates, axis = orbit_coordinates(15.0, 0.0, 0.0, 0.0, 0.0)
        radii = np.linalg.norm(coordinates, axis=0)
        self.assertTrue(np.allclose(radii, axis, rtol=1e-10))
        self.assertGreater(axis, EARTH_RADIUS_KM)

    def test_rotation_preserves_orbital_radius(self):
        coordinates, axis = orbit_coordinates(12.0, 0.1, 63.4, 210.0, 45.0)
        self.assertTrue(np.isclose(np.linalg.norm(coordinates[:, 0]), axis * (1 - 0.1), rtol=1e-10))
        self.assertGreater(np.max(np.abs(coordinates[2])), 0)

    def test_invalid_mean_motion_is_rejected(self):
        with self.assertRaises(ValueError):
            semi_major_axis_km(0)

    def test_invalid_eccentricity_is_rejected(self):
        with self.assertRaises(ValueError):
            orbit_coordinates(12.0, 1.0, 0, 0, 0)

    def test_figure_contains_earth_and_orbit_traces(self):
        frame = pd.DataFrame([{
            "norad_id": 25544,
            "mean_motion": 15.5,
            "eccentricity": 0.001,
            "inclination": 51.6,
            "raan": 120.0,
            "arg_perigee": 45.0,
        }])
        figure = orbital_figure(frame)
        self.assertGreaterEqual(sum(trace.type == "surface" for trace in figure.data), 1)
        self.assertGreaterEqual(sum(trace.type == "scatter3d" for trace in figure.data), 1)
        self.assertEqual(figure.layout.scene.aspectmode, "cube")

    def test_earth_texture_is_local_and_mapped_to_surface(self):
        self.assertTrue(EARTH_TEXTURE_PATH.is_file())
        figure = orbital_figure(pd.DataFrame())
        earth = next(trace for trace in figure.data if trace.name == "Earth surface")
        self.assertEqual(earth.surfacecolor.shape, (48, 96))
        self.assertEqual(earth.cmax, 255)


if __name__ == "__main__":
    unittest.main()
