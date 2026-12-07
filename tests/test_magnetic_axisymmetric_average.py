import unittest

import numpy as np

from magnetic_system import _magnet_field_axisymmetric


class AxisymmetricMagnetAverageTests(unittest.TestCase):
    def test_equally_spaced_alternating_eight_magnets_cancel_m0_average(self):
        r = np.array([0.005, 0.020, 0.034])
        z = np.array([0.050, 0.200, 0.400, 0.550])
        R, Z = np.meshgrid(r, z, indexing="ij")
        magnets = {
            "count": 8,
            "length_m": 0.608,
            "cross_section_m": 0.018,
            "center_radius_m": 0.045,
            "z_center_m": 0.304,
            "azimuths_deg": [0, 45, 90, 135, 180, 225, 270, 315],
            "polarities": [1, -1, 1, -1, 1, -1, 1, -1],
            "magnetization_direction": "radial",
            "remanence_T": 1.2,
            "segments": 4,
            "axisymmetric_average_samples": 8,
        }
        br, bz = _magnet_field_axisymmetric(R, Z, magnets, 0.608)
        self.assertLess(float(np.max(np.abs(br))), 1e-10)
        self.assertLess(float(np.max(np.abs(bz))), 1e-10)


if __name__ == "__main__":
    unittest.main()
