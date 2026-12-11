import unittest
from types import SimpleNamespace

import numpy as np

from wave_analysis import _wave_fit_window_bounds


class WaveFitWindowDirectionTests(unittest.TestCase):
    def setUp(self):
        dz = 0.608 / 800
        self.solver = SimpleNamespace(
            dz=dz,
            L=0.608,
            z=(np.arange(800) + 0.5) * dz,
            cfg={
                "antenna": {"z_position": 0.502, "length": 0.1},
                "grid": {"pml_z": 30},
            },
        )

    def test_left_side_window_is_available_for_right_end_antenna(self):
        lo, hi, side = _wave_fit_window_bounds(
            self.solver, {"kz_fit_side": "left"}
        )
        self.assertEqual(side, "left")
        self.assertAlmostEqual(lo, 0.0380, places=8)
        self.assertAlmostEqual(hi, 0.4868, places=8)
        self.assertLess(lo, hi)

    def test_right_side_window_is_rejected_when_antenna_is_at_right_end(self):
        with self.assertRaisesRegex(ValueError, "right side"):
            _wave_fit_window_bounds(
                self.solver, {"kz_fit_side": "right"}
            )

    def test_explicit_left_window_must_remain_outside_absorbers(self):
        lo, hi, side = _wave_fit_window_bounds(
            self.solver,
            {
                "kz_fit_side": "left",
                "kz_fit_z_min_m": 0.04,
                "kz_fit_z_max_m": 0.48,
            },
        )
        self.assertEqual(side, "left")
        self.assertAlmostEqual(lo, 0.04)
        self.assertAlmostEqual(hi, 0.48)

    def test_invalid_fit_side_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "kz_fit_side"):
            _wave_fit_window_bounds(
                self.solver, {"kz_fit_side": "upstream"}
            )


if __name__ == "__main__":
    unittest.main()
