import unittest

import numpy as np
from scipy.constants import elementary_charge, electron_mass, epsilon_0

from physics_audit import cold_plasma_parallel_resonance_diagnostic


class ColdPlasmaResonanceAuditTests(unittest.TestCase):
    def test_parabolic_edge_layer_is_flagged_when_unresolved(self):
        omega = 2.0 * np.pi * 10e6
        nu = 1.0e7
        n_peak = 1.0e18
        radius = 0.035
        result = cold_plasma_parallel_resonance_diagnostic(
            omega=omega, n_peak=n_peak, radius_m=radius, profile="parabolic",
            nu_en=nu, ion_mass=6.633430378684477e-26,
            driven_dr_m=0.0525 / 240, eigen_dr_m=0.0525 / 240,
        )
        ion_mass = 6.633430378684477e-26
        expected = epsilon_0 / (elementary_charge**2 * (1.0 / (electron_mass * (omega**2 + nu**2)) + 1.0 / (ion_mass * omega**2)))
        self.assertAlmostEqual(result["critical_density_m3"] / expected, 1.0, places=10)
        self.assertEqual(result["status"], "continuous_crossing")
        self.assertFalse(result["resolved"])
        self.assertLess(result["driven_cells_per_scale"], 1e-3)
        self.assertGreater(result["resonance_radius_m"], 0.0349)
        self.assertLess(result["distance_to_edge_m"], 1e-6)

    def test_no_resonance_when_critical_density_exceeds_peak(self):
        result = cold_plasma_parallel_resonance_diagnostic(
            omega=2.0 * np.pi * 100e6, n_peak=1e12, radius_m=0.035,
            profile="parabolic", nu_en=0.0,
        )
        self.assertEqual(result["status"], "no_crossing")
        self.assertTrue(result["resolved"])

    def test_flat_profile_reports_discontinuous_cutoff(self):
        result = cold_plasma_parallel_resonance_diagnostic(
            omega=2.0 * np.pi * 10e6, n_peak=1e18, radius_m=0.035,
            profile="flat", nu_en=1e7,
        )
        self.assertEqual(result["status"], "truncated_edge_jump")
        self.assertFalse(result["resolved"])


if __name__ == "__main__":
    unittest.main()
