import unittest

import numpy as np

from plasma import density_profile, parabolic_exponential_edge_parameters
from physics_audit import cold_plasma_parallel_p_zero_diagnostic


class ParametricPlasmaEdgeTests(unittest.TestCase):
    def setUp(self):
        self.radius = 0.035
        self.n_peak = 1.0e18
        self.edge_scale = 1.0e-3

    def test_join_is_continuous_and_first_derivative_is_matched(self):
        r_join, n_join = parabolic_exponential_edge_parameters(
            self.radius, self.n_peak, self.edge_scale
        )
        h = 1.0e-8
        values = density_profile(
            np.array([r_join - h, r_join, r_join + h]),
            self.radius, self.n_peak,
            "parabolic_exponential_edge",
            edge_scale_length_m=self.edge_scale,
        )
        self.assertAlmostEqual(values[1] / n_join, 1.0, places=12)
        derivative_left = (values[1] - values[0]) / h
        derivative_right = (values[2] - values[1]) / h
        self.assertAlmostEqual(derivative_left / derivative_right, 1.0, places=4)

    def test_exponential_tail_continues_beyond_reference_radius(self):
        radii = np.array([self.radius, self.radius + self.edge_scale,
                          self.radius + 2.0 * self.edge_scale])
        density = density_profile(
            radii, self.radius, self.n_peak,
            "parabolic_exponential_edge",
            edge_scale_length_m=self.edge_scale,
        )
        self.assertTrue(np.all(density > 0.0))
        self.assertTrue(np.all(np.diff(density) < 0.0))

    def test_edge_profile_requires_a_positive_scale_length(self):
        with self.assertRaises(ValueError):
            density_profile(
                np.array([0.0, self.radius]), self.radius, self.n_peak,
                "parabolic_exponential_edge",
            )
        with self.assertRaises(ValueError):
            density_profile(
                np.array([0.0]), self.radius, self.n_peak,
                "parabolic_exponential_edge",
                edge_scale_length_m=0.0,
            )

    def test_edge_audit_uses_exponential_scale_and_reports_debye_ratio(self):
        extent = 0.0525
        nr = 240
        radial_limit = extent * (1.0 - 8.0 / nr)
        result = cold_plasma_parallel_p_zero_diagnostic(
            omega=2.0 * np.pi * 10.0e6,
            n_peak=self.n_peak,
            radius_m=self.radius,
            profile="parabolic_exponential_edge",
            nu_en=1.0e7,
            ion_mass=6.633430378684477e-26,
            edge_scale_length_m=self.edge_scale,
            driven_dr_m=extent / nr,
            eigen_dr_m=extent / nr,
            radial_limit_m=radial_limit,
            temperature_eV=3.0,
            B0=0.03,
        )
        self.assertEqual(result["status"], "continuous_crossing")
        self.assertAlmostEqual(result["density_scale_length_m"], self.edge_scale, places=12)
        self.assertTrue(result["p_zero_inside_radial_limit"])
        self.assertGreater(result["p_zero_to_radial_pml_clearance_cells"], 6.0)
        self.assertGreater(result["debye_to_gradient_scale_ratio"], 1.0)
        self.assertFalse(result["temperature_used_in_dielectric"])
        self.assertFalse(result["resolved"])

    def test_edge_transition_too_close_to_radial_pml_is_not_accepted(self):
        extent = 0.0525
        nr = 240
        result = cold_plasma_parallel_p_zero_diagnostic(
            omega=2.0 * np.pi * 10.0e6,
            n_peak=self.n_peak,
            radius_m=self.radius,
            profile="parabolic_exponential_edge",
            nu_en=1.0e7,
            ion_mass=6.633430378684477e-26,
            edge_scale_length_m=1.5e-3,
            driven_dr_m=extent / nr,
            eigen_dr_m=extent / nr,
            radial_limit_m=extent * (1.0 - 8.0 / nr),
            temperature_eV=3.0,
            B0=0.03,
        )
        self.assertTrue(result["p_zero_inside_radial_limit"])
        self.assertLess(result["p_zero_to_radial_pml_clearance_cells"], 6.0)
        self.assertFalse(result["resolved"])

    def test_edge_transition_outside_non_pml_domain_is_not_accepted(self):
        extent = 0.0525
        nr = 240
        result = cold_plasma_parallel_p_zero_diagnostic(
            omega=2.0 * np.pi * 10.0e6,
            n_peak=self.n_peak,
            radius_m=self.radius,
            profile="parabolic_exponential_edge",
            nu_en=1.0e7,
            ion_mass=6.633430378684477e-26,
            edge_scale_length_m=2.0e-3,
            driven_dr_m=extent / nr,
            eigen_dr_m=extent / nr,
            radial_limit_m=extent * (1.0 - 8.0 / nr),
            temperature_eV=3.0,
            B0=0.03,
        )
        self.assertFalse(result["p_zero_inside_radial_limit"])
        self.assertFalse(result["resolved"])


if __name__ == "__main__":
    unittest.main()
