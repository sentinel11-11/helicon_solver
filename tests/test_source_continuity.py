import unittest

import numpy as np

from antenna_sources import closed_half_helix
from discretization import derivative_pair
from solver import HeliconSolver


class SourceContinuityTests(unittest.TestCase):
    def test_closed_half_helix_is_divergence_free_in_solver_stencil(self):
        nr, nz = 40, 121
        dr, dz = 1.0e-3, 1.0e-3
        r = (np.arange(nr) + 0.5) * dr
        z = np.arange(nz) * dz
        m = 1
        fields, charge_defect = closed_half_helix(
            r=r, z=z, radius=0.020, width=0.002,
            z_start=0.030, length=0.080, current_density=1.0,
            m=m, handedness="right", end_smoothing=0.006,
            axial_order=1,
        )
        solver = HeliconSolver.__new__(HeliconSolver)
        solver.Nr, solver.Nz = nr, nz
        solver.dr, solver.dz = dr, dz
        solver.r = r
        solver.cfg = {
            "wave": {"m_mode": m},
            "solver": {"radial_derivative_order": 2, "axial_derivative_order": 1},
        }
        solver.physical_domain_mask = lambda: np.ones((nr, nz), dtype=bool)
        source = np.concatenate([field.ravel() for field in fields])
        measured = solver.source_divergence_quality(source)
        self.assertLess(charge_defect, 1e-12)
        self.assertLess(measured, 1e-10)

    def test_axial_current_direction_reverses_all_components(self):
        r = (np.arange(24) + 0.5) * 1.0e-3
        z = np.arange(121) * 1.0e-3
        common = {
            "r": r, "z": z, "radius": 0.020, "width": 0.002,
            "z_start": 0.030, "length": 0.080, "current_density": 1.0,
            "m": 1, "handedness": "right", "end_smoothing": 0.006,
            "axial_order": 1,
        }
        forward, forward_defect = closed_half_helix(**common, axial_direction=1)
        reverse, reverse_defect = closed_half_helix(**common, axial_direction=-1)
        for forward_component, reverse_component in zip(forward, reverse):
            np.testing.assert_allclose(reverse_component, -forward_component)
        self.assertLess(forward_defect, 1e-12)
        self.assertLess(reverse_defect, 1e-12)

    def test_invalid_axial_current_direction_is_rejected(self):
        r = (np.arange(24) + 0.5) * 1.0e-3
        z = np.arange(121) * 1.0e-3
        with self.assertRaises(ValueError):
            closed_half_helix(
                r=r, z=z, radius=0.020, width=0.002,
                z_start=0.030, length=0.080, current_density=1.0,
                m=1, handedness="right", axial_direction=0,
            )

    def test_compatible_divergence_matches_source_derivative_identity(self):
        nr, nz = 24, 37
        dr, dz = 0.002, 0.003
        r = (np.arange(nr) + 0.5) * dr
        z = np.arange(nz) * dz
        rng = np.random.default_rng(42)
        jz = rng.normal(size=(nr, nz)) + 1j * rng.normal(size=(nr, nz))
        _, dz_adjoint = derivative_pair(nz, dz, np.ones(nz), order=1)
        derivative = jz @ dz_adjoint.T
        jphi = 1j * r[:, None] * derivative
        jr = np.zeros_like(jz)
        divergence = derivative + 1j * jphi / r[:, None]
        self.assertLess(np.linalg.norm(divergence), 1e-12 * np.linalg.norm(derivative))


if __name__ == "__main__":
    unittest.main()
