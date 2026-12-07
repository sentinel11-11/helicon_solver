import unittest

import numpy as np

from plasma import PlasmaParams, StixTensor
from physics_audit import cold_plasma_parallel_resonance_diagnostic
from solver import _stix_arrays


class StixConsistencyTests(unittest.TestCase):
    def test_audited_density_matches_real_parallel_stix_zero(self):
        omega = 2.0 * np.pi * 10e6
        collision = 1.0e7
        ion_mass = 6.633430378684477e-26
        ion_collision = 0.0
        result = cold_plasma_parallel_resonance_diagnostic(
            omega=omega, n_peak=1.0e18, radius_m=0.035,
            profile="parabolic", nu_en=collision, nu_in=ion_collision,
            ion_mass=ion_mass, ion_charge=1,
        )
        n_critical = result["critical_density_m3"]
        tensor = StixTensor(
            PlasmaParams(
                B0=0.03, n_e=n_critical, T_e=3.0, nu_en=collision,
                ion_mass=ion_mass, ion_charge=1, nu_in=ion_collision,
            ),
            omega,
        )
        self.assertAlmostEqual(tensor.P.real, 0.0, places=10)
        self.assertLess(tensor.P.imag, 0.0)

    def test_vectorized_solver_tensor_matches_scalar_stix_tensor(self):
        omega = 2.0 * np.pi * 10e6
        densities = np.array([1.0e15, 1.0e17, 1.0e18])
        fields = np.array([0.02, 0.03, 0.04])
        plasma = {
            "ion_charge": 1,
            "ion_mass": 6.633430378684477e-26,
            "nu_en": 1.0e7,
            "nu_in": 0.0,
        }
        S, D, P = _stix_arrays(densities, fields, omega, plasma)
        for index in range(len(densities)):
            scalar = StixTensor(
                PlasmaParams(
                    B0=fields[index], n_e=densities[index], T_e=3.0,
                    nu_en=plasma["nu_en"], ion_mass=plasma["ion_mass"],
                    ion_charge=1, nu_in=0.0,
                ),
                omega,
            )
            self.assertAlmostEqual(S[index].real, scalar.S.real, places=12)
            self.assertAlmostEqual(S[index].imag, scalar.S.imag, places=12)
            self.assertAlmostEqual(D[index].real, scalar.D.real, places=12)
            self.assertAlmostEqual(D[index].imag, scalar.D.imag, places=12)
            self.assertAlmostEqual(P[index].real, scalar.P.real, places=12)
            self.assertAlmostEqual(P[index].imag, scalar.P.imag, places=12)


if __name__ == "__main__":
    unittest.main()
