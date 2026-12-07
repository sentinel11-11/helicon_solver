import unittest

import numpy as np

from plasma import PlasmaParams, StixTensor


class StixPassivityTests(unittest.TestCase):
    def test_collisional_stix_tensor_has_nonnegative_hermitian_loss(self):
        params = PlasmaParams(
            B0=0.03,
            n_e=1.0e18,
            T_e=3.0,
            nu_en=1.0e7,
            ion_mass=6.633430378684477e-26,
            ion_charge=1,
            nu_in=1.0e3,
        )
        for direction in ((0, 0, 1), (1, 0, 0), (0.3, 0.4, 0.866025403784)):
            with self.subTest(direction=direction):
                epsilon = StixTensor(params, 2 * np.pi * 10e6).get_tensor(direction)
                hermitian_loss = -(epsilon - epsilon.conj().T) / (2j)
                eigenvalues = np.linalg.eigvalsh(hermitian_loss)
                scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
                self.assertGreaterEqual(float(np.min(eigenvalues)), -1e-12 * scale)


if __name__ == "__main__":
    unittest.main()
