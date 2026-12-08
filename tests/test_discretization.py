import unittest

import numpy as np

from discretization import cylindrical_curl_pair, derivative_pair


class CylindricalCurlDiscretizationTests(unittest.TestCase):
    def _operators(self, m):
        nr, nz = 13, 17
        dr, dz = 0.003, 0.004
        r = (np.arange(nr) + 0.5) * dr
        C, C_dual = cylindrical_curl_pair(
            r, dr, dz, np.ones(nr), np.ones(nz), m,
            radial_order=2, axial_order=1,
        )
        return nr, nz, dr, dz, r, C, C_dual

    def test_curl_dual_is_weighted_hermitian_adjoint(self):
        for m in (0, 1, -1, 2):
            with self.subTest(m=m):
                nr, nz, dr, dz, r, C, C_dual = self._operators(m)
                rng = np.random.default_rng(20261207 + m)
                x = rng.normal(size=3 * nr * nz) + 1j * rng.normal(size=3 * nr * nz)
                y = rng.normal(size=3 * nr * nz) + 1j * rng.normal(size=3 * nr * nz)
                cell_weight = np.repeat(r, nz)
                metric = np.tile(cell_weight, 3)
                lhs = np.vdot(x, metric * (C_dual @ y))
                rhs = np.vdot(C @ x, metric * y)
                self.assertLess(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30), 2e-12)

    def test_discrete_divergence_of_discrete_curl_is_zero(self):
        for m in (0, 1, -1, 2):
            with self.subTest(m=m):
                nr, nz, dr, dz, r, C, _ = self._operators(m)
                rng = np.random.default_rng(12345 + m)
                E = rng.normal(size=3 * nr * nz) + 1j * rng.normal(size=3 * nr * nz)
                B = C @ E
                n = nr * nz
                Br = B[:n].reshape(nr, nz)
                Bphi = B[n:2*n].reshape(nr, nz)
                Bz = B[2*n:].reshape(nr, nz)
                Dr, _ = derivative_pair(nr, dr, np.ones(nr), order=2)
                Dz, _ = derivative_pair(nz, dz, np.ones(nz), order=1)
                divergence = (
                    (Dr @ (r[:, None] * Br)) / r[:, None]
                    + 1j * m * Bphi / r[:, None]
                    + Bz @ Dz.T
                )
                relative = np.linalg.norm(divergence) / max(np.linalg.norm(B) / min(dr, dz), 1e-30)
                self.assertLess(relative, 2e-12)


if __name__ == "__main__":
    unittest.main()
