import unittest
import numpy as np
from wave_analysis import _fit_exponentials

class WaveDirectionTests(unittest.TestCase):
    def test_both_phase_signs_and_decay_directions(self):
        z = np.linspace(.04, .48, 240)
        x = z - z.mean()
        for direction in (-1, 1):
            for k in (-23., 23.):
                with self.subTest(direction=direction, k=k):
                    traces = np.array([1., 1j, .7-.2j])[:, None] * np.exp((-direction*3.1-1j*k)*x)
                    fit = _fit_exponentials(traces, z, 80., 15., decay_direction=direction)
                    self.assertAlmostEqual(fit['kz'], k, places=3)
                    self.assertAlmostEqual(fit['alpha'], 3.1, places=3)
                    self.assertGreater(fit['purity'], .999999)
