from pathlib import Path

import numpy as np
from scipy.constants import mu_0

from magnetic_system import _discrete_windings, _solenoid_field
from main import load_config
from preflight import validate_project_config


def test_plmm_windings_reproduce_the_on_axis_field_at_the_diagnostic_plane():
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    validate_project_config(config)
    magnetic = config["plasma"]["magnetic_field"]
    first, second, auxiliary = list(_discrete_windings(magnetic["solenoid"]))
    assert len(first[1]) + len(second[1]) == 69
    assert np.isclose(second[1][0] - first[1][-1], .04319)
    assert len(auxiliary[1]) == 7
    z = np.array([.30, .45, .83])
    expected = sum(mu_0 * current * radius**2 / 2 *
                   np.sum((radius**2 + (z[:, None] - turns)**2)**(-1.5), axis=1)
                   for radius, turns, current in (first, second, auxiliary))
    br, bz = _solenoid_field(np.zeros_like(z), z, magnetic, config["plasma"]["length"])
    np.testing.assert_allclose(bz, expected, rtol=1e-12)
    np.testing.assert_array_equal(br, 0)
    assert abs(bz[0] - .0236) < .00015
