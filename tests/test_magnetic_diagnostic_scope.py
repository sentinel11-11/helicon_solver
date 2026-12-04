import numpy as np

from background import Background


def test_vacuum_field_error_remains_visible_without_diluting_plasma_error():
    # A wider RF domain can include magnetic hardware. The independent plasma
    # check must preserve a bad full-domain result and also detect a plasma error.
    radius, length = 0.025, 0.608
    cfg = {"plasma": {"radius": radius, "length": length, "B0": 0.03,
                       "n_e_peak": 1e18, "nu_en": 1e7},
           "grid": {"radial_extent": 0.0525}}
    r = (np.arange(100) + 0.5) * 0.0525 / 100
    z = (np.arange(120) + 0.5) * length / 120
    bg = Background(cfg, r, z)
    bg.B_z[r > 0.035] += 0.3 * np.sin(2 * np.pi * z / length)
    report = bg.divergence_report()
    expected = 0.3 * 2 * np.pi / length
    assert np.isclose(report["max_abs_T_m"], expected, rtol=0.01)
    assert report["plasma"]["max_abs_T_m"] < 1e-12

    bg.B_z[r < radius] += 0.001 * np.sin(2 * np.pi * z / length)
    report = bg.divergence_report()
    assert np.isclose(report["plasma"]["max_abs_T_m"], expected / 300, rtol=0.01)
    assert report["plasma"]["relative_max"] > 0
    assert report["relative_max"] > 0
