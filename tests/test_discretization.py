from pathlib import Path

import numpy as np
import yaml
import pytest

from discretization import derivative_pair, forward_difference, radial_grid_oscillation
from preflight import validate_project_config
from solver import HeliconSolver, select_dispersion_mode


def test_checkerboard_not_in_derivative_nullspace():
    n, h = 40, 0.01
    checkerboard = (-1.0) ** np.arange(n)
    forward = forward_difference(n, h)
    assert np.linalg.norm(forward @ checkerboard) > 1e3
    assert np.linalg.norm(forward @ np.ones(n)) < 1e-12


def test_derivative_pair_is_adjoint_on_unstretched_grid():
    plus, minus = derivative_pair(20, .01, np.ones(20))
    assert np.allclose((minus + plus.T).toarray(), 0)
    gram = (-minus @ plus).toarray()
    assert np.allclose(gram, gram.T.conj())
    assert np.linalg.eigvalsh(gram).min() > -1e-10


def test_checkerboard_roughness_indicator():
    n = 60
    smooth = np.exp(-((np.arange(n) - 25) / 12.0) ** 2)
    alternating = smooth * ((-1.0) ** np.arange(n))
    good = radial_grid_oscillation((smooth, smooth * 1j), 5)
    bad = radial_grid_oscillation((alternating, alternating * 1j), 5)
    assert good < 0.05
    assert bad > 0.5


@pytest.mark.parametrize("order", [1,2])
def test_biased_derivative_retains_adjoint_pair_and_detects_checkerboard(order):
    n,h=35,.01
    plus,minus=derivative_pair(n,h,np.ones(n),order=order)
    assert np.linalg.norm((minus+plus.T).toarray()) < 1e-12
    assert np.linalg.norm(plus@((-1.)**np.arange(n))) > 1e3
    x=(np.arange(n)+.5)*h
    if order==2:
        np.testing.assert_allclose((plus@(x*x))[:-2],2*x[:-2],atol=1e-12)


def test_absorber_only_field_is_not_a_smooth_physical_mode():
    y=np.zeros(40,complex);y[-3:]=1.
    assert np.isinf(radial_grid_oscillation((y,y,y),5))


def test_eigen_grid_refinement_does_not_smear_density_beyond_plasma_edge():
    from plasma import density_profile
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config_test.yaml').read_text())
    cfg['grid'].update(Nr=20,Nz=30,pml_r=2,pml_z=3)
    cfg['plasma']['profile']='parabolic'
    cfg['plasma']['density_axial']={'model':'uniform'}
    cfg['plasma']['magnetic_field']={'model':'uniform'}
    solver=HeliconSolver(cfg,build_operator=False)
    r=(np.arange(75)+.5)*solver.r_extent/75
    fine=solver._background_on_radial_grid(r)
    expected=density_profile(r,solver.r0,float(cfg['plasma']['n_e_peak']),'parabolic')
    np.testing.assert_allclose(fine.n_e[:,10],expected,rtol=1e-13,atol=0)
    assert np.all(fine.n_e[r>=solver.r0]==0)


def test_m_sign_and_release_configuration():
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["wave"]["m_modes"] == [-1, 0, 1, 2]
    assert validate_project_config(cfg).run_count == 20
    cfg["grid"].update(Nr=12, Nz=24, pml_r=2, pml_z=3)
    cfg["wave"]["frequency"] = 5e6
    cfg["wave"]["m_mode"] = -1
    minus = HeliconSolver(cfg)
    cfg["wave"]["m_mode"] = 1
    plus = HeliconSolver(cfg)
    assert (minus.C != plus.C).nnz > 0
    assert minus.A_cpu.shape == plus.A_cpu.shape == (3 * 12 * 24, 3 * 12 * 24)


def test_selection_prefers_mesh_screened_mode():
    def make(k, resolved):
        return {"kz": complex(k, -.3), "radial_grid_resolved": resolved,
                "radial_grid_oscillation": .1 if resolved else .8}
    modes = [make(10, False), make(12, True)]
    assert select_dispersion_mode(modes, 10)["radial_grid_resolved"]
    assert not select_dispersion_mode(modes[:1], 10)["radial_grid_resolved"]
