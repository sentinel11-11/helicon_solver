import copy
import numpy as np
import pytest
from scipy.constants import mu_0
from magnetic_system import _solenoid_field


def solenoid(samples=64,method='gauss_legendre'):
    return {'solenoid':{'radius_m':.04,'axial_quadrature':method,'sections':[
        {'z_start_m':a,'z_end_m':b,'turns':1.,'current_A':1.,'axial_samples':samples}
        for a,b in [(0.,.304),(.304,.608)]]}}


def test_two_uniform_sections_match_independent_finite_solenoid_axis_formula():
    z=np.linspace(-.04,.648,161);r=np.zeros_like(z)
    br,bz=_solenoid_field(r,z,solenoid(),.608)
    expected=mu_0*(2/.608)/2*(z/np.sqrt(.04**2+z**2)-(z-.608)/np.sqrt(.04**2+(z-.608)**2))
    np.testing.assert_allclose(bz,expected,rtol=1e-10,atol=1e-15)
    np.testing.assert_allclose(br,0,atol=1e-15)


def test_correct_integration_does_not_create_an_artificial_central_pileup():
    z=np.array([.270,.304,.338]);r=np.full(3,.017)
    _,old=_solenoid_field(r,z,solenoid(16,'legacy_equal_endpoints'),.608)
    _,new=_solenoid_field(r,z,solenoid(64),.608)
    assert old[1]/old[0] > 1.15
    assert abs(new[1]/new[0]-1) < .001
    np.testing.assert_allclose(new[0],new[2],rtol=1e-12)


def test_quadrature_convergence_inside_plasma_including_near_edge():
    r,z=np.meshgrid(np.linspace(0,.025,9),np.linspace(0,.608,81),indexing='ij')
    a=_solenoid_field(r,z,solenoid(64),.608)
    b=_solenoid_field(r,z,solenoid(128),.608)
    scale=np.max(np.hypot(*b))
    # 64 points resolve this continuum-field integral to better than 1e-5.
    assert np.max(np.hypot(a[0]-b[0],a[1]-b[1]))/scale < 1e-5
    c=_solenoid_field(r,z,solenoid(256),.608)
    assert np.max(np.hypot(b[0]-c[0],b[1]-c[1]))/scale < 1e-10


def test_unknown_quadrature_is_not_silently_accepted():
    with pytest.raises(ValueError,match='axial_quadrature'):
        _solenoid_field(np.zeros(2),np.array([.2,.3]),solenoid(method='unknown'),.608)
