import unittest
import numpy as np
from scipy.constants import epsilon_0
from warm_fluid_rf import pressure_operators, electron_sigma
from multiharmonic_rf import tensor_3d, axis_projection
from solver import _stix_arrays, _dielectric_components
from response_audit import species_susceptibility
from scipy.constants import elementary_charge as e, electron_mass as me
from magnetic_system import _solenoid_field
from main import load_config
from pathlib import Path

class PilotOperatorTests(unittest.TestCase):
    def test_pressure_weighted_adjoint_and_closed_faces(self):
        r=(np.arange(8)+.5)*.001
        n=np.ones((8,16));n[-2:]=0
        G,D,cells,allowed=pressure_operators(n,r,.001,.003,1)
        w=np.repeat(r,16)
        rng=np.random.default_rng(42)
        eta=rng.normal(size=len(cells))+1j*rng.normal(size=len(cells))
        j=rng.normal(size=3*n.size)+1j*rng.normal(size=3*n.size)
        np.testing.assert_allclose(np.vdot(G@eta,np.tile(w,3)*j),
                                   -np.vdot(eta,w[cells]*(D@j)),rtol=1e-12,atol=1e-10)
        self.assertFalse(allowed[0].reshape(n.shape)[5,:].any())
        self.assertFalse(allowed[2].reshape(n.shape)[:,-1].any())

    def test_electron_mobility_matches_homogeneous_reference(self):
        w=2*np.pi*12e6;n=1e18
        sigma=electron_sigma(np.array([[n]]),np.array([[.002]]),
                             np.array([[.024]]),np.array([1e7]),w).toarray()
        chi=species_susceptibility(n,-e,me,1e7,w,[.002,0,.024],[0,0,0])
        np.testing.assert_allclose(-1j*sigma/(w*epsilon_0),chi,rtol=1e-12,atol=1e-9)

    def test_full_vector_tensor_matches_axisymmetric_tensor(self):
        p={"ion_charge":1,"ion_mass":6.633430378684477e-26,"nu_en":1e7,"nu_in":0.}
        br,bz=np.array([.002,.003]),np.array([.024,.025])
        S,D,P=_stix_arrays(np.array([1e18,2e17]),np.hypot(br,bz),2*np.pi*12e6,p)
        actual=tensor_3d(S,D,P,br,np.zeros_like(br),bz)
        expected=np.asarray(_dielectric_components(S,D,P,br,bz))
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-9)
        q=axis_projection(8,16,3)
        v=q@np.ones(q.shape[1])
        self.assertFalse(v.reshape(3,8,16)[:,0,:].any())

    def test_discrete_magnetic_gap(self):
        cfg=load_config(Path(__file__).resolve().parents[1]/"config.yaml")
        p=cfg["plasma"]
        z=np.array([.17,.30,.436])
        br,bz=_solenoid_field(np.zeros_like(z),z,p["magnetic_field"],p["length"])
        self.assertAlmostEqual(bz[1]*1000,23.6546,places=3)
        self.assertLess(bz[1],min(bz[0],bz[2]))
        np.testing.assert_array_equal(br,0.)
