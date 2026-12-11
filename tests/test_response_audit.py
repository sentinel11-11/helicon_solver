import unittest
import numpy as np
from scipy.constants import elementary_charge as e, electron_mass as me, epsilon_0
from response_audit import dielectric, species_susceptibility, fourier_coefficients
from solver import _stix_arrays, _dielectric_components

class ResponseAuditTests(unittest.TestCase):
    def test_cold_limit_matches_stix_for_tilted_B(self):
        p={"ion_charge":1,"ion_mass":6.633430378684477e-26,"nu_en":1e7,"nu_in":0.,"T_e":3.}
        w=2*np.pi*12e6
        B=np.array([.002,0,.024])
        n=1e18
        s,d,par=_stix_arrays(np.array([n]),np.array([np.linalg.norm(B)]),w,p)
        reference=np.array(_dielectric_components(s,d,par,np.array([B[0]]),np.array([B[2]])))[:,:,0]
        np.testing.assert_allclose(dielectric(n,w,B,[100.,0.,25.],p),reference,rtol=1e-12,atol=1e-9)
        p["T_e"]=0.
        np.testing.assert_allclose(dielectric(n,w,B,[100.,0.,25.],p,warm=True),reference,rtol=1e-12,atol=1e-9)

    def test_unmagnetized_longitudinal_warm_susceptibility(self):
        n,w,nu,T,k=1e16,2*np.pi*12e6,1e7,3.,30.
        chi=species_susceptibility(n,-e,me,nu,w,[0,0,0],[0,0,k],T)
        expected=-n*e**2/(epsilon_0*me)/(w*(w-1j*nu)-T*e*k*k/me)
        np.testing.assert_allclose(chi[2,2],expected,rtol=1e-12)

    def test_fourier_convention(self):
        phi=np.arange(64)*2*np.pi/64
        coeff=fourier_coefficients(1+2*np.exp(4j*phi))
        self.assertAlmostEqual(abs(coeff[0]-1),0.,places=12)
        self.assertAlmostEqual(abs(coeff[4]-2),0.,places=12)
        self.assertAlmostEqual(abs(coeff[-4]),0.,places=12)
