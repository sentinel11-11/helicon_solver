"""Independent homogeneous gyrotropic PEC-cylinder reference.

Two cylindrical waves are constructed by angular projection of the two
transverse plane-wave roots. This is a uniform filled PEC cylinder, not a
plasma/vacuum interface or a PLM-M validation. Convention: exp(i wt+i m phi-i kz z).
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.optimize import root
from scipy.special import jve


def boundary_matrix(kz, omega, radius, epsilon, m=1):
    eps = np.asarray(epsilon, complex)
    if omega <= 0 or radius <= 0 or eps.shape != (3,3) or not np.all(np.isfinite(eps)):
        raise ValueError("Invalid homogeneous cylinder parameters")
    if not np.allclose(eps[:2,2],0) or not np.allclose(eps[2,:2],0) or not np.allclose(eps[0,0],eps[1,1]):
        raise ValueError("Reference requires an axial homogeneous gyrotropic tensor")
    if abs(eps[0,1]) < 1e-12 or abs(kz) < 1e-12:
        raise ValueError("This polarization basis excludes isotropic or kz=0 degeneracies")
    k0 = omega/c
    n = kz/k0
    s,p = eps[0,0],eps[2,2]
    u = n*n-s
    product = eps[0,1]*eps[1,0]
    transverse = np.roots([-s,-s*u-p*u-product,-p*u*u+product*p])
    columns = []
    for q2 in transverse:
        q = np.sqrt(q2+0j)
        ex = -(q2-p)/(q*n)
        ey = eps[1,0]*ex/(q2+n*n-s)
        scale = max(abs(ex),abs(ey),1.)
        ex,ey,ez = ex/scale,ey/scale,1./scale
        x = q*k0*radius
        # All three Bessel functions share the same exponential scale.
        cc = (1j**(m-1)*jve(m-1,x)+1j**(m+1)*jve(m+1,x))/2
        ss = (1j**(m+1)*jve(m+1,x)-1j**(m-1)*jve(m-1,x))/(2j)
        columns.append([ex*ss+ey*cc,ez*1j**m*jve(m,x)])
    matrix = np.asarray(columns).T
    return matrix/np.maximum(np.linalg.norm(matrix,axis=0),1e-300)


def solve_mode(seed, omega, radius, epsilon, m=1):
    def residual(x):
        value = np.linalg.det(boundary_matrix(complex(*x),omega,radius,epsilon,m))
        return [value.real,value.imag]
    result = root(residual,[complex(seed).real,complex(seed).imag],tol=1e-10)
    value = complex(*result.x)
    error = float(np.linalg.norm(residual(result.x)))
    if not result.success or error > 1e-8:
        raise RuntimeError(f"Reference root did not converge: determinant residual={error:g}")
    return value,error
