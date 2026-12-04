"""Compare radial differences against independent homogeneous-cylinder modes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.constants import c
from scipy.integrate import solve_ivp

from cylinder_reference import solve_mode
from discretization import radial_curl_polynomial, regular_axis_projection
from plasma import PlasmaParams, StixTensor
from quadratic_modes import solve_quadratic, polynomial_residual


def shooting_determinant(k, omega, radius, eps, m=1):
    """Independent first-order Maxwell ODE, H scaled by vacuum impedance."""
    k0=omega/c
    def ode(r,values):
        ep,ez,hp,hz=values.reshape(4,2)
        hr=-(m*ez/r+k*ep)/k0
        er=(m*hz/r+k*hp)/(k0*eps[0,0])-eps[0,1]/eps[0,0]*ep
        return np.stack([-ep/r+1j*m*er/r-1j*k0*hz,1j*k0*hp-1j*k*er,
            -hp/r+1j*m*hr/r+1j*k0*eps[2,2]*ez,
            -1j*k*hr-1j*k0*(eps[1,0]*er+eps[1,1]*ep)]).ravel()
    r0=radius*1e-5
    ep=np.array([1.,0.]);hp=np.array([0.,1.])
    ez=r0/m*(1j*k0*hp-k*ep)
    hz=r0/m*(k0*(eps[0,1]-1j*m*eps[0,0])*ep-k*hp)
    values=np.stack([ep,ez,hp,hz]).astype(complex).ravel()
    result=solve_ivp(ode,[r0,radius],values,method='DOP853',rtol=1e-10,atol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    matrix=result.y[:,-1].reshape(4,2)[:2]
    matrix/=np.maximum(np.linalg.norm(matrix,axis=0),1e-300)
    return complex(np.linalg.det(matrix))


def discrete_modes(nr, radius, omega, eps, order, m=1):
    dr=radius/nr;r=(np.arange(nr)+.5)*dr
    cp,cm,c1=radial_curl_polynomial(r,dr,np.ones(nr),m,radial_order=order)
    epsilon=sparse.bmat([[sparse.eye(nr)*eps[i,j] for j in range(3)] for i in range(3)],format='csr')
    mats=[cm@cp-(omega/c)**2*epsilon,cm@c1+c1@cp,c1@c1]
    mats=[x.tolil() for x in mats]
    for row in [2*nr-1,3*nr-1]:
        for mat in mats:mat.rows[row]=[];mat.data[row]=[]
        mats[0].rows[row]=[row];mats[0].data[row]=[1.]
    q=regular_axis_projection(nr,1,m)
    mats=[(q.conj().T@x.tocsr()@q).tocsr() for x in mats]
    vals,vecs,_=solve_quadratic(*mats)
    return [(v,polynomial_residual(*mats,v,vecs[:,i])) for i,v in enumerate(vals)
            if np.isfinite(v) and v.real>0 and v.imag<0]


def benchmark(grids=(40,80,120),output='results_radial_benchmark'):
    omega=2*np.pi*1e7;radius=.025
    reports=[]
    for name,mass in [('near_LH_4u',6.64e-27),('Ar_plus',6.633430378684477e-26)]:
        eps=StixTensor(PlasmaParams(.03,1e18,3.,1e7,mass,1,0.),omega).get_tensor()
        reference,residual=solve_mode(3.5-.3j,omega,radius,eps)
        ode_error=abs(shooting_determinant(reference,omega,radius,eps))
        record={'species_control':name,'reference_kz_real_rad_m':reference.real,
                'reference_kz_imag_rad_m':reference.imag,'bessel_determinant_residual':residual,
                'independent_Maxwell_ODE_determinant_residual':ode_error,'grids':[]}
        if ode_error>1e-7:raise RuntimeError('Independent cylinder references disagree')
        for nr in grids:
            row={'Nr':nr,'dr_m':radius/nr,'pec_enforced_at_last_cell_center_m':radius*(1-.5/nr)}
            for order in [1,2]:
                vals=discrete_modes(nr,radius,omega,eps,order)
                k,qep=min(vals,key=lambda value:abs(value[0]-reference))
                row[f'order{order}']={'kz_real_rad_m':k.real,'kz_imag_rad_m':k.imag,
                                     'relative_kz_error':float(abs(k-reference)/abs(reference)),'qep_residual':qep}
            record['grids'].append(row)
            print(name,nr,'errors',row['order1']['relative_kz_error'],row['order2']['relative_kz_error'],flush=True)
        reports.append(record)
    result={'scope':'Uniform plasma filling PEC cylinder; not PLM-M validation or an interface benchmark',
            'radius_m':radius,'frequency_Hz':1e7,'m':1,'B0_T':.03,'n_e_m3':1e18,'nu_e_s_inv':1e7,
            'boundary_note':'The discrete PEC is imposed at the last cell center; reported total error includes boundary closure error.',
            'physical_model_validated':False,'controls':reports}
    target=Path(output);target.mkdir(parents=True,exist_ok=True)
    (target/'benchmark.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--nr',type=int,nargs='+',default=[40,80,120]);p.add_argument('--output',default='results_radial_benchmark')
    a=p.parse_args();benchmark(a.nr,a.output)
