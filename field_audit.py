"""Audit saved fields without another driven Maxwell factorization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from discretization import forward_difference
from main import load_config
from postprocess import StoredField, _archive_audit


def potential_projection(fields,r,z,m,radial_order=1,axial_order=1):
    """Orthogonal gradient projection in geometric r-weighted L2, NOT energy."""
    if m == 0:
        return {'computed':False,'reason':'This audit uses nonzero m to fix the scalar-potential gauge'}
    nr,nz=len(r),len(z);n=nr*nz
    gr=sparse.kron(forward_difference(nr,r[1]-r[0],order=radial_order),sparse.eye(nz),format='csr')
    gz=sparse.kron(sparse.eye(nr),forward_difference(nz,z[1]-z[0],order=axial_order),format='csr')
    radius=np.repeat(r,nz);weights=radius;az=1j*m/radius
    er,ep,ez=[a.ravel() for a in fields]
    w=sparse.diags(weights)
    normal=(gr.T@w@gr+gz.T@w@gz+sparse.diags(weights*abs(az)**2)).tocsc()
    rhs=gr.T@(weights*er)+np.conj(az)*weights*ep+gz.T@(weights*ez)
    factor=splu(normal,permc_spec='MMD_AT_PLUS_A')
    phi=factor.solve(rhs.real)+1j*factor.solve(rhs.imag)
    grad=(gr@phi,az*phi,gz@phi)
    residual=(er-grad[0],ep-grad[1],ez-grad[2])
    norm=sum(float(np.vdot(a,weights*a).real) for a in (er,ep,ez))
    ng=sum(float(np.vdot(a,weights*a).real) for a in grad)
    nrmd=sum(float(np.vdot(a,weights*a).real) for a in residual)
    ortho=gr.T@(weights*residual[0])+np.conj(az)*weights*residual[1]+gz.T@(weights*residual[2])
    return {'computed':True,'scope':'non-absorbing rectangular subdomain',
        'meaning':'Geometric r-weighted L2 projection onto a discrete scalar gradient; not an electromagnetic energy or absorbed-power fraction',
        'gradient_norm_fraction':ng/max(norm,1e-300),'remainder_norm_fraction':nrmd/max(norm,1e-300),
        'relative_normal_equation_residual':float(np.linalg.norm(ortho)/max(np.linalg.norm(rhs),1e-300)),
        'norm_partition_defect':abs(norm-ng-nrmd)/max(norm,1e-300)}


def audit(case,output=None,project_potential=False):
    case=Path(case);cfg=load_config(case/'case_config.yaml')
    archive=case/'fields.npz';model=StoredField(cfg,archive)
    result={'archive_consistency':_archive_audit(model,case),'provenance':model.provenance,
            'physical_validation_established':False}
    with np.load(archive,allow_pickle=False) as a:
        r,z=a['r'],a['z'];q=a['absorbed_power'];mask=a['physical_mask'].astype(bool)
        fields=tuple(a[k] for k in ('E_r','E_phi','E_z'))
    dr,dz=r[1]-r[0],z[1]-z[0]
    volume=2*np.pi*r[:,None]*dr*dz
    power=np.where(mask,q,0)*volume;total=float(power.sum());radius=float(cfg['plasma']['radius'])
    ix=np.unravel_index(np.argmax(np.where(mask,q,-np.inf)),q.shape)
    result.update(absorption_peak_W_m3=float(q[ix]),peak_r_m=float(r[ix[0]]),peak_z_m=float(z[ix[1]]),
        peak_cell_absorption_fraction=float(power[ix]/max(total,1e-300)),radial_edge_absorption_fraction={})
    for cells in (1,2,4,8):
        edge=(r<radius)&(r>=radius-cells*dr)
        result['radial_edge_absorption_fraction'][str(cells)]=float(power[edge].sum()/max(total,1e-300))
    e2=sum(abs(a)**2 for a in fields)*volume*mask
    plasma=float(e2[r<radius].sum());vacuum=float(e2[r>=radius].sum())
    result['electric_field_L2']={'meaning':'Integral |E|^2 dV, not dispersive plasma energy',
                               'plasma':plasma,'outside_plasma':vacuum}
    if project_potential:
        rr=np.flatnonzero(mask.any(axis=1));zz=np.flatnonzero(mask.any(axis=0))
        view=np.ix_(rr,zz)
        result['potential_projection']=potential_projection(tuple(f[view] for f in fields),r[rr],z[zz],
            int(cfg['wave'].get('m_mode',0)),int(cfg['solver'].get('radial_derivative_order',1)),int(cfg['solver'].get('axial_derivative_order',1)))
        core=rr[r[rr]<radius]
        if len(core)>2:
            view=np.ix_(core,zz)
            result['plasma_potential_projection']=potential_projection(tuple(f[view] for f in fields),r[core],z[zz],
                int(cfg['wave'].get('m_mode',0)),int(cfg['solver'].get('radial_derivative_order',1)),int(cfg['solver'].get('axial_derivative_order',1)))
            result['plasma_potential_projection']['scope']='plasma interior within the non-absorbing axial interval'
    target=Path(output) if output else case/'field_audit.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2,allow_nan=False));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case');p.add_argument('--output');p.add_argument('--potential-projection',action='store_true')
    args=p.parse_args();audit(args.case,args.output,args.potential_projection)
