"""Experimental coupled cylindrical Fourier FDFD, cold plasma, passive absorber.

Small-grid research pilot only. Retains the full vector B dependence of the
cold tensor; uses Fourier convolution rather than independently solving m.
For |m|>1 the first radial cell is constrained to zero as a provisional
leading-order axis closure. Requires axis/grid/harmonic convergence.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.constants import mu_0
from solver import HeliconSolver, _stix_arrays, _direct_refined
from discretization import cylindrical_curl_pair, regular_axis_projection
from magnetic_system import build_magnetic_field_3d
from antenna_sources import closed_half_helix
from main import load_config

def tensor_3d(S,D,P,br,bphi,bz):
    B=np.stack((br,bphi,bz),axis=0)
    mag=np.linalg.norm(B,axis=0)
    b=np.divide(B,mag[None,...],out=np.zeros_like(B),where=mag[None,...]>0)
    b[2]=np.where(mag>0,b[2],1.)
    cross=((0.,-b[2],b[1]),(b[2],0.,-b[0]),(-b[1],b[0],0.))
    return np.array([[(S if i==j else 0.)+(P-S)*b[i]*b[j]-1j*D*cross[i][j]
                      for j in range(3)] for i in range(3)])

def harmonic_tensors(solver, orders, nphi):
    p=solver.cfg["plasma"]
    spec=p["magnetic_field"]
    if spec.get("model")!="plmm_assembly" or spec.get("normalization",{}).get("enabled",True):
        raise ValueError("Pilot requires unnormalized PLM-M assembly field")
    if nphi < max(16,2*max(abs(l) for l in orders)+1):
        raise ValueError("Insufficient azimuthal samples for requested coupling orders")
    zphys=solver.z[(solver.z>=0)&(solver.z<=solver.L)]
    z=solver.z.clip(zphys[0],zphys[-1])
    R,Z=np.meshgrid(solver.r,z,indexing="ij")
    bg=solver.background
    coeff={l:np.zeros((3,3,solver.Nr,solver.Nz),complex) for l in orders}
    for phi in np.arange(nphi)*2*np.pi/nphi:
        co,si=np.cos(phi),np.sin(phi)
        bx,by,bz,_=build_magnetic_field_3d(R*co,R*si,Z,spec,float(p["B0"]),domain_length=solver.L)
        br,bp=bx*co+by*si,-bx*si+by*co
        S,D,P=_stix_arrays(bg.n_e,np.sqrt(br**2+bp**2+bz**2),solver.omega,p,bg.nu_e,bg.nu_i)
        eps=tensor_3d(S,D,P,br,bp,bz)
        if np.any(bg.material_mask):
            for i in range(3):
                for j in range(3):
                    eps[i,j]=np.where(bg.material_mask,bg.relative_permittivity if i==j else 0.,eps[i,j])
        for l in orders:
            coeff[l]+=eps*np.exp(-1j*l*phi)/nphi
    return coeff

def axis_projection(nr,nz,m):
    q=regular_axis_projection(nr,nz,m)
    if q is not None:
        return q
    if abs(m)<2:
        raise ValueError("Pilot only supports nonzero odd m")
    # Smooth higher harmonics vanish on axis; approximate at first cell.
    N=nr*nz
    keep=np.flatnonzero(~np.isin(np.arange(3*N),np.concatenate([i*N+np.arange(nz) for i in range(3)])))
    return sparse.csr_matrix((np.ones(len(keep)),(keep,np.arange(len(keep)))),shape=(3*N,len(keep)))

def block_tensor(eps):
    return sparse.bmat([[sparse.diags(eps[i,j].ravel(),format="csr") for j in range(3)] for i in range(3)],format="csr")

def solve(config,modes,drive_modes,nphi,output):
    modes=sorted(set(modes))
    if not modes or any(m%2==0 for m in modes) or not set(drive_modes)<=set(modes):
        raise ValueError("Use odd harmonics and drive a subset of them")
    if config["boundary"]["pml_formulation"]!="passive_absorber":
        raise ValueError("Pilot supports passive absorber only")
    cfg=copy.deepcopy(config)
    cfg["solver"]["use_gpu"]=False
    solver=HeliconSolver(cfg,build_operator=False)
    nr,nz=solver.Nr,solver.Nz
    N=nr*nz
    if len(modes)*3*N>150000:
        raise ValueError("Pilot limited to 150000 full unknowns; use a small verification grid")
    orders=sorted({m-n for m in modes for n in modes})
    tensors=harmonic_tensors(solver,orders,nphi)
    loss=solver.pml.passive_electric_loss(solver.omega,cfg["boundary"].get("absorber_conductivity_S_m"))
    loss=loss+float(cfg["solver"].get("artificial_loss",0.))
    for j in range(3):
        tensors[0][j,j]-=1j*loss
    eps={l:block_tensor(t) for l,t in tensors.items()}
    ids=np.arange(N).reshape(nr,nz)
    pec=np.unique(np.concatenate([N+ids[-1,:],2*N+ids[-1,:],ids[:,0],N+ids[:,0],ids[:,-1],N+ids[:,-1]])) if cfg["boundary"].get("pec_pml_termination",True) else np.array([],int)
    active=np.ones(3*N)
    active[pec]=0
    M=sparse.diags(active,format="csr")
    Ipec=sparse.diags(1-active,format="csr")
    Q={m:axis_projection(nr,nz,m) for m in modes}
    C={};Cdual={}
    for m in modes:
        C[m],Cdual[m]=cylindrical_curl_pair(solver.r,solver.dr,solver.dz,np.ones(nr),np.ones(nz),m,
            radial_order=int(cfg["solver"].get("radial_derivative_order",1)),axial_order=int(cfg["solver"].get("axial_derivative_order",1)))
    blocks=[]
    for m in modes:
        row=[]
        for n in modes:
            A=-solver.k0**2*eps[m-n]
            if m==n:
                A=A+Cdual[m]@C[m]
            A=M@A
            if m==n:
                A=A+Ipec
            row.append((Q[m].conj().T@A@Q[n]).tocsr())
        blocks.append(row)
    A=sparse.bmat(blocks,format="csr")
    currents={};rhs=[]
    a=cfg["antenna"]
    if a["type"]!="closed_half_helix_two_arm":
        raise ValueError("Pilot supports the closed half-helix source")
    for m in modes:
        if m in drive_modes:
            fields,_=closed_half_helix(solver.r,solver.z,a["radius_m"],max(a["radial_width_m"],.5*solver.dr),
                a["z_position"],a["length"],current_density=a["current_density"],m=m,handedness=a["handedness"],
                end_smoothing=a["end_smoothing_m"],axial_order=int(cfg["solver"].get("axial_derivative_order",1)),axial_direction=a.get("axial_direction",1))
            for field in fields:
                field[solver.r>=solver.r_extent-cfg["grid"]["pml_r"]*solver.dr]=0
            J=np.concatenate([f.ravel() for f in fields])
        else:
            J=np.zeros(3*N,complex)
        currents[m]=J
        rhs.append(Q[m].conj().T@(active*(-1j*solver.omega*mu_0*J)))
    b=np.concatenate(rhs)
    if np.linalg.norm(b)==0:
        raise ValueError("Zero source")
    x=_direct_refined(A,b,float(cfg["solver"].get("tol",1e-6)))
    residual=float(np.linalg.norm(A@x-b)/np.linalg.norm(b))
    if not np.isfinite(residual) or residual>float(cfg["solver"].get("tol",1e-6)):
        raise RuntimeError(f"Coupled solve residual {residual} exceeds tolerance")
    weights=2*np.pi*solver.r[:,None]*solver.dr*solver.dz
    physical=solver.physical_domain_mask()
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    records=[];offset=0
    for m in modes:
        size=Q[m].shape[1]
        e=Q[m]@x[offset:offset+size];offset+=size
        E=e.reshape(3,nr,nz)
        B=(1j*(C[m]@e)/solver.omega).reshape(3,nr,nz)
        power=.5/mu_0*np.real(E[0]*B[1].conj()-E[1]*B[0].conj())
        current=currents[m].reshape(3,nr,nz)
        source=-.5*np.real(np.sum(E*current.conj(),axis=0))
        sections=[]
        for z in cfg.get("scan",{}).get("z_positions",[]):
            j=int(np.argmin(abs(solver.z-z)))
            sections.append({"z_m":float(solver.z[j]),"signed_power_W":float(np.sum(weights[:,0]/solver.dz*power[:,j]*physical[:,j]))})
        records.append({"m":m,"directly_driven":m in drive_modes,
                        "electric_norm_integral":float(np.sum(weights*np.sum(abs(E)**2,axis=0)*physical)),
                        "physical_source_W":float(np.sum(weights*source*physical)),
                        "sections":sections})
        np.savez_compressed(out/f"m{m:+d}.npz",r=solver.r,z=solver.z,E=E,B=B)
    report={"numerical_residual":residual,"modes":modes,"drive_modes":drive_modes,"nphi":nphi,
            "grid":[nr,nz],"harmonic_records":records,
            "physical_validation_established":False,
            "limitations":["cold local tensor","provisional |m|>1 axis closure","truncated harmonic system","no sheath or warm response","no independent energy-balance validation yet"]}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("[saved]",out/"report.json")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--frequency-mhz",type=float,default=12.)
    parser.add_argument("--modes",type=int,nargs="+",default=[-3,1,5])
    parser.add_argument("--drive-modes",type=int,nargs="+",default=[1])
    parser.add_argument("--nr",type=int,default=48)
    parser.add_argument("--nz",type=int,default=160)
    parser.add_argument("--nphi",type=int,default=32)
    parser.add_argument("--output",default="results_multiharmonic_pilot")
    args=parser.parse_args()
    cfg=load_config(args.config);g=cfg["grid"]
    g["pml_r"]=max(2,round(g["pml_r"]*args.nr/g["Nr"]))
    g["pml_z"]=max(2,round(g["pml_z"]*args.nz/g["Nz"]))
    g.update(Nr=args.nr,Nz=args.nz)
    cfg["wave"].update(frequency=args.frequency_mhz*1e6)
    solve(cfg,args.modes,args.drive_modes,args.nphi,args.output)
if __name__=="__main__":
    main()
