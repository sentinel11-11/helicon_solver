"""Experimental axisymmetric-background warm-electron FDFD pilot.

Unknowns: complex E and eta=n1/n0. Stationary prescribed equilibrium,
isothermal electrons, cold ions, no equilibrium flow, no kinetic/sheath model.
Pressure gradient and continuity are a weighted adjoint pair. Fluid current
has zero normal face flux at the boundary of the active density region.
This closed-fluid boundary is an explicit research assumption, not PLM-M
sheath/outflow data. Use small grids and compare against benchmarks first.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.constants import elementary_charge as e, electron_mass as me, mu_0
from solver import HeliconSolver, _direct_refined
from main import load_config

def pressure_operators(n, r, dr, dz, m):
    nr,nz=n.shape;N=nr*nz
    ids=np.arange(N).reshape(nr,nz)
    active=n>0
    cells=ids[active]
    idx=np.full(N,-1,dtype=int);idx[cells]=np.arange(len(cells))
    if not len(cells):
        raise ValueError("No active fluid density")
    rows=[];cols=[];vals=[]
    allowed=np.zeros((3,N),bool)
    # First-order oriented face differences; missing faces have zero flux.
    for offset,left,right,h in ((0,ids[:-1,:],ids[1:,:],dr),(2*N,ids[:,:-1],ids[:,1:],dz)):
        a,b=left.ravel(),right.ravel()
        mask=(idx[a]>=0)&(idx[b]>=0)
        a,b=a[mask],b[mask]
        rows.extend(np.r_[offset+a,offset+a])
        cols.extend(np.r_[idx[a],idx[b]])
        vals.extend(np.r_[np.full(len(a),-1/h),np.full(len(a),1/h)])
        allowed[offset//N,a]=True
    radii=np.repeat(r,nz)
    rows.extend(N+cells);cols.extend(idx[cells]);vals.extend(1j*m/radii[cells])
    allowed[1,cells]=True
    G=sparse.csr_matrix((vals,(rows,cols)),shape=(3*N,len(cells)),dtype=complex)
    W=sparse.diags(np.tile(radii,3),format="csr")
    D=-sparse.diags(1/radii[cells],format="csr")@G.conj().T@W
    return G,D.tocsr(),cells,allowed

def electron_sigma(n, br, bz, nu, omega, allowed=None):
    """Cold mobility projected onto allowed current directions at fluid faces."""
    n=np.asarray(n).ravel();br=np.asarray(br).ravel();bz=np.asarray(bz).ravel()
    nu=np.broadcast_to(nu,np.shape(br)).ravel()
    N=len(n);A=np.zeros((N,3,3),complex)
    for i in range(3):
        A[:,i,i]=nu+1j*omega
    A[:,0,1]=e/me*bz;A[:,1,0]=-e/me*bz
    A[:,1,2]=e/me*br;A[:,2,1]=-e/me*br
    if allowed is not None:
        mask=allowed.T
        A*=mask[:,:,None]*mask[:,None,:]
        for i in range(3):
            A[:,i,i]=np.where(mask[:,i],A[:,i,i],1.)
    mobility=np.linalg.inv(A)
    if allowed is not None:
        mobility*=mask[:,:,None]*mask[:,None,:]
    mobility*= (n*e**2/me)[:,None,None]
    return sparse.bmat([[sparse.diags(mobility[:,i,j],format="csr") for j in range(3)] for i in range(3)],format="csr")

def solve(config,output):
    cfg=copy.deepcopy(config);cfg["solver"]["use_gpu"]=False
    p=cfg["plasma"]
    T=float(p["T_e"])
    if not np.isfinite(T) or T<0:
        raise ValueError("Warm pilot requires nonnegative T_e")
    if cfg["boundary"]["pml_formulation"]!="passive_absorber" or cfg.get("double_layer",{}).get("enabled",False):
        raise ValueError("Pilot supports passive absorber and no prescribed double layer")
    m=int(cfg["wave"]["m_mode"])
    if abs(m)!=1 or cfg["solver"].get("axis_regularization")!="coupled_m1":
        raise ValueError("Pilot requires coupled m=+/-1 axis closure")
    if 4*int(cfg["grid"]["Nr"])*int(cfg["grid"]["Nz"])>150000:
        raise ValueError("Pilot limited to small verification grids")
    s=HeliconSolver(cfg)
    bg=s.background
    n=bg.n_e;nr,nz=n.shape;N=nr*nz
    G,D,cells,allowed=pressure_operators(n,s.r,s.dr,s.dz,m)
    sigma0=electron_sigma(n,bg.B_r,bg.B_z,bg.nu_e.ravel(),s.omega)
    sigma=electron_sigma(n,bg.B_r,bg.B_z,bg.nu_e.ravel(),s.omega,allowed)
    Q=s.axis_projection
    mask=np.ones(3*N);mask[s.pec_rows]=0
    R=sparse.diags(mask,format="csr")
    factor=1j*s.omega*mu_0
    # E equation replaces the unconstrained local electron current with
    # J_e=Sigma(E+T_e[V] grad eta). The cold ion response is unchanged.
    Aee=s.A_cpu+Q.conj().T@R@(factor*(sigma-sigma0))@Q
    Aen=Q.conj().T@R@(factor*T*sigma@G)
    Ane=D@sigma@Q
    mass=sparse.diags(1j*s.omega*e*n.ravel()[cells],format="csr")
    Ann=T*D@sigma@G-mass
    # Normalize continuity rows for the augmented solve; check each original
    # equation separately below, so scaling cannot hide fluid residuals.
    scale=1/max(s.omega*e*float(p["n_e_peak"]),1e-300)
    A=sparse.bmat([[Aee,Aen],[scale*Ane,scale*Ann]],format="csr")
    J=s._build_source()
    rhs=Q.conj().T@(mask*(-1j*s.omega*mu_0*J))
    b=np.r_[rhs,np.zeros(len(cells),complex)]
    tol=float(cfg["solver"].get("tol",1e-6))
    x=_direct_refined(A,b,tol)
    u,eta=x[:Q.shape[1]],x[Q.shape[1]:]
    E=Q@u
    Je=sigma@(E+T*(G@eta))
    em_res=float(np.linalg.norm(Aee@u+Aen@eta-rhs)/max(np.linalg.norm(rhs),1e-300))
    divj=D@Je;charge=mass@eta
    continuity=float(np.linalg.norm(divj-charge)/max(np.linalg.norm(divj),np.linalg.norm(charge),1e-300))
    if not np.isfinite(em_res+continuity) or max(em_res,continuity)>max(10*tol,1e-7):
        raise RuntimeError(f"Pilot residual failed: Maxwell={em_res}, continuity={continuity}")
    # Closed-fluid pressure work is reactive in the weighted identity.
    w=2*np.pi*np.repeat(s.r,nz)*s.dr*s.dz
    J3=Je.reshape(3,N);E3=E.reshape(3,N)
    active=n.ravel()>0
    q_e=np.zeros(N)
    q_e[active]=.5*me*bg.nu_e.ravel()[active]/(e**2*n.ravel()[active])*np.sum(abs(J3[:,active])**2,axis=0)
    heating=float(np.sum(w*q_e))
    electron_work=float(.5*np.real(np.sum(w[None,:]*E3.conj()*J3)))
    source=float(-.5*np.real(np.sum(np.tile(w,3)*E*J.conj())))
    defect=abs(electron_work-heating)/max(abs(electron_work),heating,1e-300)
    B=(1j*(s.C@E)/s.omega).reshape(3,nr,nz)
    eta_full=np.zeros(N,complex);eta_full[cells]=eta
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"warm_fields.npz",r=s.r,z=s.z,E=E.reshape(3,nr,nz),B=B,
        Je=J3.reshape(3,nr,nz),relative_density_perturbation=eta_full.reshape(nr,nz),
        electron_collision_heating_W_m3=q_e.reshape(nr,nz))
    report={"maxwell_residual":em_res,"electron_continuity_residual":continuity,
            "source_work_W":source,"electron_electric_work_W":electron_work,
            "electron_collision_heating_W":heating,"electron_pressure_work_identity_relative_defect":defect,
            "grid":[nr,nz],"temperature_eV":T,"physical_validation_established":False,
            "limitations":["isothermal warm electrons, cold ions","prescribed equilibrium requires unspecified balancing force",
              "closed normal electron fluid flux at active-domain boundaries","first-order pressure face closure",
              "no kinetic sheath or self-consistent equilibrium","no coupled warm radial eigenmode yet",
              "no full surface energy budget or physical validation"]}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("[saved]",out/"report.json")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--frequency-mhz",type=float,default=12.)
    parser.add_argument("--temperature-eV",type=float,help="Override T_e; zero gives a no-pressure control with identical fluid boundary closure")
    parser.add_argument("--nr",type=int,default=48)
    parser.add_argument("--nz",type=int,default=160)
    parser.add_argument("--output",default="results_warm_pilot")
    args=parser.parse_args()
    cfg=load_config(args.config);g=cfg["grid"]
    g["pml_r"]=max(2,round(g["pml_r"]*args.nr/g["Nr"]))
    g["pml_z"]=max(2,round(g["pml_z"]*args.nz/g["Nz"]))
    g.update(Nr=args.nr,Nz=args.nz)
    cfg["wave"]["frequency"]=args.frequency_mhz*1e6
    if args.temperature_eV is not None:
        cfg["plasma"]["T_e"]=args.temperature_eV
    solve(cfg,args.output)
if __name__=="__main__":
    main()
