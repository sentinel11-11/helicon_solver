"""Independent response diagnostics, NOT a warm or multiharmonic FDFD solver.

Convention exp(+i omega t - i k.x); isothermal electron pressure,
stationary homogeneous equilibrium, cold ions. The Fourier tensor audit
retains the nonlinear dependence of epsilon on the full static B vector.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.constants import elementary_charge as e, electron_mass as me, epsilon_0
from main import load_config
from magnetic_system import build_magnetic_field_3d
from plasma import density_profile

def species_susceptibility(n, charge, mass, nu, omega, B, k, temperature_eV=0.):
    """Homogeneous linear momentum + continuity, with delta p=T delta n."""
    bx,by,bz=np.asarray(B,dtype=float)
    k=np.asarray(k,dtype=float)
    cross=np.array([[0.,-bz,by],[bz,0.,-bx],[-by,bx,0.]])
    A=(nu+1j*omega)*np.eye(3)+charge/mass*cross
    A=A-1j*temperature_eV*e/(mass*omega)*np.outer(k,k)
    return -1j*n*charge**2/(mass*omega*epsilon_0)*np.linalg.inv(A)

def dielectric(n, omega, B, k, plasma, warm=False):
    Z=int(plasma["ion_charge"])
    return (np.eye(3)+species_susceptibility(n,-e,me,float(plasma.get("nu_en",0)),omega,B,k,
                  float(plasma.get("T_e",0)) if warm else 0.)
            +species_susceptibility(n/Z,Z*e,float(plasma["ion_mass"]),
                                    float(plasma.get("nu_in",0)),omega,B,k))

def fourier_coefficients(tensor):
    """exp(+i*l*phi) coefficients for uniform samples phi in [0,2pi)."""
    return np.fft.fft(tensor,axis=0)/len(tensor)

def cusp_audit(config, z, radii, omega, nphi=64):
    p=config["plasma"]
    phi=np.arange(nphi)*2*np.pi/nphi
    c,s=np.cos(phi),np.sin(phi)
    rows=[]
    for r in radii:
        bx,by,bz,_=build_magnetic_field_3d(r*c,r*s,np.full(nphi,z),
                  p["magnetic_field"],float(p["B0"]),domain_length=float(p["length"]))
        B=np.stack((bx*c+by*s,-bx*s+by*c,bz),axis=-1)
        n=float(density_profile(np.array([r]),p["radius"],p["n_e_peak"],
                               p.get("profile","parabolic"),p.get("edge_scale_length_m"))[0])
        tensors=np.array([dielectric(n,omega,b,[0,0,0],p) for b in B])
        coeff=fourier_coefficients(tensors)
        norm0=float(np.linalg.norm(coeff[0]))
        rows.append({"r_m":r,"z_m":z,"density_m3":n,
                     "field_harmonic_magnitude_T":{str(l):float(np.linalg.norm(fourier_coefficients(B)[l])) for l in (0,4,-4,8,-8)},
                     "dielectric_harmonic_relative_to_l0":{str(l):float(np.linalg.norm(coeff[l])/max(norm0,1e-300)) for l in (0,4,-4,8,-8)},
                     "coupling_rule":"epsilon_l couples source harmonic m to m+l"})
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--frequency-mhz",type=float,default=12.)
    parser.add_argument("--output",default="response_audit.json")
    args=parser.parse_args()
    cfg=load_config(args.config);p=cfg["plasma"];w=2*np.pi*args.frequency_mhz*1e6
    warm=[]
    for n in (float(p["n_e_peak"]),1e16,1e14,1e12):
        for kr in (0.,100.,1000.,5000.):
            k=[kr,0.,25.]
            B=[0.,0.,float(p["B0"])]
            cold=dielectric(n,w,B,k,p)
            hot=dielectric(n,w,B,k,p,warm=True)
            warm.append({"n_m3":n,"k_rad_m":k,
                         "relative_tensor_change":float(np.linalg.norm(hot-cold)/np.linalg.norm(cold)),
                         "cold_epsilon_zz":[float(cold[2,2].real),float(cold[2,2].imag)],
                         "warm_epsilon_zz":[float(hot[2,2].real),float(hot[2,2].imag)]})
    report={"frequency_MHz":args.frequency_mhz,
            "warm_model":"homogeneous isothermal fluid, not inhomogeneous edge or sheath",
            "warm_response_in_rf_solver":False,
            "cusp_coupling_in_rf_solver":False,
            "warm_response":warm,
            "cusp_harmonics":cusp_audit(cfg,.3,[.016,.03,.034],w),
            "physical_validation_established":False}
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("[saved]",args.output)
if __name__=="__main__":
    main()
