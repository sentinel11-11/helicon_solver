"""Axial spectrum of the implemented current, not a directional power prediction."""
import argparse
import csv
from pathlib import Path
import numpy as np
from main import load_config
from domain import axial_domain
from antenna_sources import closed_half_helix

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--output",default="antenna_spectrum.csv")
    args=parser.parse_args()
    cfg=load_config(args.config);g=cfg["grid"];a=cfg["antenna"]
    if a["type"]!="closed_half_helix_two_arm":
        raise ValueError("This audit supports the closed half-helix source")
    lo,hi=axial_domain(cfg)
    dr=float(g["radial_extent"])/int(g["Nr"])
    dz=(hi-lo)/int(g["Nz"])
    r=(np.arange(int(g["Nr"]))+.5)*dr
    z=lo+(np.arange(int(g["Nz"]))+.5)*dz
    ks=np.linspace(-150,150,601)
    basis=np.exp(1j*ks[:,None]*(z[None,:]-float(a["z_position"])))
    # Fourier spectrum with exp(-ikz z) convention; no propagation inferred.
    with Path(args.output).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["handedness","m","kz_rad_m","Jz_spectral_norm","Jphi_spectral_norm"])
        for hand in ("right","left"):
            for m in (-1,1):
                result=closed_half_helix(r,z,float(a["radius_m"]),
                    max(float(a["radial_width_m"]),.5*dr),float(a["z_position"]),float(a["length"]),
                    current_density=float(a["current_density"]),m=m,handedness=hand,
                    end_smoothing=float(a["end_smoothing_m"]),
                    axial_order=int(cfg["solver"].get("axial_derivative_order",1)),
                    axial_direction=float(a.get("axial_direction",1)))
                # The source constructor returns Jr,Jphi,Jz and charge defect.
                jr,jphi,jz=result[:3]
                norm=lambda J: np.sqrt(np.sum((r*dr)[None,:]*abs((basis@J.T)*dz)**2,axis=1))
                pz,pp=norm(jz),norm(jphi)
                writer.writerows((hand,m,k,x,y) for k,x,y in zip(ks,pz,pp))
                print(f"{hand} m={m}: Jz spectral peak k={ks[np.argmax(pz)]:g} rad/m")
    print("[saved]",args.output)
if __name__=="__main__":
    main()
