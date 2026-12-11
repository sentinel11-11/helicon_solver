"""Frequency-independent diagnostics of the prescribed FDFD background.

The plots use the solver's actual cell-centered arrays, not separate analytic
approximations. Artificial axial continuation is shown but explicitly shaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from domain import axial_domain, physical_mask


def section_gaps(config):
    """Intervals between adjacent winding center coordinates, not wire edges."""
    spec = config["plasma"].get("magnetic_field", {})
    if spec.get("model") != "plmm_assembly":
        return []
    sol = spec.get("solenoid", {})
    intervals = []
    for w in sol.get("windings", []):
        first = float(w["first_turn_z_m"])
        last = first + (int(w["turn_count"])-1)*float(w["turn_spacing_m"])
        intervals.append((min(first,last), max(first,last)))
    if not intervals:
        intervals = [(float(s["z_start"]),float(s["z_end"]))
                     for s in sol.get("sections", [])
                     if "z_start" in s and "z_end" in s]
    intervals.sort()
    gaps = []
    if intervals:
        end = intervals[0][1]
        for lo,hi in intervals[1:]:
            if lo > end:
                gaps.append((end,lo))
            end = max(end,hi)
    return gaps


def _indices(axis, targets, allowed):
    candidates = np.flatnonzero(allowed)
    result = []
    for value in targets:
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Diagnostic coordinates must be finite and nonnegative")
        i = int(candidates[np.argmin(abs(axis[candidates]-value))])
        if i not in result:
            result.append(i)
    return result


def save_equilibrium(config, r, z, br, bz, ne, output, *, origin="solver_background", source_fingerprint=None):
    """Export static field/density from the supplied arrays on the solver grid."""
    r,z = np.asarray(r,float),np.asarray(z,float)
    br,bz,ne = (np.asarray(a,float) for a in (br,bz,ne))
    if (r.ndim != 1 or z.ndim != 1 or min(len(r),len(z)) < 2
            or np.any(np.diff(r)<=0) or np.any(np.diff(z)<=0)
            or any(a.shape != (len(r),len(z)) or not np.all(np.isfinite(a)) for a in (br,bz,ne))
            or np.any(ne<0)):
        raise ValueError("Invalid equilibrium grid or array data")
    dr,dz = float(r[1]-r[0]),float(z[1]-z[0])
    p,g = config["plasma"],config["grid"]
    a,L = float(p["radius"]),float(p["length"])
    lo,hi = axial_domain(config)
    if not (np.allclose(r,(np.arange(len(r))+.5)*dr,rtol=1e-8,atol=1e-12)
            and np.allclose(z,lo+(np.arange(len(z))+.5)*dz,rtol=1e-8,atol=1e-12)
            and np.isclose(dr*len(r),float(g["radial_extent"]))
            and np.isclose(dz*len(z),hi-lo)
            and (len(r),len(z))==(int(g["Nr"]),int(g["Nz"]))):
        raise ValueError("Equilibrium grid does not match configuration")
    geom_z = (z>=0)&(z<=L)
    if not np.any(geom_z):
        raise ValueError("No physical axial samples")
    b = np.hypot(br,bz)
    mask = physical_mask(config,r,z,dr,dz)
    settings = config.get("output",{})
    ri = _indices(r,[v for v in settings.get("equilibrium_r_positions_m",[0,.01,.02,.03]) if v<=r[-1]+dr/2],np.ones(len(r),bool))
    zi = _indices(z,[v for v in config.get("scan",{}).get("z_positions",[]) if v<=L],geom_z)
    if not ri: ri=[0]
    if not zi: zi=_indices(z,[.25*L,.5*L,.75*L],geom_z)
    gaps = section_gaps(config)
    antenna = config.get("antenna",{})
    az = float(antenna.get("z_position",0))
    ae = az+float(antenna.get("length",0))
    pr = float(g["radial_extent"])-int(g.get("pml_r",0))*dr
    pzl,pzr = lo+int(g.get("pml_z",0))*dz,hi-int(g.get("pml_z",0))*dz
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    dpi = int(settings.get("dpi",160))
    def mark_z(ax):
        for i,(l,h) in enumerate(gaps):
            if h>lo and l<hi:
                ax.axvspan(100*l,100*h,color="tab:gray",alpha=.14,label="Winding gap" if i==0 else None)
                ax.axvline(50*(l+h),color="0.35",ls="--",lw=.8)
        if ae>az:
            ax.axvspan(100*az,100*ae,color="tab:orange",alpha=.11,label="Antenna span")
        if lo<0: ax.axvspan(100*lo,0,color="tab:purple",alpha=.12,label="Axial buffer")
        if hi>L: ax.axvspan(100*L,100*hi,color="tab:purple",alpha=.12,label="Axial buffer" if lo>=0 else None)
        if pzl>lo: ax.axvspan(100*lo,100*pzl,facecolor="none",edgecolor="0.65",hatch="//",lw=0)
        if pzr<hi: ax.axvspan(100*pzr,100*hi,facecolor="none",edgecolor="0.65",hatch="//",lw=0)
        ax.set_xlim(100*lo,100*hi)
        ax.set_xlabel("z, cm")
    def axial(ax,arr,title,ylabel):
        for i in ri: ax.plot(z*100,arr[i],label=f"r = {r[i]*100:.3f} cm")
        mark_z(ax);ax.set_title(title);ax.set_ylabel(ylabel)
        ax.grid(alpha=.25);ax.legend(fontsize=8,loc="best",ncol=2)
    def radial(ax,arr,title,ylabel):
        for j in zi: ax.plot(r*100,arr[:,j],label=f"z = {z[j]*100:.3f} cm")
        ax.axvline(a*100,color="0.35",ls="--",lw=.9,label="Nominal plasma radius")
        if pr<float(g["radial_extent"]):
            ax.axvspan(pr*100,float(g["radial_extent"])*100,facecolor="none",edgecolor="0.65",hatch="//",lw=0)
        ax.set(xlabel="r, cm",ylabel=ylabel,title=title,xlim=(0,float(g["radial_extent"])*100))
        ax.grid(alpha=.25);ax.legend(fontsize=8,loc="best",ncol=2)
    def map_plot(fig,ax,arr,title,label,cmap):
        im=ax.pcolormesh(z*100,r*100,arr,shading="nearest",cmap=cmap)
        mark_z(ax)
        if p.get("radius_axial"):
            pts=np.asarray(p["radius_axial"]["points"],float)
            ax.plot(z[geom_z]*100,np.interp(z[geom_z],pts[:,0],pts[:,1])*100,"w--",lw=1)
        else:
            ax.axhline(a*100,color="white",ls="--",lw=1)
        if pr<float(g["radial_extent"]):
            ax.axhspan(pr*100,float(g["radial_extent"])*100,facecolor="none",edgecolor="0.65",hatch="//",lw=0)
        ax.set(ylabel="r, cm",title=title,ylim=(0,float(g["radial_extent"])*100))
        fig.colorbar(im,ax=ax,label=label)
    fig,ax=plt.subplots(3,2,figsize=(15,12),layout="constrained")
    try:
        axial(ax[0,0],b*1e3,"Static magnetic magnitude","|B0|, mT")
        axial(ax[0,1],ne,"Prescribed axial electron density","ne, m^-3")
        map_plot(fig,ax[1,0],b*1e3,"Static magnetic magnitude map","mT","viridis")
        map_plot(fig,ax[1,1],ne,"Prescribed electron density map","m^-3","plasma")
        radial(ax[2,0],b*1e3,"Radial magnetic profiles","|B0|, mT")
        radial(ax[2,1],ne,"Radial electron density profiles","ne, m^-3")
        fig.suptitle("FDFD prescribed equilibrium (not RF fields or self-consistent density)\nGray: winding-center gap | orange: antenna | purple: buffer | hatch: absorber")
        fig.savefig(out/"equilibrium_overview.png",dpi=dpi)
    finally:
        plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(12,10),layout="constrained")
    try:
        axial(ax[0],b*1e3,"Static magnetic magnitude","|B0|, mT")
        axial(ax[1],bz*1e3,"Signed axial static component","B0z, mT")
        axial(ax[2],br*1e3,"Signed radial static component","B0r, mT")
        fig.savefig(out/"static_magnetic_field.png",dpi=dpi)
    finally:
        plt.close(fig)
    # CSV contains actual cell centers and values, including region flags.
    with (out/"equilibrium_profiles.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["profile","r_m","z_m","B0_r_T","B0_z_T","B0_abs_T","ne_m3","physical_axial","outside_absorbers_and_buffer"])
        def row(kind,i,j):
            return [kind,r[i],z[j],br[i,j],bz[i,j],b[i,j],ne[i,j],int(geom_z[j]),int(mask[i,j])]
        for i in ri: writer.writerows(row("axial",i,j) for j in range(len(z)))
        for j in zi: writer.writerows(row("radial",i,j) for i in range(len(r)))
    meta={"origin":origin,"source_fingerprint":source_fingerprint,
          "config_sha256":hashlib.sha256(yaml.safe_dump(config,sort_keys=True).encode("utf-8")).hexdigest(),
          "magnetic_representation":p.get("magnetic_field",{}).get("representation","axisymmetric_average") if p.get("magnetic_field",{}).get("model")=="plmm_assembly" else p.get("magnetic_field",{}).get("model","uniform"),
          "density_profile":p.get("profile","parabolic"),"density_axial_model":p.get("density_axial",{}).get("model","uniform"),
          "density_is_prescribed":True,"density_map_configured":bool(p.get("density_map_csv")),
          "grid":[len(r),len(z)],"dr_m":dr,"dz_m":dz,"physical_length_m":L,
          "computational_z_bounds_m":[lo,hi],"winding_center_gaps_m":gaps,
          "sampled_r_m":r[ri].tolist(),"sampled_z_m":z[zi].tolist(),
          "near_axis_gap_samples":[{"requested_z_m":(l+h)/2,"sample_z_m":float(z[j]),"B0_abs_T":float(b[0,j]),"ne_m3":float(ne[0,j])}
                                  for l,h in gaps if 0<=(l+h)/2<=L
                                  for j in _indices(z,[(l+h)/2],geom_z)],
          "note":"Axial buffers are artificial edge continuations; plots do not establish physical validation."}
    (out/"equilibrium_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
    print("[equilibrium saved]",out/"equilibrium_overview.png",flush=True)
    return meta


def save_solver_equilibrium(solver, output, *, source_fingerprint=None):
    bg=solver.background
    return save_equilibrium(solver.cfg,solver.r,solver.z,bg.B_r,bg.B_z,bg.n_e,output,
                            source_fingerprint=source_fingerprint)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--case",help="Use actual arrays from an existing case archive instead of recomputing background")
    parser.add_argument("--output",help="Override destination directory")
    args=parser.parse_args()
    if args.case:
        case=Path(args.case)
        cfg=yaml.safe_load((case/"case_config.yaml").read_text(encoding="utf-8-sig"))
        metadata=json.loads((case/"fields_metadata.json").read_text(encoding="utf-8"))
        digest=hashlib.sha256(yaml.safe_dump(cfg,sort_keys=True).encode("utf-8")).hexdigest()
        if digest!=metadata["config_sha256"]:
            raise ValueError("Archived fields configuration hash mismatch")
        with np.load(case/"fields.npz",allow_pickle=False) as data:
            save_equilibrium(cfg,data["r"],data["z"],data["B0_r"],data["B0_z"],data["ne"],args.output or case,
                             origin="archived_fields",source_fingerprint=metadata.get("source_fingerprint"))
    else:
        from main import load_config
        from solver import HeliconSolver
        cfg=load_config(args.config)
        # Background, no matrix assembly or RF solve.
        solver=HeliconSolver(cfg,build_operator=False)
        out=Path(args.output or cfg["output"]["results_dir"])
        if not out.is_absolute() and not args.output:
            out=Path(args.config).resolve().parent/out
        save_solver_equilibrium(solver,out)


if __name__=="__main__":
    main()
