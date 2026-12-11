"""Recheck an archived numerical field; never overwrite original results."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from wave_analysis import analyze_axial_wave,wave_result_report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",required=True)
    args=parser.parse_args()
    root=Path(args.case)
    cfg=yaml.safe_load((root/"case_config.yaml").read_text(encoding="utf-8-sig"))
    metadata=json.loads((root/"fields_metadata.json").read_text(encoding="utf8"))
    status=json.loads((root/"field_result.json").read_text(encoding="utf8"))
    digest=hashlib.sha256(yaml.safe_dump(cfg,sort_keys=True).encode("utf8")).hexdigest()
    if digest!=metadata["config_sha256"] or metadata["source_fingerprint"]!=status["fingerprint"] or not status["numerical_field_converged"]:
        raise ValueError("Archived fields, config and convergence metadata do not agree")
    with np.load(root/"fields.npz",allow_pickle=False) as data:
        r,z=data["r"],data["z"]
        B=tuple(data[k] for k in ("B_r","B_phi","B_z"))
        E=tuple(data[k] for k in ("E_r","E_phi","E_z"))
        H=tuple(data[k] for k in ("H_r","H_phi","H_z"))
        mask=data["physical_mask"]
    if tuple(metadata["grid"])!=(len(r),len(z)):
        raise ValueError("Archived grid metadata mismatch")
    s=SimpleNamespace(cfg=cfg,r=r,z=z,dz=float(z[1]-z[0]),dr=float(r[1]-r[0]),
        r0=float(cfg["plasma"]["radius"]),L=float(cfg["plasma"]["length"]),
        _solved=True,compute_magnetic_field=lambda:B)
    fit=analyze_axial_wave(s)
    report=wave_result_report(fit,r)
    report.update(source_fingerprint=status["fingerprint"],frequency_Hz=cfg["wave"]["frequency"],
                  numerical_field_converged=True,reanalysis_only=True)
    sz=.5*np.real(E[0]*H[1].conj()-E[1]*H[0].conj())
    report["sections"]=[]
    for target in cfg.get("scan",{}).get("z_positions",[]):
        j=int(np.argmin(abs(z-target)))
        if np.any(mask[:,j]):
            report["sections"].append({"z_m":float(z[j]),
                "signed_plus_z_power_W":float(2*np.pi*s.dr*np.sum(r*sz[:,j]*mask[:,j]))})
    path=root/"wave_analysis_rechecked.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("[saved]",path)
    print("accepted:",report["accepted"],"purity:",report["purity"],"reason:",report["rejection_reasons"])
if __name__=="__main__":
    main()
