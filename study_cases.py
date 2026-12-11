"""Generate separate, explicitly provisional PLM-M study configurations."""
from pathlib import Path
import argparse
import copy
import math
import yaml
from main import load_config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--frequency-mhz", type=float, default=12.)
    parser.add_argument("--output", default="study_configs")
    parser.add_argument("--extended-length-m", type=float)
    parser.add_argument("--radial-extent-m", type=float)
    parser.add_argument("--expansion-start-m", type=float)
    parser.add_argument("--expanded-plasma-radius-m", type=float)
    parser.add_argument("--exit-density-factor", type=float)
    parser.add_argument("--quartz-inner-m", type=float)
    parser.add_argument("--quartz-outer-m", type=float)
    parser.add_argument("--quartz-epsilon-r", type=float)
    parser.add_argument("--quartz-loss-tangent", type=float, default=0.)
    args = parser.parse_args()
    base = load_config(args.config)
    if not math.isfinite(args.frequency_mhz) or args.frequency_mhz <= 0:
        parser.error("frequency must be positive")
    f = args.frequency_mhz*1e6
    base["wave"].update(frequency=f, frequencies=[f], m_mode=1, m_modes=[1])
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    def save(name, c):
        c["output"].update(results_dir=str(root/name/"results"), save_fields_npz=True)
        path = root/(name+".yaml")
        path.write_text(yaml.safe_dump(c,sort_keys=False),encoding="utf-8")
        print(f"python run_all.py --config {path} --frequencies {args.frequency_mhz:g}")
    c = copy.deepcopy(base)
    c["plasma"]["profile"] = "parabolic"
    c["plasma"].pop("edge_scale_length_m",None)
    base = c
    save("control",copy.deepcopy(base))
    # m=-1 and +1 are separate harmonics of the same real antenna geometry.
    # Their power must not be interpreted as a phase-sign proxy.
    for handedness in ("right","left"):
        c = copy.deepcopy(base)
        c["antenna"]["handedness"] = handedness
        c["wave"]["m_modes"] = [-1,1]
        save("antenna_"+handedness,c)
    # Approximate center 0.495 m from Fig. 2.2, preserve selected 0.1 m length.
    c = copy.deepcopy(base)
    c["antenna"]["z_position"] = .495-.5*float(c["antenna"]["length"])
    save("antenna_document_center_estimate",c)
    for width in (.25,.5,1.,1.4,1.5,2.):
        c=copy.deepcopy(base)
        c["plasma"].update(profile="parabolic_exponential_edge",edge_scale_length_m=width*1e-3)
        save("edge_"+str(width).replace(".","p")+"mm",c)
    if args.extended_length_m is not None:
        c=copy.deepcopy(base)
        length=args.extended_length_m
        if not math.isfinite(length) or length <= .848:
            parser.error("extended physical length must include the last auxiliary turn at .848 m")
        p,g=c["plasma"],c["grid"]
        old_dz=(float(p["length"])+float(c.get("domain",{}).get("axial_buffer_after_m",0))+
                float(c.get("domain",{}).get("axial_buffer_before_m",0)))/int(g["Nz"])
        p["length"]=length
        g["Nz"]=math.ceil((length+float(c.get("domain",{}).get("axial_buffer_after_m",0))+
                          float(c.get("domain",{}).get("axial_buffer_before_m",0)))/old_dz)
        if args.radial_extent_m is not None:
            dr=float(g["radial_extent"])/int(g["Nr"])
            if not math.isfinite(args.radial_extent_m) or args.radial_extent_m <= float(p["radius"]):
                parser.error("invalid radial extent")
            g["radial_extent"]=args.radial_extent_m
            g["Nr"]=math.ceil(args.radial_extent_m/dr)
            g["dispersion_Nr"]=g["Nr"]
        c["antenna"]["z_position"]=.495-.5*float(c["antenna"]["length"])
        expansion=(args.expansion_start_m,args.expanded_plasma_radius_m,args.exit_density_factor)
        if any(v is not None for v in expansion):
            if any(v is None for v in expansion):
                parser.error("provide expansion start, terminal radius and exit density factor")
            za,ra,na=expansion
            if not (0<za<length and 0<ra<float(g["radial_extent"]) and na>=0):
                parser.error("invalid prescribed expansion parameters")
            p["radius_axial"]={"points":[[0.,float(p["radius"])],[za,float(p["radius"])],[length,ra]]}
            p["density_axial"]={"model":"points","points":[[0.,1.],[za,1.],[length,na]]}
        quartz=(args.quartz_inner_m,args.quartz_outer_m,args.quartz_epsilon_r)
        if any(v is not None for v in quartz):
            if any(v is None for v in quartz):
                parser.error("provide both quartz radii and epsilon-r")
            inner,outer,eps=quartz
            if not float(p["radius"]) <= inner < outer < float(g["radial_extent"]) or eps < 1:
                parser.error("invalid quartz geometry")
            c.setdefault("materials",{}).setdefault("layers",[]).append(dict(
                inner_radius_m=inner,outer_radius_m=outer,epsilon_r=eps,
                loss_tangent=args.quartz_loss_tangent,z_start_m=.42,z_end_m=.84))
        c["study_status"]="illustrative extended geometry; density/radius extension not measured; no resolved expansion chamber wall"
        save("extended_provisional",c)
if __name__=="__main__":
    main()
