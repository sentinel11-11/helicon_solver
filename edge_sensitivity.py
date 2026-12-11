"""Inspect parametric plasma-edge profiles without solving the RF field.

The default widths are exploratory numerical cases, not measured PLM-M values.
This script exports radial density/Re(P)/Im(P) curves and a cold-model audit.
It does not claim that a smooth density profile regularizes the cold Stix model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import elementary_charge, electron_mass, epsilon_0

from main import load_config
from plasma import density_profile
from physics_audit import cold_plasma_parallel_p_zero_diagnostic


def cold_parallel_P(density, omega, plasma):
    density = np.asarray(density, dtype=float)
    z = int(plasma.get("ion_charge", 1))
    ion_mass = float(plasma["ion_mass"])
    nu_e = float(plasma.get("nu_en", 0.0))
    nu_i = float(plasma.get("nu_in", 0.0))
    omega_pe2 = density * elementary_charge**2 / (epsilon_0 * electron_mass)
    omega_pi2 = density * z * elementary_charge**2 / (epsilon_0 * ion_mass)
    return (
        1.0
        - omega_pe2 / (omega * (omega - 1j * nu_e))
        - omega_pi2 / (omega * (omega - 1j * nu_i))
    )


def run(config_path, widths_mm, output_path, radial_points=2400, frequency_mhz=None):
    config = load_config(config_path)
    plasma = config["plasma"]
    grid = config["grid"]
    frequency = float(config["wave"]["frequency"]) if frequency_mhz is None else float(frequency_mhz)*1e6
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Frequency must be positive")
    omega = 2.0 * np.pi * frequency
    radius = float(plasma["radius"])
    n_peak = float(plasma["n_e_peak"])
    extent = float(grid["radial_extent"])
    nr = int(grid["Nr"])
    radial_pml = int(grid.get("pml_r", 0))
    radial_limit = extent * (1.0 - radial_pml / nr)
    dr = extent / nr
    r = np.linspace(0.0, extent, int(radial_points))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)

    cases = []
    baseline_profile = str(plasma.get("profile", "parabolic"))
    baseline_edge = plasma.get("edge_scale_length_m")
    cases.append((baseline_profile, baseline_edge, "configured baseline"))
    for width_mm in widths_mm:
        width_m = float(width_mm) * 1.0e-3
        cases.append(("parabolic_exponential_edge", width_m, f"edge {width_mm:g} mm"))

    curve_rows = []
    audit_rows = []
    fig, (ax_n, ax_p) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for profile, edge_scale, label in cases:
        density = density_profile(
            r, radius, n_peak, profile,
            edge_scale_length_m=edge_scale,
        )
        dielectric_p = cold_parallel_P(density, omega, plasma)
        edge_audit = cold_plasma_parallel_p_zero_diagnostic(
            omega=omega,
            n_peak=n_peak,
            radius_m=radius,
            profile=profile,
            nu_en=float(plasma.get("nu_en", 0.0)),
            nu_in=float(plasma.get("nu_in", 0.0)),
            ion_mass=float(plasma["ion_mass"]),
            ion_charge=int(plasma.get("ion_charge", 1)),
            driven_dr_m=dr,
            eigen_dr_m=extent / int(grid.get("dispersion_Nr", nr)),
            minimum_cells=6.0,
            edge_scale_length_m=edge_scale,
            radial_limit_m=radial_limit,
            temperature_eV=float(plasma.get("T_e", 0.0)),
            B0=float(plasma.get("B0", 0.0)),
        )
        for ri, ni, pi in zip(r, density, dielectric_p):
            curve_rows.append({
                "case": label,
                "profile": profile,
                "edge_scale_length_mm": "" if edge_scale is None else float(edge_scale) * 1000.0,
                "r_m": float(ri),
                "n_e_m3": float(ni),
                "Re_P": float(pi.real),
                "Im_P": float(pi.imag),
            })
        audit_rows.append({
            "case": label,
            "profile": profile,
            "edge_scale_length_mm": "" if edge_scale is None else float(edge_scale) * 1000.0,
            **edge_audit,
        })

        ax_n.semilogy(r * 1000.0, np.maximum(density / n_peak, 1.0e-16), label=label)
        ax_p.plot(r * 1000.0, dielectric_p.real, label=label)
        if edge_audit["p_zero_radius_m"] is not None:
            ax_p.axvline(edge_audit["p_zero_radius_m"] * 1000.0, linestyle=":", alpha=0.45)

    ax_n.axvline(radius * 1000.0, color="black", linestyle="--", linewidth=0.9,
                 label="reference radius")
    ax_n.axvline(radial_limit * 1000.0, color="grey", linestyle="--", linewidth=0.9,
                 label="radial PML start")
    ax_n.set_ylabel("n_e / n_peak")
    ax_n.set_title("Parameterized radial density profiles")
    ax_n.grid(True, which="both", alpha=0.25)
    ax_n.legend(fontsize=8)

    ax_p.axhline(0.0, color="black", linewidth=0.9)
    ax_p.axvline(radius * 1000.0, color="black", linestyle="--", linewidth=0.9)
    ax_p.axvline(radial_limit * 1000.0, color="grey", linestyle="--", linewidth=0.9)
    ax_p.set_xlabel("r, mm")
    ax_p.set_ylabel("Re(P), local cold Stix")
    ax_p.set_yscale("symlog", linthresh=1.0)
    ax_p.grid(True, which="both", alpha=0.25)
    ax_p.legend(fontsize=8)
    fig.tight_layout()
    figure_path = output / "edge_profiles_and_ReP.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    curve_path = output / "edge_profiles.csv"
    with curve_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    audit_path = output / "edge_audit.json"
    payload = {
        "frequency_Hz": frequency,
        "reference_radius_m": radius,
        "radial_non_pml_limit_m": radial_limit,
        "radial_grid_spacing_m": dr,
        "edge_widths_mm_are_exploratory_not_measured": [float(x) for x in widths_mm],
        "interpretation": (
            "The edge scale is an assumed sensitivity parameter. The exponential "
            "tail changes the equilibrium density only; the RF tensor remains local "
            "cold Stix. Debye/Larmor values are scale diagnostics, not a warm-plasma correction."
        ),
        "cases": audit_rows,
    }
    audit_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[saved] {figure_path}")
    print(f"[saved] {curve_path}")
    print(f"[saved] {audit_path}")
    for item in audit_rows:
        rcrit = item.get("p_zero_radius_m")
        scale = item.get("density_scale_length_m")
        cells = item.get("driven_cells_per_scale")
        pml_clearance = item.get("p_zero_to_radial_pml_clearance_cells")
        inside = item.get("p_zero_inside_radial_limit")
        rcrit_text = "n/a" if rcrit is None else f"{rcrit*1000:.3f} mm"
        scale_text = "n/a" if scale is None else f"{scale*1000:.3g} mm"
        cells_text = "n/a" if cells is None else f"{cells:.2f}"
        clearance_text = "n/a" if pml_clearance is None else f"{pml_clearance:.2f}"
        print(
            f"[edge] {item['case']}: r(Re(P)=0)={rcrit_text}, "
            f"L_n={scale_text}, cells/L_n={cells_text}, "
            f"cells_to_PML={clearance_text}, inside_non_PML={inside}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export density and cold-Stix edge sensitivity diagnostics"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results_edge_sensitivity")
    parser.add_argument(
        "--widths-mm",
        default="0.25,0.5,1.0,1.4,1.5,2.0",
        help="Exploratory exponential e-folding lengths in mm; not measured values",
    )
    parser.add_argument("--radial-points", type=int, default=2400)
    parser.add_argument("--frequency-mhz", type=float, help="Override the configured wave.frequency")
    args = parser.parse_args()
    widths = [float(value) for value in args.widths_mm.split(",") if value.strip()]
    if not widths or any(not np.isfinite(value) or value <= 0 for value in widths):
        raise SystemExit("--widths-mm must contain positive comma-separated values")
    run(args.config, widths, args.output, radial_points=args.radial_points, frequency_mhz=args.frequency_mhz)
