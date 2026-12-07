"""Physics-resolution checks for the local cold-plasma model.

These checks do not modify the constitutive model. They identify cold-plasma
parallel dielectric-zero (Re(P)=0) transition layers that a cell-centred radial mesh cannot resolve.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, electron_mass, epsilon_0


def cold_plasma_parallel_p_zero_diagnostic(
    *,
    omega: float,
    n_peak: float,
    radius_m: float,
    profile: str,
    nu_en: float = 0.0,
    nu_in: float = 0.0,
    ion_mass: float = 1.67262192369e-27,
    ion_charge: int = 1,
    driven_dr_m: float | None = None,
    eigen_dr_m: float | None = None,
    minimum_cells: float = 6.0,
) -> dict:
    """Locate Re(P)=0 for the local cold Stix tensor and assess radial resolution.

    For the electron-density convention used by this solver, the real part of
    P vanishes at

        n_crit = eps0/e^2 / [1/(me*(omega^2+nu_e^2))
                              + Z/(mi*(omega^2+nu_i^2))].

    The returned density scale length is a resolution indicator, not a warm
    warm-plasma transition width. A local cold model is not regularized by Te.
    """
    values = (omega, n_peak, radius_m, nu_en, nu_in, ion_mass, minimum_cells)
    if not np.all(np.isfinite(np.asarray(values, dtype=float))):
        raise ValueError("Cold-plasma P-zero audit inputs must be finite")
    if omega <= 0 or n_peak <= 0 or radius_m <= 0 or ion_mass <= 0:
        raise ValueError("omega, n_peak, radius_m and ion_mass must be positive")
    if nu_en < 0 or nu_in < 0 or minimum_cells <= 0 or int(ion_charge) != ion_charge or ion_charge <= 0:
        raise ValueError("Invalid collision rate, ion charge or resolution threshold")
    z = int(ion_charge)
    denominator = (
        1.0 / (electron_mass * (omega * omega + nu_en * nu_en))
        + z / (ion_mass * (omega * omega + nu_in * nu_in))
    )
    n_critical = float(epsilon_0 / (elementary_charge**2 * denominator))
    result = {
        "model": "local_cold_stix",
        "feature": "parallel dielectric zero, Re(P)=0",
        "profile": str(profile).lower(),
        "critical_density_m3": n_critical,
        "status": "no_crossing",
        "p_zero_radius_m": None,
        "distance_to_edge_m": None,
        "density_scale_length_m": None,
        "driven_cells_per_scale": None,
        "eigenmode_cells_per_scale": None,
        "minimum_cells_required": float(minimum_cells),
        "resolved": True,
        "temperature_used": False,
    }
    if n_critical >= n_peak:
        return result

    kind = str(profile).lower()
    r_critical = None
    scale_length = None
    if kind == "parabolic":
        r_critical = radius_m * np.sqrt(max(0.0, 1.0 - n_critical / n_peak))
        gradient = 2.0 * n_peak * r_critical / (radius_m * radius_m)
        if gradient > 0:
            scale_length = n_critical / gradient
        result["status"] = "continuous_crossing"
    elif kind == "gaussian":
        edge_density = n_peak * np.exp(-4.0)
        if edge_density > n_critical:
            result["status"] = "truncated_edge_jump"
            result["resolved"] = False
            result["edge_density_before_cutoff_m3"] = float(edge_density)
            return result
        r_critical = 0.5 * radius_m * np.sqrt(np.log(n_peak / n_critical))
        gradient = 8.0 * r_critical * n_critical / (radius_m * radius_m)
        if gradient > 0:
            scale_length = n_critical / gradient
        result["status"] = "continuous_crossing"
    elif kind == "flat":
        result["status"] = "truncated_edge_jump"
        result["resolved"] = False
        result["edge_density_before_cutoff_m3"] = float(n_peak)
        return result
    else:
        result["status"] = "profile_not_assessed"
        result["resolved"] = False
        return result

    result["p_zero_radius_m"] = float(r_critical)
    result["distance_to_edge_m"] = float(radius_m - r_critical)
    result["density_scale_length_m"] = (
        float(scale_length) if scale_length is not None else None
    )
    if scale_length is None:
        result["resolved"] = False
        return result

    for key, spacing in (("driven_cells_per_scale", driven_dr_m),
                         ("eigenmode_cells_per_scale", eigen_dr_m)):
        if spacing is not None:
            spacing = float(spacing)
            if not np.isfinite(spacing) or spacing <= 0:
                raise ValueError(f"{key} spacing must be finite and positive")
            result[key] = float(scale_length / spacing)
    counts = [result[key] for key in ("driven_cells_per_scale", "eigenmode_cells_per_scale")
              if result[key] is not None]
    result["resolved"] = bool(counts and min(counts) >= minimum_cells)
    return result
