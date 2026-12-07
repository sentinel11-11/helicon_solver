"""Physics-resolution checks for the local cold-plasma model.

These diagnostics do not modify the constitutive tensor. They locate the
parallel dielectric transition Re(P)=0 and compare its density scale length
with the numerical mesh and selected electron thermal scales.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, electron_mass, epsilon_0

from plasma import parabolic_exponential_edge_parameters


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
    edge_scale_length_m: float | None = None,
    radial_limit_m: float | None = None,
    minimum_pml_clearance_cells: float = 6.0,
    temperature_eV: float | None = None,
    B0: float | None = None,
) -> dict:
    """Locate Re(P)=0 and assess numerical and thermal length scales.

    For the electron-density convention used by this solver, the real part of
    the cold Stix P element vanishes at

        n_crit = eps0/e^2 / [1/(me*(omega^2+nu_e^2))
                              + Z/(mi*(omega^2+nu_i^2))].

    temperature_eV and B0 are used only to report Debye/Larmor scales. They do
    not enter or regularize the local cold-plasma dielectric tensor. For the
    parabolic_exponential_edge profile, edge_scale_length_m is the exponential
    e-folding length of a C1-matched tail; it is a sensitivity parameter, not
    a measured PLM-M value.
    """
    optional = [value for value in (
        edge_scale_length_m, radial_limit_m, minimum_pml_clearance_cells,
        temperature_eV, B0
    ) if value is not None]
    values = (omega, n_peak, radius_m, nu_en, nu_in, ion_mass, minimum_cells, *optional)
    if not np.all(np.isfinite(np.asarray(values, dtype=float))):
        raise ValueError("Cold-plasma P-zero audit inputs must be finite")
    if omega <= 0 or n_peak <= 0 or radius_m <= 0 or ion_mass <= 0:
        raise ValueError("omega, n_peak, radius_m and ion_mass must be positive")
    if (nu_en < 0 or nu_in < 0 or minimum_cells <= 0
            or int(ion_charge) != ion_charge or ion_charge <= 0):
        raise ValueError("Invalid collision rate, ion charge or resolution threshold")
    if radial_limit_m is not None and radial_limit_m <= 0:
        raise ValueError("radial_limit_m must be positive")
    if minimum_pml_clearance_cells <= 0:
        raise ValueError("minimum_pml_clearance_cells must be positive")
    if temperature_eV is not None and temperature_eV < 0:
        raise ValueError("temperature_eV must be nonnegative")
    if B0 is not None and B0 < 0:
        raise ValueError("B0 must be nonnegative")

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
        "distance_to_reference_radius_m": None,
        "density_scale_length_m": None,
        "edge_transition_radius_m": None,
        "edge_transition_density_m3": None,
        "driven_cells_per_scale": None,
        "eigenmode_cells_per_scale": None,
        "minimum_cells_required": float(minimum_cells),
        "radial_limit_m": float(radial_limit_m) if radial_limit_m is not None else None,
        "p_zero_inside_radial_limit": None,
        "p_zero_to_radial_pml_clearance_m": None,
        "p_zero_to_radial_pml_clearance_cells": None,
        "p_zero_has_pml_clearance": None,
        "minimum_pml_clearance_cells": float(minimum_pml_clearance_cells),
        "resolved": True,
        "temperature_used_in_dielectric": False,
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
    elif kind == "parabolic_exponential_edge":
        if edge_scale_length_m is None or edge_scale_length_m <= 0:
            raise ValueError(
                "edge_scale_length_m is required and must be positive for "
                "parabolic_exponential_edge"
            )
        r_join, n_join = parabolic_exponential_edge_parameters(
            radius_m, n_peak, edge_scale_length_m
        )
        result["edge_transition_radius_m"] = r_join
        result["edge_transition_density_m3"] = n_join
        if n_critical >= n_join:
            r_critical = radius_m * np.sqrt(max(0.0, 1.0 - n_critical / n_peak))
            gradient = 2.0 * n_peak * r_critical / (radius_m * radius_m)
            if gradient > 0:
                scale_length = n_critical / gradient
        else:
            r_critical = r_join + edge_scale_length_m * np.log(n_join / n_critical)
            scale_length = float(edge_scale_length_m)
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
    result["distance_to_reference_radius_m"] = float(radius_m - r_critical)
    result["density_scale_length_m"] = (
        float(scale_length) if scale_length is not None else None
    )
    if radial_limit_m is not None:
        clearance = float(radial_limit_m - r_critical)
        result["p_zero_inside_radial_limit"] = bool(clearance > 0.0)
        result["p_zero_to_radial_pml_clearance_m"] = clearance
        clearance_spacing = driven_dr_m if driven_dr_m is not None else eigen_dr_m
        if clearance_spacing is not None:
            clearance_cells = clearance / float(clearance_spacing)
            result["p_zero_to_radial_pml_clearance_cells"] = float(clearance_cells)
            result["p_zero_has_pml_clearance"] = bool(
                clearance_cells >= minimum_pml_clearance_cells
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
    inside_domain = (
        result["p_zero_inside_radial_limit"] is not False
        and result["p_zero_has_pml_clearance"] is not False
    )
    result["resolved"] = bool(counts and min(counts) >= minimum_cells and inside_domain)

    # These are scale comparisons only. They are not a warm/kinetic correction
    # to the constitutive tensor and are not, by themselves, a validity theorem.
    if temperature_eV is not None and temperature_eV > 0:
        thermal_energy = float(temperature_eV) * elementary_charge
        debye_length = float(np.sqrt(
            epsilon_0 * thermal_energy / (n_critical * elementary_charge**2)
        ))
        thermal_speed = float(np.sqrt(2.0 * thermal_energy / electron_mass))
        result["debye_length_m"] = debye_length
        result["electron_thermal_speed_m_s"] = thermal_speed
        result["debye_to_gradient_scale_ratio"] = float(debye_length / scale_length)
        if B0 is not None and B0 > 0:
            omega_ce = elementary_charge * float(B0) / electron_mass
            larmor_radius = thermal_speed / omega_ce
            result["electron_larmor_radius_m"] = float(larmor_radius)
            result["larmor_to_gradient_scale_ratio"] = float(larmor_radius / scale_length)
        if nu_en > 0:
            mean_free_path = thermal_speed / float(nu_en)
            result["electron_mean_free_path_m"] = float(mean_free_path)
            result["mean_free_path_to_gradient_scale_ratio"] = float(mean_free_path / scale_length)
        result["thermal_scales_are_diagnostic_only"] = True

    return result
