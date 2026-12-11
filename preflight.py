from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from domain import axial_domain
from physics_audit import cold_plasma_parallel_p_zero_diagnostic


@dataclass(frozen=True)
class PreflightReport:
    unknowns: int
    grid: tuple[int, int]
    method: str
    frequency_count: int
    mode_count: int
    warnings: tuple[str, ...]

    @property
    def run_count(self) -> int:
        return self.frequency_count * self.mode_count


def validate_project_config(config: dict[str, Any]) -> PreflightReport:
    required = ("plasma", "wave", "grid", "solver", "antenna", "output")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing required sections: {', '.join(missing)}")

    p = config["plasma"]
    g = config["grid"]
    w = config["wave"]
    s = config["solver"]
    for key in ("radial_derivative_order", "axial_derivative_order"):
        if s.get(key, 1) not in (1, 2):
            raise ValueError(f"solver.{key} must be 1 or 2")
    axis_method = str(s.get("axis_regularization", "legacy"))
    if s.get("radial_pencil_scaling", "equilibrated") not in ("none", "equilibrated"):
        raise ValueError("solver.radial_pencil_scaling must be none or equilibrated")
    if axis_method not in ("legacy", "coupled_m1"):
        raise ValueError("solver.axis_regularization must be legacy or coupled_m1")
    ant = config["antenna"]
    nr, nz = int(g["Nr"]), int(g["Nz"])
    if nr < 8 or nz < 16:
        raise ValueError("grid.Nr must be >= 8 and grid.Nz must be >= 16")
    a = float(p["radius"])
    length = float(p["length"])
    extent = float(g["radial_extent"])
    z_min, z_max = axial_domain(config)
    pml_formulation = str(config.get("boundary", {}).get("pml_formulation", "legacy_stretched"))
    if pml_formulation not in ("legacy_stretched", "tensor", "passive_absorber"):
        raise ValueError("Unknown boundary.pml_formulation")
    if pml_formulation == "passive_absorber":
        conductivity = float(config["boundary"].get("absorber_conductivity_S_m", 0.0))
        if not np.isfinite(conductivity) or conductivity <= 0:
            raise ValueError("Passive absorber requires positive boundary.absorber_conductivity_S_m")
    if not (0 < a < extent and length > 0):
        raise ValueError("Expected 0 < plasma.radius < grid.radial_extent and plasma.length > 0")
    radial_pml = int(g["pml_r"])
    axial_pml = int(g["pml_z"])
    if not (0 <= radial_pml < nr // 2 and 0 <= axial_pml < nz // 2):
        raise ValueError("PML cell counts exceed the allowed grid dimensions")
    modal_nr = int(g.get("dispersion_Nr", nr))
    modal_layer = int(g.get("dispersion_pml_r", max(4, round(radial_pml * modal_nr / nr))))
    if modal_nr < 16 or not 0 <= modal_layer < modal_nr // 2 or extent * (1 - modal_layer / modal_nr) <= a:
        raise ValueError("Invalid radial eigenmode grid or absorber overlapping the plasma")
    if extent * (1.0 - radial_pml / nr) <= a:
        raise ValueError("The radial PML overlaps the plasma radius")
    frequencies = w.get("frequencies") or ([w["frequency"]] if "frequency" in w else [])
    modes = w.get("m_modes", [w.get("m_mode", 0)])
    if not frequencies or any(not np.isfinite(float(f)) or float(f) <= 0 for f in frequencies):
        raise ValueError("wave.frequencies must contain strictly positive frequencies")
    if not modes or any(int(mode) != float(mode) for mode in modes):
        raise ValueError("wave.m_modes must contain integer azimuthal indices")
    method = str(s.get("method", "auto")).lower()
    if method not in ("direct", "auto", "gmres", "bicgstab"):
        raise ValueError(f"Unsupported solver.method: {method}")
    if not np.isfinite(float(s.get("tol", 1e-6))) or float(s.get("tol", 1e-6)) <= 0:
        raise ValueError("solver.tol must be finite and positive")
    qep_tolerance = float(s.get("eigenmode_max_qep_residual", 1e-7))
    if not np.isfinite(qep_tolerance) or qep_tolerance <= 0:
        raise ValueError("solver.eigenmode_max_qep_residual must be finite and positive")
    if float(p.get("n_e_peak", 0.0)) <= 0 or float(p.get("ion_mass", 0.0)) <= 0:
        raise ValueError("Electron density and ion mass must be positive")
    antenna_length = float(ant.get("active_length_m", ant.get("length", 0.0)))
    if antenna_length <= 0 or float(ant["z_position"]) < 0:
        raise ValueError("Invalid antenna placement")
    if float(ant.get("turns", 1.0)) <= 0:
        raise ValueError("antenna.turns must be positive")
    if str(ant.get("handedness", "right")).lower() not in {
        "right", "right_handed", "правое", "правая", "+1", "1",
        "left", "left_handed", "левое", "левая", "-1",
    }:
        raise ValueError("antenna.handedness must be right or left")
    if float(ant["z_position"]) + antenna_length >= length:
        raise ValueError("The antenna must end before the axial domain boundary")
    feed = ant.get("feed_leads", {})
    if feed is True:
        feed = {}
    if feed:
        if not isinstance(feed, dict):
            raise ValueError("antenna.feed_leads must be a mapping or false")
        if bool(feed.get("enabled", True)):
            feed_length = float(feed.get("length_m", 0.020915))
            if feed_length <= 0 or float(ant["z_position"]) - feed_length < 0:
                raise ValueError("Antenna feed leads must remain inside the axial domain")
    antenna_type = str(ant.get("type", "helical")).lower()
    if antenna_type == "closed_half_helix_two_arm":
        if any(int(m)%2==0 for m in modes):
            raise ValueError("Closed half-helix control supports nonzero odd azimuthal modes only")
        if not np.isclose(float(ant.get('turns',.5)),.5) or ant.get('feed_leads') or ant.get('enforce_current_continuity',False):
            raise ValueError("Closed half-helix control requires turns=0.5 and no separate feed/projection")
        smooth=float(ant.get('end_smoothing_m',.006))
        if not np.isfinite(smooth) or not 0<smooth<antenna_length/2:
            raise ValueError("Invalid closed half-helix end smoothing")
    if antenna_type in {"right_half_helix_two_arm", "two_arm_half_helix"}:
        if int(ant.get("arm_count", 2)) != 2:
            raise ValueError("Two-arm half-helix source requires antenna.arm_count=2")
        if float(ant.get("arm_imbalance", 0.05)) < 0:
            raise ValueError("antenna.arm_imbalance must be nonnegative")
    radius = float(ant.get("radius_m", float(ant.get("radius_factor", 0.8)) * a))
    if not 0 < radius < extent:
        raise ValueError("Antenna radius must be inside the computational domain")
    axial_step = (z_max - z_min) / nz
    antenna_start = float(ant["z_position"])
    if (antenna_start < z_min + axial_pml * axial_step
            or antenna_start + antenna_length > z_max - axial_pml * axial_step):
        raise ValueError("The active antenna overlaps the axial absorber. Adjust the domain or antenna position.")

    given_width = float(ant.get("radial_width_m", 0.0))
    if given_width < 0:
        raise ValueError("Antenna radial width must not be negative")
    width = max(given_width, 0.5 * extent / nr)
    if radius + 3 * width >= extent * (1.0 - radial_pml / nr):
        raise ValueError("Antenna radial source overlaps the PML")

    for name in ('kz_fit_min_cycles','kz_fit_max_rad_m','kz_fit_max_alpha_m_inv'):
        if name in s and (not np.isfinite(float(s[name])) or float(s[name]) <= 0):
            raise ValueError(f"solver.{name} must be finite and positive")
    purity=float(s.get('kz_fit_min_purity',.85))
    if not np.isfinite(purity) or not 0 < purity <= 1:
        raise ValueError('solver.kz_fit_min_purity must be in (0, 1]')
    solenoid=p.get('magnetic_field',{}).get('solenoid',{})
    for section in solenoid.get('sections',[]):
        quadrature=section.get('axial_quadrature',solenoid.get('axial_quadrature','gauss_legendre'))
        if quadrature not in ('gauss_legendre','legacy_equal_endpoints'):
            raise ValueError('Unknown solenoid axial_quadrature')

    unknowns = 3 * nr * nz
    warnings = []
    profile = str(p.get("profile", "parabolic")).lower()
    edge_scale_length_m = p.get("edge_scale_length_m")
    supported_profiles = {"parabolic", "flat", "gaussian", "parabolic_exponential_edge"}
    if profile not in supported_profiles:
        raise ValueError(f"Unsupported plasma.profile: {profile}")
    if profile == "parabolic_exponential_edge":
        if edge_scale_length_m is None:
            raise ValueError(
                "plasma.edge_scale_length_m is required for "
                "plasma.profile=parabolic_exponential_edge"
            )
        edge_scale_length_m = float(edge_scale_length_m)
        if not np.isfinite(edge_scale_length_m) or not 0 < edge_scale_length_m < a:
            raise ValueError("plasma.edge_scale_length_m must lie between 0 and plasma.radius")
        warnings.append(
            f"Parameterized parabolic-exponential edge: e-folding length "
            f"{edge_scale_length_m*1000:.3g} mm is an unmeasured sensitivity parameter, "
            "not a PLM-M measurement; its exponential tail extends beyond plasma.radius."
        )
        if config.get("materials", {}).get("layers"):
            warnings.append(
                "Check dielectric material annuli against the parameterized exponential plasma tail; "
                "plasma.radius is only the reference-core radius for this profile."
            )
    # The local cold Stix tensor can contain a parallel Re(P)=0 dielectric transition.
    # Report numerical resolution and the radius available before the radial PML.
    density_map_configured = bool(p.get("density_map_csv"))
    axial_density_model = str(p.get("density_axial", {}).get("model", "uniform")).lower()
    radial_non_pml_limit = extent * (1.0 - radial_pml / nr)
    if p.get("radius_axial"):
        points=np.asarray(p["radius_axial"]["points"],dtype=float)
        if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2
                or not np.all(np.isfinite(points)) or np.any(np.diff(points[:,0])<=0)
                or points[0,0]>0 or points[-1,0]<length
                or np.any(points[:,1]<=0)
                or np.max(points[:,1])>=min(radial_non_pml_limit,extent*(1-modal_layer/modal_nr))):
            raise ValueError("Invalid radius_axial profile or radial absorber overlap")
        if profile=="parabolic_exponential_edge" and edge_scale_length_m>=np.min(points[:,1]):
            raise ValueError("Exponential edge scale must be smaller than every local radius")
        warnings.append("Axially varying plasma radius is prescribed, not a measured expansion equilibrium; plots using plasma.radius are nominal reference lines")
    if config.get("study_status"):
        warnings.append(str(config["study_status"]))
    for layer in config.get("materials",{}).get("layers",[]):
        ri,ro=float(layer["inner_radius_m"]),float(layer["outer_radius_m"])
        za,zb=float(layer.get("z_start_m",0)),float(layer.get("z_end_m",length))
        eps,tan=float(layer["epsilon_r"]),float(layer.get("loss_tangent",0))
        if (not np.all(np.isfinite([ri,ro,za,zb,eps,tan])) or not a<=ri<ro<radial_non_pml_limit
                or not 0<=za<zb<=length or eps<1 or tan<0):
            raise ValueError("Invalid dielectric annulus bounds or radial absorber overlap")
        if ro-ri < 2*extent/nr:
            warnings.append("Dielectric layer spans fewer than two radial cells; interface convergence is required")
    if density_map_configured:
        warnings.append(
            "Cold-plasma Re(P)=0 audit is not evaluated for density_map_csv; "
            "inspect Re(P) and the local density scale length from the supplied map."
        )
    elif axial_density_model != "uniform" or p.get("radius_axial"):
        warnings.append(
            "Cold-plasma Re(P)=0 audit assumes an axially uniform analytic density profile; "
            "the configured axial density variation is not included in this estimate."
        )
    else:
        for frequency in frequencies:
            edge_audit = cold_plasma_parallel_p_zero_diagnostic(
                omega=2.0 * np.pi * float(frequency),
                n_peak=float(p["n_e_peak"]),
                radius_m=a,
                profile=profile,
                nu_en=float(p.get("nu_en", 0.0)),
                nu_in=float(p.get("nu_in", 0.0)),
                ion_mass=float(p.get("ion_mass", 1.67262192369e-27)),
                ion_charge=int(p.get("ion_charge", 1)),
                driven_dr_m=extent / nr,
                eigen_dr_m=extent / modal_nr,
                minimum_cells=float(s.get("cold_resonance_min_cells", 6.0)),
                edge_scale_length_m=edge_scale_length_m,
                minimum_pml_clearance_cells=float(s.get("cold_resonance_pml_clearance_cells", 6.0)),
                radial_limit_m=radial_non_pml_limit,
                temperature_eV=float(p.get("T_e", 0.0)),
                B0=float(p.get("B0", 0.0)),
            )
            if edge_audit["status"] == "continuous_crossing":
                if edge_audit["p_zero_inside_radial_limit"] is False:
                    warnings.append(
                        f"Cold-plasma Re(P)=0 transition at f={float(frequency)/1e6:g} MHz, "
                        f"r={edge_audit['p_zero_radius_m']*100:.4f} cm, lies outside the "
                        f"non-PML radial domain ending at {radial_non_pml_limit*100:.4f} cm. "
                        "The tail has not reached the dielectric transition before the radial absorber."
                    )
                elif (
                    edge_audit["driven_cells_per_scale"] < edge_audit["minimum_cells_required"]
                    or edge_audit["eigenmode_cells_per_scale"] < edge_audit["minimum_cells_required"]
                ):
                    warnings.append(
                        f"Cold-plasma Re(P)=0 dielectric-zero transition at f={float(frequency)/1e6:g} MHz, "
                        f"r={edge_audit['p_zero_radius_m']*100:.6f} cm; "
                        f"density scale length={edge_audit['density_scale_length_m']:.3e} m, "
                        f"only {edge_audit['driven_cells_per_scale']:.3e} driven-grid cells "
                        f"and {edge_audit['eigenmode_cells_per_scale']:.3e} eigen-grid cells "
                        f"(configured minimum {edge_audit['minimum_cells_required']:g}). "
                        "The local cold-plasma edge transition is not resolved by the configured mesh."
                    )
                pml_clearance_cells = edge_audit.get("p_zero_to_radial_pml_clearance_cells")
                if (
                    edge_audit["p_zero_inside_radial_limit"] is True
                    and pml_clearance_cells is not None
                    and pml_clearance_cells < edge_audit["minimum_pml_clearance_cells"]
                ):
                    warnings.append(
                        f"The Re(P)=0 transition is only {pml_clearance_cells:.2f} radial cells "
                        f"from the radial PML; configured minimum clearance is "
                        f"{edge_audit['minimum_pml_clearance_cells']:g} cells. "
                        "Move the absorber outward or enlarge the radial domain before interpreting the edge."
                    )
                debye_ratio = edge_audit.get("debye_to_gradient_scale_ratio")
                if debye_ratio is not None and debye_ratio >= 1.0:
                    warnings.append(
                        f"At Re(P)=0, the Debye length is {debye_ratio:.3g} times the density "
                        "gradient scale. Finite-temperature/nonlocal edge effects are therefore not "
                        "small on this scale; T_e is diagnostic only and the RF dielectric tensor "
                        "remains local and cold."
                    )
            elif edge_audit["status"] == "truncated_edge_jump":
                warnings.append(
                    f"Density profile {edge_audit['profile']!r} is cut off while its edge density "
                    f"({edge_audit['edge_density_before_cutoff_m3']:.3e} m^-3) exceeds the "
                    f"cold-plasma Re(P)=0 critical density ({edge_audit['critical_density_m3']:.3e} m^-3). "
                    "The plasma-vacuum interface is a discontinuous constitutive jump and needs "
                    "an interface-convergence check."
                )
            elif edge_audit["status"] == "profile_not_assessed":
                warnings.append(
                    f"Cold-plasma Re(P)=0 resolution was not assessed for profile "
                    f"{edge_audit['profile']!r}; verify the supplied density map/profile explicitly."
                )
    if solenoid.get('sections'):
        quadratures=[section.get('axial_quadrature',solenoid.get('axial_quadrature','gauss_legendre')) for section in solenoid['sections']]
        if 'legacy_equal_endpoints' in quadratures:
            warnings.append('Legacy equal-endpoint solenoid sampling is for reproduction only; a shared section endpoint creates an artificial field pileup')
        elif any(int(section.get('axial_samples',16)) < 64 for section in solenoid['sections']):
            warnings.append('Solenoid quadrature uses fewer than 64 samples per section; check convergence before interpreting fine axial structure')
    if axis_method == "coupled_m1":
        warnings.append("For m=+/-1, coupled first-cell axis closure removes Nz unknowns; residual is checked in the constrained Galerkin equations")
    if pml_formulation == "tensor":
        warnings.append("Tensor PML transforms both full dielectric tensor and permeability; boundary/axis convergence still requires validation")
    if pml_formulation == "passive_absorber":
        warnings.append("Passive conductivity absorber is not perfectly matched; thickness/distance convergence is required")
    if z_min < 0 or z_max > length:
        warnings.append(f"Physical z=[0, {length:g}] m; computational z=[{z_min:g}, {z_max:g}] m; "
                        f"dz={(z_max-z_min)/nz:g} m; buffers continue edge constitutive parameters artificially")
    if method == "auto" and unknowns > int(s.get("direct_max_unknowns", 25000)):
        warnings.append("The auto solver selects iterative GMRES; ILU may fail on this FDFD matrix")
    if method == "direct" and unknowns >= 200_000:
        warnings.append("Large sparse LU factorization may use much more RAM than the stored matrix")
    if bool(s.get("use_gpu", False)) and method == "direct":
        warnings.append("solver.method=direct uses CPU sparse LU; set solver.method=gmres to use CUDA")
    if config.get("double_layer", {}).get("enabled", False):
        warnings.append("Double-layer profile is prescribed, not self-consistent or RF-coupled")
    if not config.get("plasma", {}).get("density_map_csv"):
        warnings.append("The density profile is illustrative until replaced by measured PLM-M data")
    if "current_density" in ant:
        warnings.append(
            "Antenna current_density is a source normalization, not a calibrated PLM-M feed current; "
            "absolute RF field amplitudes, probe voltages and SNR estimates require measured antenna current "
            "or a calibrated feed impedance/power model."
        )
    probe3 = config.get("probe_3axis", {})
    if not bool(probe3.get("enabled", False)):
        warnings.append(
            "The main.py probe scan uses one scalar MagneticProbe transfer function independently on "
            "Br, Bphi and Bz; it is not a calibrated three-axis probe model. Enable probe_3axis and supply "
            "measured transfer/cross-talk calibration before interpreting three-axis voltages."
        )
    elif not probe3.get("calibration_csv"):
        warnings.append(
            "ThreeAxisProbe is enabled without a measured calibration_csv; its transfer matrix is an "
            "idealized circuit model and does not include experimentally measured cross-axis response."
        )
    if str(p.get("density_axial", {}).get("model", "uniform")).lower() != "uniform" or p.get("magnetic_field", {}).get("model", "uniform") != "uniform":
        warnings.append(
            "The radial eigenmode calculation is a local slice at solver.dispersion_z_m; it is not a "
            "global propagation solution for an axially varying PLM-M background."
        )
    if g.get("dispersion_Nr", nr) < nr:
        warnings.append("The eigenmode radial grid is coarser than the driven-field radial grid")
    magnetic = p.get("magnetic_field", {})
    if magnetic.get("model") == "plmm_assembly":
        magnets = magnetic.get("magnets", {})
        sections = magnetic.get("solenoid", {}).get("sections", [])
        representation = str(magnetic.get("representation", "axisymmetric_average"))
        if representation == "full_3d":
            raise ValueError("The 2-D FDFD project cannot use representation=full_3d; run magnetic_3d.py separately")
        if representation != "axisymmetric_average":
            raise ValueError("Unknown PLM-M magnetic-field representation")
        if int(magnets.get("count", 8)) != 8:
            raise ValueError("plasma.magnetic_field.magnets.count must be 8 for PLM-M")
        if not np.isclose(float(magnets.get("length_m", 0.608)), 0.608, rtol=0.0, atol=1e-12):
            raise ValueError("PLM-M magnet length must be 0.608 m")
        if not np.isclose(float(magnets.get("cross_section_m", 0.018)), 0.018, rtol=0.0, atol=1e-12):
            raise ValueError("PLM-M magnet cross-section side must be 0.018 m")
        from magnetic_system import _discrete_windings, _section_geometry
        if "windings" in solenoid:
            windings = [(coil_radius, positions[0], positions[-1])
                        for coil_radius, positions, _ in _discrete_windings(solenoid)]
        else:
            if len(sections) != 2:
                raise ValueError("The legacy solenoid model requires two sections")
            coil_radius = float(solenoid.get("radius_m", 0.04))
            edges = np.linspace(0.0, length, 3)
            windings = [(coil_radius, *_section_geometry(section, edges[i], edges[i+1]))
                        for i, section in enumerate(sections)]
        antenna_start = float(ant["z_position"])
        antenna_end = antenna_start + antenna_length
        for coil_radius, start, end in windings:
            if end >= antenna_start and start <= antenna_end and abs(radius - coil_radius) <= 3 * width:
                warnings.append(
                    f"RF source radius {radius:g} m overlaps the configured idealized solenoid "
                    f"at {coil_radius:g} m over the antenna's z interval. Verify coil and antenna placement. "
                    "The solenoid is not represented as an RF conductor."
                )
        warnings.append("The PLM-M field model uses the supplied 8 x (0.608 m, 0.018 m square) magnet dimensions")
        magnet_side = float(magnets.get("cross_section_m", 0.018))
        magnet_center_radius = float(magnets.get("center_radius_m", 0.045))
        assumed_inner_gap = magnet_center_radius - 0.5 * magnet_side - a
        if str(magnets.get("magnetization_direction", "radial")).lower() in ("radial", "tangential") and 0.0 <= assumed_inner_gap < magnet_side:
            warnings.append(
                f"Assumed magnet inner-face clearance is only {assumed_inner_gap*1000:.2f} mm, "
                f"smaller than the {magnet_side*1000:.1f} mm magnet cross-section. The axial point-dipole "
                "segment approximation is not validated for this near-field geometry; use a finite cuboid "
                "magnet model or measured magnetic-field map."
            )
        warnings.append("The 2-D FDFD run uses the axisymmetric average of the discrete 3-D cusp field")
        polarities = np.asarray(magnets.get("polarities", []), dtype=float)
        azimuths = np.asarray(magnets.get("azimuths_deg", []), dtype=float)
        if representation == "axisymmetric_average" and polarities.shape == (8,) and azimuths.shape == (8,):
            order = np.argsort(np.mod(azimuths, 360.0))
            sorted_angles = np.mod(azimuths[order], 360.0)
            sorted_polarities = polarities[order]
            angular_steps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 360.0])
            alternating = np.all(sorted_polarities[:-1] * sorted_polarities[1:] < 0) and sorted_polarities[-1] * sorted_polarities[0] < 0
            equally_spaced = np.allclose(angular_steps, 45.0, rtol=0.0, atol=1e-6)
            if alternating and equally_spaced and float(magnets.get("field_scale", 1.0)) != 0.0:
                warnings.append(
                    "The 8-magnet array has equally spaced alternating polarities: its axisymmetric "
                    "(m=0) magnetic-field contribution cancels by symmetry. The 2-D RF solver therefore "
                    "does not represent the discrete cusp field or its azimuthal mode coupling; use a "
                    "measured axisymmetric field only for an axisymmetric approximation, or a 3-D/multiharmonic "
                    "RF model to retain the discrete magnet structure."
                )
        if magnetic.get("geometry_status", "provisional") != "measured":
            warnings.append("Check coordinates estimated from the magnetic system drawing against the assembly")
        if magnetic.get("normalization", {}).get("enabled", True):
            warnings.append("The assembly field is normalized to plasma.B0 because coil current and remanence calibration are not supplied")
        nozzle = config.get("geometry", {}).get("nozzle", {})
        if nozzle.get("enabled", False):
            if float(nozzle.get("z_end_m", length)) > length + 1e-12:
                raise ValueError("geometry.nozzle.z_end_m must lie inside plasma.length")
            if float(nozzle.get("z_start_m", 0.0)) < 0:
                raise ValueError("geometry.nozzle.z_start_m must be nonnegative")
    return PreflightReport(
        unknowns=unknowns, grid=(nr, nz), method=method,
        frequency_count=len(frequencies), mode_count=len(modes), warnings=tuple(warnings),
    )


def print_preflight(report: PreflightReport) -> None:
    nr, nz = report.grid
    print(f"[preflight] grid={nr} x {nz}; complex unknowns={report.unknowns:,}; method={report.method}")
    print(f"[preflight] planned cases={report.run_count}")
    for warning in report.warnings:
        print(f"[preflight] NOTE: {warning}")
