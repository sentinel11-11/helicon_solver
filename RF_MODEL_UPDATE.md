# PLM-M RF model update

## Baseline
The measured/documented solenoid inputs (34+35 turns at 200 A, auxiliary
7 turns at 100 A) are unchanged. The default 240x800 single-harmonic,
cold local tensor configuration preserves the selected antenna position,
parabolic density and 30 mm numerical buffer. Frequency list 5–15 MHz,
step 1 MHz, new output directory. No acceptance threshold was loosened.

## Corrected analysis
- Left-side observation now fits amplitude decay toward decreasing z.
  Phase sign remains independent of the assumed envelope direction.
- Both signs of spatial decay are reported in the radial eigenvalue audit.
  The legacy positive-phase reference selection remains for comparison.
- Mesh-screened passive-absorber candidates include Faraday magnetic field,
  signed modal axial power, parallel/radial E norm, edge localization and
  vacuum-scaled magnetic/electric norm ratio. These are diagnostics, not
  automated H/TG classification or calibrated mode excitation.
- The selected mode archive contains magnetic components where available.
  Its characterization JSON includes local driven-field shape overlaps.
- The energy budget includes signed power at the diagnostic cross-sections.
- Restored regression tests and added direction, tensor and operator checks.

## Recommended sequence (PowerShell)

    python -m unittest discover -s tests -v
    python run_all.py --frequencies 12 --dry-run

Recheck existing fields first (without re-solving Maxwell):

    python recheck_fields.py --case .\results_plmm_5-15MHz_magnetic_system\f12.0MHz_m1

If the original archive is present and matching, this writes
wave_analysis_rechecked.json without modifying the original result.

    python study_cases.py --frequency-mhz 12
    python antenna_spectrum.py --config config.yaml
    python edge_sensitivity.py --frequency-mhz 12
    python response_audit.py --frequency-mhz 12
    python run_all.py --config .\study_configs\control.yaml --frequencies 12

The generator creates separate control, left/right antenna helicity
(m=-1,+1 independently), approximate antenna center from Fig. 2.2,
and exponential-edge sensitivity cases. Widths are assumptions, not
measurements. The approximate antenna-center case uses z=0.495 m,
preserving the chosen 0.1 m length.

An extended illustrative geometry can be generated with
--extended-length-m, --radial-extent-m, and explicit quartz radii,
permittivity, expansion start, terminal plasma radius, exit density factor.
The actual quartz thickness, chamber wall and expansion equilibrium are not
established by the provided documentation. Do not equate extended cylinder
with measured geometry. The generated grid can be too large for desktop LU.
The exponential tail must not intersect dielectric material; use a compatible
density model rather than silently overriding density.

## Experimental coupled solvers (not the baseline)

    python warm_fluid_rf.py --frequency-mhz 12 --temperature-eV 0 --output results_warm_T0
    python warm_fluid_rf.py --frequency-mhz 12 --temperature-eV 3 --output results_warm_T3
    python multiharmonic_rf.py --frequency-mhz 12 --modes -3 1 5 --drive-modes 1

The warm pilot solves a coupled Maxwell/linearized isothermal electron
momentum/continuity system with relative density perturbation unknowns.
Cold ions and prescribed equilibrium are retained. The assumed closed
fluid boundary and first-order pressure face scheme require independent
convergence and validation. The T=0 control has the same fluid boundary
closure, not the unconstrained original cold tensor. No kinetic sheath or
warm radial dispersion solver is claimed. This model does not resolve a
self-consistent double layer or equilibrium.

The multiharmonic cold pilot samples the full static B vector and Fourier
transforms the dielectric tensor; its off-diagonal blocks couple m to m+l.
The default drives only m=1, so other retained harmonics test coupling rather
than direct source excitation. It uses a provisional first-cell closure for
|m|>1, a truncated set of harmonics and a small grid. It needs independent
energy and axis/grid/harmonic convergence tests before use in the NIR.

Neither pilot is activated by run_all.py. Joint warm/cusp coupling, actual
expansion-wall geometry, calibrated antenna feed, quantitative H/TG branch
identification and experimental physical validation remain open.

## Verification status
Source changes and regression tests were committed, but repository-wide tests
and RF solves were not executed in the editing session. Run tests on the
target PC before launching further frequency scans. No physical validation is
claimed.

## Equilibrium figures (automatic)

For a normal frequency scan, before the first RF solve, the program
constructs the same background on the same cell-centered grid, without
assembling the sparse Maxwell matrix. It exports once per scan into the
root results directory (also on resume). The single-case main.py exports
the same files directly from its solver background.

- equilibrium_overview.png: axial, radial, and two-dimensional profiles of
  static magnetic magnitude and prescribed electron density.
- static_magnetic_field.png: axial magnitude and signed B0z/B0r profiles.
- equilibrium_profiles.csv: exact sampled cell-center values and region flags.
- equilibrium_metadata.json: provenance, grid, actual sample locations,
  winding gaps and near-axis field/density in the gaps.

Gray shading marks gaps between adjacent winding centers (not measured
wire-edge clearances); orange marks antenna span, purple the artificial
axial buffer and hatch marks absorbing layers. The plasma radius is a
nominal reference for the exponential-tail model. No self-consistent density
or 3-D cusp field is inferred from this diagnostic.

Set output.save_equilibrium_plots: false to disable automatic exports;
output.equilibrium_r_positions_m controls axial profile sampling.
The run_all --no-plots switch also disables these exports; --dry-run does
not generate files. To generate only the background without any RF solve:

    python equilibrium_diagnostics.py --config config.yaml

To plot the actual archived field and density arrays without rerunning:

    python equilibrium_diagnostics.py --case .\results_plmm_direction_audit\f5.0MHz_m1

Archive mode verifies the archived configuration hash and grid. It writes
only the new diagnostic outputs in the case folder by default. Existing
scan fingerprints change with this release under the strict resume policy;
old RF results remain valid as historical results and need not be rerun
merely to add these figures. Use archive mode for those cases.
