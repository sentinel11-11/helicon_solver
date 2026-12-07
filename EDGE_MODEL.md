# Parametric plasma-edge model

## Status and scope

PLM-M radial electron-density measurements are not available. Therefore no
single edge width is treated as an experimental value or as a fitted physical
parameter. The existing parabolic profile remains the control case:

\[
n_e(r)=n_{e0}\left(1-\frac{r^2}{a^2}\right),\qquad r<a,
\]

with zero density outside it.

For sensitivity studies, the code adds a parabolic core joined to an
exponential tail. The tail e-folding length is an explicit assumed parameter
\(\delta\), configured as \`plasma.edge_scale_length_m\`:

\[
r_j=\sqrt{a^2+\delta^2}-\delta,
\qquad
n_j=n_{e0}\left(1-\frac{r_j^2}{a^2}\right),
\]

\[
n_e(r)=
\begin{cases}
n_{e0}\left(1-r^2/a^2\right), & r<r_j,\\[4pt]
n_j\exp\left[-(r-r_j)/\delta\right], & r\ge r_j.
\end{cases}
\]

The join radius is selected so that both density and its first radial
derivative are continuous. The exponential tail extends beyond the reference
radius \(a\); consequently, \`plasma.radius\` is a reference-core radius for
this profile, not a hard plasma-vacuum boundary.

**This is a phenomenological sensitivity profile, not a self-consistent sheath
solution.** The value of \(\delta\) is not known experimentally. The profile
changes the equilibrium density only; it does not add electron pressure,
kinetic effects, a sheath potential, or a nonlocal dielectric response.

## Why changing the density profile is not enough

The RF solver still constructs a local cold Stix tensor. The electron
temperature \`plasma.T_e\` is not included in that tensor. A smoother density
tail can move the location of the \(\operatorname{Re}(P)=0\) transition and
make its density gradient numerically resolvable, but it does not by itself
regularize the cold-plasma constitutive model.

The preflight audit therefore reports:

- the critical density at which the cold-model \(\operatorname{Re}(P)\)
  changes sign;
- the radius and local density scale length of that transition;
- the number of radial cells per scale length;
- whether the transition occurs before the radial PML;
- the Debye length, electron Larmor radius, and electron-neutral mean-free-path
  estimates at the critical density.

The thermal lengths are diagnostics only. They are not inserted into the
dielectric tensor and must not be interpreted as a warm-plasma correction.

## Reference calculation for the current configuration

For the configured 10 MHz case, using \(n_{e0}=10^{18}\,\mathrm{m^{-3}}\),
\(a=35\,\mathrm{mm}\), \(T_e=3\,\mathrm{eV}\),
\(\nu_{en}=10^7\,\mathrm{s^{-1}}\), \(B_0=0.03\,\mathrm{T}\), and the
configured ion mass:

| Quantity | Estimate |
|---|---:|
| Cold-model critical density | \(1.27\times10^{12}\,\mathrm{m^{-3}}\) |
| Transition radius for the sharp parabolic profile | 34.9999777 mm |
| Parabolic-profile density scale length at the transition | 22.3 nm |
| Driven/eigen radial cell size | 0.21875 mm |
| Electron Debye length at critical density | 11.4 mm |
| Electron Larmor radius using \(v_{\perp}=\sqrt{2k_BT_e/m_e}\) | 0.195 mm |
| Estimate \(v_{\perp}/\nu_{en}\) | 103 mm |

The Debye length is much larger than the local scale of the sharp parabolic
transition. This is a warning that finite-temperature and nonlocal edge
physics cannot be assumed negligible there. It is not proof that the actual
PLM-M edge has a particular width.

## Exploratory width set

The diagnostic script uses the following default test values:

\[
\delta=0.25,\;0.5,\;1.0,\;1.4,\;1.5,\;2.0\ \mathrm{mm}.
\]

These are numerical sensitivity points only, not a measured or recommended
physical range. With the current \(\Delta r=0.21875\) mm and radial PML
starting at 50.75 mm:

| \(\delta\) | \(r[\operatorname{Re}(P)=0]\) | Cells per density scale | Cells from transition to PML |
|---:|---:|---:|---:|
| 0.25 mm | 37.08 mm | 1.14 | 62.49 |
| 0.50 mm | 39.51 mm | 2.29 | 51.40 |
| 1.00 mm | 44.70 mm | 4.57 | 27.66 |
| 1.40 mm | 49.04 mm | 6.40 | 7.81 |
| 1.50 mm | 50.15 mm | 6.86 | 2.76 |
| 2.00 mm | 55.75 mm | 9.14 | outside non-PML region |

The 1.4 mm case passes the simple six-cell scale and six-cell PML-clearance
screens, but its Debye length is still about 8.2 times the exponential
gradient scale. Thus numerical resolution does not establish physical
validity. The 1.5 mm case is too close to the absorber, and the 2 mm case
places the transition outside the non-PML region.

Run from the repository root:

\`\`\`bash
python edge_sensitivity.py --config config.yaml --widths-mm 0.25,0.5,1.0,1.4,1.5,2.0
\`\`\`

The script exports:

- \`results_edge_sensitivity/edge_profiles.csv\` — density and complex \(P\)
  along the radial coordinate;
- \`results_edge_sensitivity/edge_audit.json\` — transition locations,
  resolution, and thermal-scale diagnostics;
- \`results_edge_sensitivity/edge_profiles_and_ReP.png\` — profile and
  \(\operatorname{Re}(P)\) comparison.

## Next physical-model step

Before accepting RF fields or eigenmodes as physically validated, the edge
response must be upgraded beyond a local cold dielectric tensor. Candidate
approaches are a warm-fluid electron model with pressure and continuity, or a
kinetic response model. If the edge is a sheath adjacent to a material wall,
a self-consistent equilibrium also requires the wall position/potential and
ion-flow or sheath boundary conditions. Those data are currently not supplied.

Until that step is complete, the parametric profile is used to quantify
sensitivity and expose numerical limitations, not to select the profile that
best matches a desired dispersion curve.
