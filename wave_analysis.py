"""Conservative, signed axial-wave inference from complex magnetic fields.

A small linear-system residual does not imply a single axial wave.  All rejected
estimates remain diagnostics; only an accepted single exponential populates kz.
Phase exp(+i omega t - i kz z) is used, independently of energy-flow direction.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class AxialWaveResult:
    kz: float
    alpha: float
    quality: float
    purity: float
    cycles: float
    spread: float
    reflection: float
    component: str
    radial_index: int
    z: np.ndarray
    phase: np.ndarray
    phase_slope: float
    reason: str
    diagnostics: dict = field(default_factory=dict)
    phase_fit: np.ndarray = field(default_factory=lambda: np.empty(0))
    local_kz: np.ndarray = field(default_factory=lambda: np.empty(0))
    local_kz_low: np.ndarray = field(default_factory=lambda: np.empty(0))
    local_kz_high: np.ndarray = field(default_factory=lambda: np.empty(0))


def _segments(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [np.arange(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def _phase_trace(z, trace):
    """Never unwrap across a node or across an excluded low-amplitude gap."""
    amplitude = np.abs(trace)
    good = amplitude >= 0.20 * amplitude.max()
    phase = np.full(len(z), np.nan)
    usable = []
    for indices in _segments(good):
        phase[indices] = np.unwrap(np.angle(trace[indices]))
        if len(indices) >= 12:
            usable.append(indices)
    if not usable:
        return phase, None
    # Predefined longest support, not the segment with the most convenient slope.
    indices = max(usable, key=len)
    zz, pp = z[indices], phase[indices]
    weights = (amplitude[indices] / amplitude.max()) ** 2
    mz, mp = np.average(zz, weights=weights), np.average(pp, weights=weights)
    denominator = np.sum(weights * (zz-mz)**2)
    if denominator <= 1e-25:
        return phase, None
    slope = float(np.sum(weights*(zz-mz)*(pp-mp))/denominator)
    ss_total = np.sum(weights*(pp-mp)**2)
    r2 = float(1 - np.sum(weights*(pp-mp-slope*(zz-mz))**2)/max(ss_total, 1e-30))
    return phase, {"kz": -slope, "r2": r2,
                   "cycles": abs(slope)*(zz[-1]-zz[0])/(2*np.pi),
                   "support_fraction": len(indices)/len(z),
                   "mean_z": float(mz), "mean_phase": float(mp)}


def _fit_exponentials(traces, z, kmax, alphamax, terms=1, decay_direction=1):
    """Variable projection: common signed k, alpha; independent complex amplitudes."""
    if decay_direction not in (-1, 1):
        raise ValueError('decay_direction must be +/-1')
    x = z - .5*(z[0]+z[-1])
    energy = float(np.linalg.norm(traces)**2)

    def basis(k, alpha):
        first = np.exp((-decay_direction*alpha-1j*k)*x)
        if terms == 1:
            return first[:, None]
        return np.column_stack((first, np.exp((decay_direction*alpha+1j*k)*x)))

    def error(parameters):
        b = basis(*parameters)
        if terms == 1:
            captured = np.linalg.norm(traces@b[:, 0].conj())**2/float(np.vdot(b[:, 0], b[:, 0]).real)
            return float(np.clip(1-captured/energy, 0, 1))
        coef = np.linalg.lstsq(b, traces.T, rcond=1e-10)[0]
        return float(np.linalg.norm(traces.T-b@coef)**2/energy)

    # Search both signs; a rising phase must not be forced into k ~ 0.
    starts = []
    for sign in (-1, 1):
        for alpha in (0., min(1/(z[-1]-z[0]), alphamax), min(3/(z[-1]-z[0]), alphamax)):
            grid = sign*np.linspace(.1, kmax, 100 if terms == 1 else 48)
            losses = np.asarray([error((k, alpha)) for k in grid])
            for i in np.argsort(losses)[:2]:
                starts.append((float(losses[i]), float(grid[i]), alpha))
    best = None
    for sign in (-1, 1):
        for _, k0, a0 in sorted(t for t in starts if t[1]*sign > 0)[:3]:
            bounds = ((.1, kmax) if sign > 0 else (-kmax, -.1), (0., alphamax))
            opt = minimize(error, (k0, a0), method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 90, "ftol": 1e-11, "gtol": 1e-7})
            trial = (float(opt.fun), float(opt.x[0]), float(opt.x[1]))
            if best is None or trial[0] < best[0]:
                best = trial
    loss, k, alpha = best
    b = basis(k, alpha)
    coef = np.linalg.lstsq(b, traces.T, rcond=1e-10)[0]
    return {"purity": float(1-loss), "kz": k, "alpha": alpha,
            "condition": float(np.linalg.cond(b)), "coefs": coef}


def _local_phase_slopes(z, traces):
    """Adjacent-sample phase slopes; diagnostic, not local modal dispersion."""
    values = np.full((len(traces), len(z)-1), np.nan)
    for i, trace in enumerate(traces):
        amp = np.abs(trace)
        valid = (amp[1:] >= .2*amp.max()) & (amp[:-1] >= .2*amp.max())
        values[i, valid] = -np.angle(trace[1:][valid]*trace[:-1][valid].conj())/np.diff(z)[valid]
    median, low, high = (np.full(len(z), np.nan) for _ in range(3))
    for j in range(len(z)-1):
        v = values[:, j]
        v = v[np.isfinite(v)]
        if len(v) >= 3:
            low[j], median[j], high[j] = np.quantile(v, [.1, .5, .9])
    return median, low, high


def _collect(fields, r, mask_z, available, radial_indices):
    region = [np.asarray(b[available][:, mask_z]) for b in fields]
    if any(not np.all(np.isfinite(b)) for b in region):
        raise ValueError("Nonfinite magnetic field in the physical observation region")
    all_peak = max(float(np.max(abs(b))) for b in region)
    if all_peak <= 0:
        raise ValueError("Zero magnetic field in the physical observation region")
    entries = []
    for name, magnetic, observed in zip(("Br", "Bphi", "Bz"), fields, region):
        comp_peak = float(np.max(abs(observed)))
        for ir in radial_indices:
            trace = np.asarray(magnetic[ir, mask_z], dtype=np.complex128)
            if np.max(abs(trace)) < max(.15*comp_peak, .025*all_peak):
                continue
            rms = float(np.sqrt(np.mean(abs(trace)**2)))
            if rms > 0:
                entries.append((name, int(ir), trace, rms))
    if not entries:
        raise ValueError("No usable magnetic-field traces in the physical observation region")
    return entries


def _analyze_window(z, entries, settings, dz, *, compare_two_waves, decay_direction=1):
    traces = np.asarray([e[2]/e[3] for e in entries])
    kmax = float(settings.get("kz_fit_max_rad_m", 80.))
    alphamax = float(settings.get("kz_fit_max_alpha_m_inv", 15.))
    if not np.isfinite(kmax) or not .1 < kmax < np.pi/dz:
        raise ValueError("kz_fit_max_rad_m must be finite, > 0.1 and below spatial Nyquist")
    if not np.isfinite(alphamax) or alphamax <= 0:
        raise ValueError("kz_fit_max_alpha_m_inv must be finite and positive")
    min_cycles = float(settings.get("kz_fit_min_cycles", 1.))
    min_purity = float(settings.get("kz_fit_min_purity", .85))
    if not np.isfinite(min_cycles) or min_cycles <= 0:
        raise ValueError("kz_fit_min_cycles must be finite and positive")
    if not np.isfinite(min_purity) or not 0 < min_purity <= 1:
        raise ValueError("kz_fit_min_purity must be in (0, 1]")

    # Eckart-Young bound: even an arbitrary common axial function cannot exceed
    # this rank-one energy fraction for these normalized traces.
    singular = np.linalg.svd(traces, compute_uv=False)
    rank_fractions = singular**2/float(np.sum(singular**2))
    ceiling = float(rank_fractions[0])
    fit = _fit_exponentials(traces, z, kmax, alphamax, decay_direction=decay_direction)
    k, alpha, purity = fit['kz'], fit['alpha'], fit['purity']
    estimates, phases = [], []
    for i, entry in enumerate(entries):
        phase, estimate = _phase_trace(z, entry[2])
        phases.append(phase)
        if estimate is not None and estimate['r2'] >= .65:
            estimates.append((i, estimate))
    if estimates:
        kvals = np.asarray([e['kz'] for _, e in estimates])
        spread = float(1.4826*np.median(abs(kvals-np.median(kvals))))
        agreed = [(i,e) for i,e in estimates if abs(e['kz']-k) <= .25*abs(k)]
        agreement = len(agreed)/len(estimates)
        choices = agreed if agreed else estimates
        ref_index, ref_estimate = max(choices, key=lambda a: a[1]['r2']*a[1]['support_fraction'])
        quality = ref_estimate['r2']
        observed_cycles = float(np.median([e['cycles'] for _,e in choices]))
        intercept = ref_estimate['mean_phase'] + k*ref_estimate['mean_z']
        fitted_phase = intercept-k*z
    else:
        ref_index = int(np.argmax([e[3] for e in entries]))
        spread, quality, agreement = float('inf'), 0., 0.
        observed_cycles = 0.
        agreed = []
        fitted_phase = np.full(len(z), np.nan)
    fitted_cycles = abs(k)*(z[-1]-z[0])/(2*np.pi)
    cycles = min(fitted_cycles, observed_cycles)
    issues = []
    if len(z) < 24:
        issues.append('too few axial samples')
    if cycles < min_cycles:
        issues.append('insufficient phase cycles')
    if ceiling < min_purity:
        issues.append('field is not axially separable (rank-one ceiling below purity threshold)')
    if purity < min_purity:
        issues.append('single-mode fit is poor')
    if len(agreed) < 3:
        issues.append('too few coherent traces')
    if spread > .25*abs(k) or agreement < .75:
        issues.append('radial/component phase slopes disagree')
    if estimates and abs(np.median([e['kz'] for _,e in estimates])-k) > .25*abs(k):
        issues.append('phase slopes and complex fit disagree')
    if abs(k) >= .995*kmax or alpha >= .995*alphamax:
        issues.append('fit reaches search bounds')

    two_report = None
    reflection = float('nan')
    if compare_two_waves:
        two = _fit_exponentials(traces, z, kmax, alphamax, terms=2, decay_direction=decay_direction)
        amplitudes = np.linalg.norm(two['coefs'], axis=1)
        reflection = float(amplitudes[1]/max(amplitudes[0], 1e-30))
        identified = bool(abs(two['kz'])*(z[-1]-z[0])/(2*np.pi) >= min_cycles
                          and two['condition'] < 100 and abs(two['kz']) < .995*kmax
                          and two['alpha'] < .995*alphamax)
        two_report = {key:two[key] for key in ('purity','kz','alpha','condition')}
        two_report.update(identified=identified,
                          counterphase_amplitude_ratio_at_window_center=reflection,
                          meaning='diagnostic only; not a reflected-power coefficient or accepted dispersion')
        if identified and two['purity']-purity > .08 and reflection > .35:
            issues.append('possible reflection or counter-propagating mode')
    diagnostics = {
        'phase_convention':'exp(+i*omega*t - i*kz*z)',
        'method':'signed_multitrace_variable_projection_with_separability_audit',
        'window_z_m':[float(z[0]),float(z[-1])], 'trace_count':len(entries),
        'candidate_kz_rad_m':k, 'candidate_alpha_m_inv':alpha,
        'candidate_complex_kz_imag_rad_m':-decay_direction*alpha,
        'assumed_decay_direction_z':decay_direction,
        'candidate_phase_cycles':float(fitted_cycles), 'observed_phase_cycles':observed_cycles,
        'rank_one_ceiling':ceiling, 'singular_energy_fractions':[float(v) for v in rank_fractions[:5]],
        'coherent_trace_count':len(agreed), 'phase_trace_count':len(estimates),
        'phase_agreement_fraction':agreement, 'two_wave':two_report,
        'thresholds':{'min_cycles':min_cycles,'min_purity':min_purity,'min_coherent_traces':3,
                      'min_phase_agreement_fraction':.75},
        'physical_mode_validated':False,
        'direction_note':'sign(kz) describes phase; energy direction needs the Poynting flux',
    }
    local, local_low, local_high = _local_phase_slopes(z, traces)
    return AxialWaveResult(kz=float('nan') if issues else k,
        alpha=float('nan') if issues else alpha, quality=quality, purity=purity,
        cycles=float(cycles), spread=spread, reflection=reflection,
        component=entries[ref_index][0],radial_index=entries[ref_index][1],
        z=z.copy(),phase=phases[ref_index],phase_slope=-k,reason='; '.join(issues),
        diagnostics=diagnostics,phase_fit=fitted_phase,
        local_kz=local,local_kz_low=local_low,local_kz_high=local_high)


def _wave_fit_window_bounds(solver, settings):
    """Return a validated axial observation window on the selected side of the antenna.

    kz_fit_side selects geometry (left/right of the source), not energy-flow
    direction. The fitted signed phase and Poynting flux must be interpreted
    separately.
    """
    cfg = solver.cfg
    z = np.asarray(solver.z)
    source_start = float(cfg['antenna']['z_position'])
    source_end = source_start + float(
        cfg['antenna'].get('active_length_m', cfg['antenna'].get('length', 0.))
    )
    margin = max(4 * solver.dz, min(.02, .025 * solver.L))
    layer = int(cfg['grid']['pml_z']) * solver.dz
    physical_lo = max(0., float(z[0] - .5 * solver.dz + layer + margin))
    physical_hi = min(solver.L, float(z[-1] + .5 * solver.dz - layer)) - margin

    side = str(settings.get('kz_fit_side', 'right')).strip().lower()
    if side == 'right':
        safe_lo, safe_hi = max(source_end + margin, physical_lo), physical_hi
    elif side == 'left':
        safe_lo, safe_hi = physical_lo, min(source_start - margin, physical_hi)
    else:
        raise ValueError("solver.kz_fit_side must be 'left' or 'right'")

    lo = float(settings.get('kz_fit_z_min_m', safe_lo))
    hi = float(settings.get('kz_fit_z_max_m', safe_hi))
    if (not np.all(np.isfinite([lo, hi, safe_lo, safe_hi]))
            or safe_lo >= safe_hi
            or lo < safe_lo - 1e-12
            or hi > safe_hi + 1e-12
            or lo >= hi):
        raise ValueError(
            f'Wave-fit window must stay on the {side} side of the antenna '
            f'and outside absorbers/buffers: valid interval '
            f'[{safe_lo:g}, {safe_hi:g}] m; requested [{lo:g}, {hi:g}] m'
        )
    return lo, hi, side


def analyze_axial_wave(solver):
    if not getattr(solver, '_solved', False):
        raise RuntimeError('The field must be solved before wave analysis')
    cfg, settings = solver.cfg, solver.cfg.get('solver', {})
    z, r = np.asarray(solver.z), np.asarray(solver.r)
    if (not np.isfinite(solver.dz) or solver.dz <= 0 or z.ndim != 1 or len(z) < 12 or not np.all(np.isfinite(z))
            or not np.allclose(np.diff(z), solver.dz, rtol=1e-7, atol=1e-12)):
        raise ValueError('Wave analysis requires a finite, uniform, increasing axial grid')
    if r.ndim != 1 or not np.all(np.isfinite(r)) or np.any(np.diff(r) <= 0):
        raise ValueError('Wave analysis requires finite increasing radial coordinates')
    lo, hi, fit_side = _wave_fit_window_bounds(solver, settings)
    mask = (z >= lo)&(z <= hi)
    if np.count_nonzero(mask) < 12:
        raise ValueError(f'The {fit_side}-side region is too short for wave analysis')
    low = float(settings.get('kz_r_min_fraction',.45))*solver.r0
    high = float(settings.get('kz_r_max_fraction',.9))*solver.r0
    if not 0 <= low < high <= solver.r0:
        raise ValueError('Invalid radial wave-analysis interval')
    available = np.flatnonzero((r>=low)&(r<=high))
    if not len(available):
        raise ValueError('No radial samples in the wave-analysis interval')
    indices = np.unique(available[np.linspace(0,len(available)-1,min(10,len(available))).astype(int)])
    magnetic = tuple(np.asarray(b) for b in solver.compute_magnetic_field())
    if len(magnetic) != 3 or any(b.shape != (len(r),len(z)) for b in magnetic):
        raise ValueError('Expected three magnetic arrays with shape (Nr, Nz)')
    entries = _collect(magnetic,r,mask,available,indices)
    compare = bool(settings.get('kz_fit_compare_two_waves',True))
    decay_direction = -1 if fit_side == 'left' else 1
    result = _analyze_window(z[mask],entries,settings,solver.dz,compare_two_waves=compare, decay_direction=decay_direction)
    windows = []
    # Fixed overlapping halves: disclose all outcomes; never promote the best
    # subwindow into a global dispersion result.
    if bool(settings.get('kz_fit_window_diagnostics',True)):
        observed = z[mask];span = observed[-1]-observed[0]
        for fraction in (0.,.25,.5):
            a = observed[0]+fraction*span;b = a+.5*span
            local_mask = mask&(z>=a)&(z<=b)
            if np.count_nonzero(local_mask) < 24:
                continue
            local_entries = _collect(magnetic,r,local_mask,available,indices)
            local_result = _analyze_window(z[local_mask],local_entries,settings,solver.dz,compare_two_waves=False, decay_direction=decay_direction)
            windows.append({**local_result.diagnostics,'accepted':not bool(local_result.reason),
                            'purity':local_result.purity,'phase_cycles':local_result.cycles,
                            'reason':local_result.reason})
    result.diagnostics['windows'] = windows
    result.diagnostics['fit_side'] = fit_side
    return result


def wave_result_report(result, r):
    """JSON-safe accepted values and explicitly separate unvalidated candidates."""
    def finite(value):
        value = float(value)
        return value if np.isfinite(value) else None
    return {
        'accepted':not bool(result.reason), 'kz_rad_m':finite(result.kz),
        'kz_cm_inv':finite(result.kz/100), 'attenuation_m_inv':finite(result.alpha),
        'purity':finite(result.purity), 'phase_fit_R2':finite(result.quality),
        'phase_cycles':finite(result.cycles), 'candidate_spread_rad_m':finite(result.spread),
        'reflection_ratio_indicator':finite(result.reflection),
        'reference_component':result.component,
        'reference_radial_coordinate_m':float(r[result.radial_index]),
        'rejection_reasons':result.reason, **result.diagnostics,
    }
