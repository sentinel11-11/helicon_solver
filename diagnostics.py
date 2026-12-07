from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec


class Diagnostics:
    def __init__(self, solver, results_dir="results", dpi=200):
        self.solver = solver
        self.results_dir = results_dir
        self.dpi = int(dpi)
        os.makedirs(results_dir, exist_ok=True)

    def _save(self, fig, name):
        s = self.solver
        tag = (f"f={float(s.cfg['wave']['frequency'])/1e6:g} MHz | m={int(s.cfg['wave'].get('m_mode', 0))} | "
               f"{s.cfg.get('boundary', {}).get('pml_formulation', 'legacy_stretched')} | "
               f"axis={s.cfg.get('solver', {}).get('axis_regularization', 'legacy')} | "
               f"field grid={s.Nr}x{s.Nz}")
        if hasattr(s, "dispersion_grid_Nr"):
            tag += f" | radial Nr={s.dispersion_grid_Nr}"
        if getattr(s, "run_fingerprint", None):
            tag += f" | id={s.run_fingerprint[:10]}"
        fig.text(.01, .002, tag, fontsize=5, color="gray")
        path = os.path.join(self.results_dir, name)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {path}")

    def _physical_radial_count(self):
        """Number of radial cell centres outside the radial absorbing layer."""
        s = self.solver
        cells = int(s.cfg["grid"].get("pml_r", 0))
        return max(0, s.Nr - cells)

    def _mark_radial_absorber(self, ax):
        s = self.solver
        cells = int(s.cfg["grid"].get("pml_r", 0))
        if cells:
            start = s.r_extent - cells * s.dr
            ax.axhline(start * 100, color="cyan", linestyle=":", linewidth=0.9,
                       label="radial absorber start")

    def _mark_axial_regions(self, ax):
        s = self.solver
        start = float(s.z[0]-0.5*s.dz)
        end = float(s.z[-1]+0.5*s.dz)
        if start < -1e-12:
            ax.axvspan(start*100, 0, color="gray", alpha=0.15, label="artificial buffer")
            ax.axvline(0, color="gray", ls="--", lw=0.8)
        if end > s.L+1e-12:
            ax.axvspan(s.L*100, end*100, color="gray", alpha=0.15, label="artificial buffer")
            ax.axvline(s.L*100, color="gray", ls="--", lw=0.8)
        width = int(s.cfg["grid"].get("pml_z", 0))*s.dz
        if width:
            for left, right in ((start, start+width), (end-width, end)):
                ax.axvspan(left*100, right*100, facecolor="none", edgecolor="gray",
                           hatch="///", linewidth=0, alpha=0.4)
                label = "absorber" if s.cfg.get("boundary", {}).get("pml_formulation") == "passive_absorber" else "PML"
                ax.text((left+right)*50, 0.98, label, ha="center", va="top", fontsize=6,
                        rotation=90, color="gray", transform=ax.get_xaxis_transform())

    def plot_field_map(self):
        s = self.solver
        fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
        radial_count = self._physical_radial_count()
        fields = [np.abs(s.Er[:radial_count]), np.abs(s.Ephi[:radial_count]), np.abs(s.Ez[:radial_count])]
        titles = [r"$|E_r(r,z)|$", r"$|E_\phi(r,z)|$", r"$|E_z(r,z)|$"]
        for ax, E, title in zip(axes, fields, titles):
            vmax = float(np.max(E))
            if not np.isfinite(vmax) or vmax <= 0:
                vmax = 1.0
            vmin = max(vmax * 1e-5, np.finfo(float).tiny)
            im = ax.pcolormesh(s.z * 100, s.r[:radial_count] * 100, E, shading="auto",
                               cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax))
            ax.axvspan(float(s.cfg["antenna"]["z_position"]) * 100,
                       (float(s.cfg["antenna"]["z_position"]) + float(s.cfg["antenna"]["length"])) * 100,
                       color="cyan", alpha=0.12, label="antenna region")
            ax.axhline(s.r0 * 100, color="deepskyblue", linestyle="--", linewidth=1.1, label="plasma edge")
            self._mark_radial_absorber(ax)
            ax.set_ylabel("r, cm")
            ax.set_title(title)
            self._mark_axial_regions(ax)
            ax.grid(False)
            fig.colorbar(im, ax=ax, label="V/m (magnitude)")
        axes[-1].set_xlabel("z, cm")
        self._save(fig, "field_map_vector.png")

    def plot_radial_profiles(self, z_positions=None):
        s = self.solver
        if z_positions is None:
            z_positions = s.cfg["scan"]["z_positions"]
        fig, ax = plt.subplots(figsize=(8, 5))
        radial_count = self._physical_radial_count()
        for z0 in z_positions:
            if not (0 <= float(z0) <= s.L):
                continue
            j = int(np.argmin(np.abs(s.z - float(z0))))
            ax.plot(s.r[:radial_count] * 100, np.abs(s.Ez[:radial_count, j]), label=f"z = {s.z[j]*100:.1f} cm")
        ax.set_xlabel("r, cm")
        ax.set_ylabel(r"$|E_z|$, V/m")
        ax.set_title("Radial profiles of the axial electric field")
        ax.legend()
        ax.grid(True, alpha=0.3)
        self._save(fig, "radial_profiles.png")

    def plot_wave_structure(self):
        s = self.solver
        k_local, alpha_local = s.compute_wave_structure()
        z_slice = s.kz_z
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        phase = getattr(s, "kz_phase", None)
        if phase is not None and len(phase) == len(z_slice):
            axes[0].plot(z_slice * 100, phase, "k.", ms=3, label="unwrapped phase")
            if getattr(s, "kz_fit_reliable", False) and np.isfinite(k_local):
                fit = s.kz_phase_fit
                axes[0].plot(z_slice * 100, fit, "r-", lw=1.5,
                             label=f"accepted fit: signed kz={k_local/100:.4f} 1/cm")
            axes[0].set_ylabel("phase, rad")
            axes[0].set_title(
                f"Downstream phase fit [{'accepted' if s.kz_fit_reliable else 'REJECTED'}] "
                f"({getattr(s, 'kz_component', 'unknown')}; "
                f"quality={getattr(s, 'kz_fit_quality', 0):.2f}; "
                f"cycles={getattr(s, 'kz_phase_cycles', 0):.2f})"
            )
            axes[0].legend()
        else:
            axes[0].text(0.5, 0.5, f"kz = {k_local/100:.4f} 1/cm",
                         transform=axes[0].transAxes, ha="center", va="center")
        axes[0].grid(True, alpha=0.3)

        if np.ndim(alpha_local) == 0:
            alpha_plot = np.full_like(z_slice, float(alpha_local))
        else:
            alpha_plot = np.asarray(alpha_local)
            if alpha_plot.size != z_slice.size:
                alpha_plot = np.resize(alpha_plot, z_slice.size)
        if np.any(np.isfinite(alpha_plot)):
            axes[1].plot(z_slice * 100, alpha_plot / 100, "b-", lw=1.5)
        else:
            import textwrap
            axes[1].text(.03,.85,"No accepted attenuation estimate.\n"+
                         textwrap.fill(getattr(s,'kz_fit_reason','fit rejected'),100),
                         transform=axes[1].transAxes,va='top',fontsize=9)
            axes[1].set_ylim(-1,1)
        axes[1].set_xlabel("z, cm")
        axes[1].set_ylabel(r"$\alpha$, 1/cm")
        axes[1].set_title("Estimated amplitude attenuation coefficient")
        axes[1].grid(True, alpha=0.3)
        self._save(fig, "wave_structure.png")

    def plot_wave_analysis_diagnostics(self):
        s = self.solver
        s.compute_wave_structure()
        report = s.kz_wave_diagnostics
        fig, axes = plt.subplots(3,1,figsize=(10,9))
        axes[0].plot(s.kz_z*100,s.kz_local_phase/100,label='median apparent phase slope')
        axes[0].fill_between(s.kz_z*100,s.kz_local_phase_low/100,s.kz_local_phase_high/100,
                             alpha=.2,label='10-90% spread across traces')
        axes[0].axhline(0,color='gray',lw=.8)
        axes[0].set(xlabel='z, cm',ylabel='apparent kz, 1/cm',
                    title='Adjacent-sample phase slopes (diagnostic, not local modal dispersion)')
        axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
        reports = [dict(report,purity=s.kz_fit_purity,accepted=s.kz_fit_reliable)] + report.get('windows',[])
        labels = ['full window'] + [f"{v['window_z_m'][0]*100:.1f}-{v['window_z_m'][1]*100:.1f} cm" for v in reports[1:]]
        x = np.arange(len(reports))
        axes[1].bar(x-.17,[v['purity'] for v in reports],width=.34,label='single exponential')
        axes[1].bar(x+.17,[v['rank_one_ceiling'] for v in reports],width=.34,label='rank-one upper bound')
        axes[1].axhline(report['thresholds']['min_purity'],color='black',ls='--',label='required purity')
        axes[1].set(xticks=x,xticklabels=labels,ylim=(0,1.08),ylabel='normalized trace energy fraction',
                    title='All predefined windows are reported; none replaces the global result')
        axes[1].legend(fontsize=8,ncol=3)
        for i,v in enumerate(reports):
            axes[2].plot(i,v['candidate_kz_rad_m']/100,'o' if v['accepted'] else 'x',color='black',ms=8)
            axes[2].annotate('accepted' if v['accepted'] else 'rejected',(i,v['candidate_kz_rad_m']/100),
                             xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
        axes[2].set(xticks=x,xticklabels=labels,ylabel='candidate signed kz, 1/cm',
                    title='Candidates remain unvalidated when phase, purity or support checks fail')
        axes[2].margins(y=.4);axes[2].grid(alpha=.25)
        fig.tight_layout(pad=2)
        self._save(fig,'wave_analysis_diagnostics.png')

    def plot_magnetic_field_map(self):
        s = self.solver
        fields = s.compute_magnetic_field()
        titles = (r"$B_r$", r"$B_{\phi}$", r"$B_z$")
        fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey=True)
        for row, (field, title) in enumerate(zip(fields, titles)):
            radial_count = self._physical_radial_count()
            field = field[:radial_count]
            magnitude = np.abs(field)
            peak = max(float(magnitude.max()), np.finfo(float).tiny)
            image = axes[row, 0].pcolormesh(
                s.z * 100, s.r[:radial_count] * 100, magnitude, shading="auto", cmap="inferno",
                norm=LogNorm(vmin=max(peak * 1e-5, np.finfo(float).tiny), vmax=peak),
            )
            fig.colorbar(image, ax=axes[row, 0], label="|B|, T")
            phase = np.ma.masked_where(magnitude < peak * 1e-4, np.angle(field))
            image = axes[row, 1].pcolormesh(
                s.z * 100, s.r[:radial_count] * 100, phase, shading="auto", cmap="twilight",
                vmin=-np.pi, vmax=np.pi,
            )
            fig.colorbar(image, ax=axes[row, 1], label="phase, rad")
            axes[row, 0].set_title(f"{title}: amplitude")
            axes[row, 1].set_title(f"{title}: phase")
            axes[row, 0].set_ylabel("r, cm")
            for ax in axes[row]:
                ax.axhline(s.r0 * 100, ls="--", lw=0.8, color="deepskyblue")
                self._mark_radial_absorber(ax)
                self._mark_axial_regions(ax)
        for ax in axes[-1]:
            ax.set_xlabel("z, cm")
        fig.tight_layout()
        self._save(fig, "magnetic_field_map.png")

    def plot_magnetic_profiles(self, z_positions=None):
        s = self.solver
        if z_positions is None:
            z_positions = s.cfg["scan"]["z_positions"]
        fields = s.compute_magnetic_field()
        titles = (r"$|B_r|$", r"$|B_{\phi}|$", r"$|B_z|$")
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True)
        radial_count = self._physical_radial_count()
        for z in z_positions:
            if not 0 <= float(z) <= s.L:
                continue
            iz = int(np.argmin(np.abs(s.z - float(z))))
            for ax, field in zip(axes, fields):
                ax.plot(s.r[:radial_count] * 100, np.abs(field[:radial_count, iz]), label=f"z={s.z[iz]*100:.1f} cm")
        for ax, title in zip(axes, titles):
            ax.set(title=title, xlabel="r, cm", ylabel="|B|, T")
            ax.axvline(s.r0 * 100, ls="--", lw=0.8, color="gray")
            ax.grid(True, alpha=0.3)
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        self._save(fig, "magnetic_radial_profiles.png")

    def plot_eigenmode_profile(self, mode):
        """Plot the radial electric-field eigenvector for the selected k_z branch."""
        s = self.solver
        fig, ax = plt.subplots(figsize=(8, 5))
        r_mode = np.asarray(mode.get("r", s.r))
        radial_pml = int(s.cfg["grid"].get("dispersion_pml_r", s.cfg["grid"].get("pml_r", 0)))
        dr_mode = float(r_mode[1] - r_mode[0]) if r_mode.size > 1 else 0.0
        radial_count = max(0, r_mode.size - radial_pml)
        r_plot = r_mode[:radial_count]
        profiles = [np.abs(np.asarray(mode[key])[:radial_count]) for key in ("Er", "Ephi", "Ez")]
        common_peak = max(max(float(np.max(values)) for values in profiles), np.finfo(float).tiny)
        for values, label in zip(profiles, (r"$|E_r|$", r"$|E_\\phi|$", r"$|E_z|$")):
            ax.plot(r_plot * 100, values / common_peak, label=label)
        if radial_pml:
            ax.axvline((s.r_extent - radial_pml * dr_mode) * 100, color="cyan",
                       linestyle=":", linewidth=0.9, label="radial absorber start")
        kz = mode["kz"]
        ax.set_xlabel("r, cm")
        ax.set_ylabel("relative amplitude (shared normalization)")
        ax.set_title(f"Radial eigenmode profile: kz={kz.real/100:.4f} cm$^{{-1}}$, "
                     f"Im(kz)={kz.imag/100:.4f} cm$^{{-1}}$")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self._save(fig, "eigenmode_radial_profile.png")

    def plot_absorbed_power(self):
        s = self.solver
        P = s.compute_absorbed_power()
        P = np.where(s.physical_domain_mask(), P, np.nan)
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.pcolormesh(s.z * 100, s.r * 100, P, shading="auto", cmap="hot")
        ax.set_xlabel("z, cm")
        ax.set_ylabel("r, cm")
        ax.set_title("Estimated absorbed power density")
        self._mark_axial_regions(ax)
        fig.colorbar(im, ax=ax, label=r"W/m$^3$")
        self._save(fig, "absorbed_power.png")
        positive = P[np.isfinite(P) & (P > 0)]
        if positive.size:
            peak = float(np.max(positive))
            floor = max(float(np.min(positive)), peak*1e-6)
            if floor < peak:
                fig, ax = plt.subplots(figsize=(10,6))
                values = np.ma.masked_where(~np.isfinite(P) | (P <= 0), P)
                im = ax.pcolormesh(s.z*100,s.r*100,values,shading="auto",cmap="hot",
                                   norm=LogNorm(vmin=floor,vmax=peak))
                ax.set(xlabel="z, cm",ylabel="r, cm",
                       title="Absorbed power density, logarithmic scale (up to 6 decades)")
                ax.axhline(s.r0*100,color="cyan",ls="--",lw=.8)
                self._mark_axial_regions(ax)
                fig.colorbar(im,ax=ax,label=r"W/m$^3$")
                self._save(fig,"absorbed_power_log.png")

    def plot_poynting(self):
        s = self.solver
        Sz = s.compute_poynting_z(physical_only=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        lim = float(np.nanmax(np.abs(Sz)))
        im = ax.pcolormesh(s.z * 100, s.r * 100, Sz, shading="auto", cmap="RdBu_r",
                           vmin=-lim if lim else None, vmax=lim if lim else None)
        ax.set_xlabel("z, cm")
        ax.set_ylabel("r, cm")
        ax.set_title("Physical-domain axial Poynting flux")
        self._mark_axial_regions(ax)
        fig.colorbar(im, ax=ax, label=r"W/m$^2$")
        self._save(fig, "poynting.png")

    def plot_power_budget(self):
        s = self.solver
        mask = s.physical_domain_mask()
        radial, axial = s.compute_poynting()
        weights = 2*np.pi*s.r[:, None]*s.dr
        flux = np.sum(np.where(mask, axial, 0)*weights, axis=0)
        absorption = s.compute_absorbed_power()+s.compute_material_absorption()
        absorbed_per_m = np.sum(np.where(mask, absorption, 0)*weights, axis=0)
        source = np.asarray(s.source_current).reshape(3, s.Nr, s.Nz)
        fields = np.stack((s.Er, s.Ephi, s.Ez))
        supplied = -0.5*np.real(np.sum(fields*np.conj(source), axis=0))
        supplied_per_m = np.sum(np.where(mask, supplied, 0)*weights, axis=0)
        active = np.any(mask, axis=0)
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(s.z[active]*100, flux[active], label="signed axial power")
        axes[0].axhline(0, color="gray", lw=0.8)
        axes[0].set_ylabel("Pz, W")
        axes[0].set_title("Power accounting in the physical domain, absorbing layers excluded")
        axes[1].plot(s.z[active]*100, absorbed_per_m[active], label="plasma + material absorption")
        axes[1].plot(s.z[active]*100, supplied_per_m[active], label="antenna power supplied")
        axes[1].set(xlabel="z, cm", ylabel="W/m")
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        self._save(fig, "power_budget.png")

    def plot_dispersion_map(self):
        s = self.solver
        freqs = s.cfg["wave"]["frequencies"]
        n_e = s.params.n_e
        B0 = s.params.B0
        if getattr(s.background, "magnetic_metadata", {}).get("model") == "plmm_assembly":
            z_ref = float(s.cfg.get("solver", {}).get("dispersion_z_m", s.L / 2))
            iz = int(np.argmin(np.abs(s.z - z_ref)))
            profile = s.background.n_e[:, iz]
            field = np.hypot(s.background.B_r[:, iz], s.background.B_z[:, iz])
            active = profile > max(float(np.max(profile)) * 1e-8, 0.0)
            if np.any(active):
                n_e = float(np.average(profile[active], weights=profile[active]))
                B0 = float(np.average(field[active], weights=profile[active]))
        from plasma import configured_theoretical_kz
        theory_model = str(s.cfg.get("solver", {}).get("theory_model", "whistler")).lower()
        theory_label = "parallel full-Stix branch" if theory_model in ("full_stix", "stix", "parallel_stix") else "quasi-parallel whistler estimate"
        k_vals = [configured_theoretical_kz(2 * np.pi * f, n_e, B0,
                                            s.cfg["plasma"], s.cfg.get("solver", {})) for f in freqs]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(np.asarray(freqs) / 1e6, np.asarray([abs(k) for k in k_vals]) / 100,
                "o-", lw=2, label=theory_label)
        ax.set_xlabel("f, MHz")
        ax.set_ylabel(r"$k_z$, cm$^{-1}$")
        ax.set_title(f"{theory_label} (not full H/TG eigenmodes)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self._save(fig, "dispersion_map.png")

    def plot_probe_scan(self, probe_results):
        zs = np.array([r["z"] for r in probe_results])
        rs = np.array([r["r"] for r in probe_results])
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        for col, (suffix, label) in enumerate((("r", r"$B_r$"), ("phi", r"$B_\phi$"), ("z", r"$B_z$"))):
            amp = np.array([r[f"absV{suffix}"] for r in probe_results])
            phase = np.array([r[f"phaseB{suffix}"] for r in probe_results])
            sca = axes[0, col].scatter(zs * 100, rs * 100, c=amp, cmap="viridis", s=40)
            axes[0, col].set_title(f"{label}: induced |V|")
            axes[0, col].set_xlabel("z, cm")
            axes[0, col].set_ylabel("r, cm")
            fig.colorbar(sca, ax=axes[0, col])
            scp = axes[1, col].scatter(zs * 100, rs * 100, c=phase, cmap="twilight", s=40)
            axes[1, col].set_title(f"{label}: magnetic phase")
            axes[1, col].set_xlabel("z, cm")
            axes[1, col].set_ylabel("r, cm")
            fig.colorbar(scp, ax=axes[1, col])
        self._save(fig, "probe_scan.png")

    def compare_with_theory(self, k_eigenmode=None):
        s = self.solver
        from plasma import configured_theoretical_kz
        from solver import select_dispersion_mode
        if k_eigenmode is None:
            modes = s.compute_dispersion_modes()
        n_reference = float(getattr(s, "dispersion_reference_n_e", s.params.n_e))
        b_reference = float(getattr(s, "dispersion_reference_B0_T", s.params.B0))
        k_theory = configured_theoretical_kz(
            s.omega, n_reference, b_reference, s.cfg["plasma"], s.cfg.get("solver", {}),
            m_mode=s.cfg["wave"].get("m_mode", 0)
        )
        k_sim, _ = s.compute_wave_structure()
        quality = float(getattr(s, "kz_fit_quality", 0.0))
        if k_eigenmode is None:
            k_eigenmode = select_dispersion_mode(modes, abs(k_theory),
                require_resolved=s.cfg.get("solver", {}).get("strict_radial_validation", False))
        eigen_resolved = bool(k_eigenmode.get("radial_grid_resolved", False)) if isinstance(k_eigenmode, dict) else False
        eigen_roughness = float(k_eigenmode.get("radial_grid_oscillation", float("nan"))) if isinstance(k_eigenmode, dict) else float("nan")
        k_eigenmode = k_eigenmode["kz"] if isinstance(k_eigenmode, dict) else complex(k_eigenmode)

        fig, ax = plt.subplots(figsize=(8, 5))
        theory_model = str(s.cfg.get("solver", {}).get("theory_model", "whistler")).lower()
        theory_label = "Full Stix\nparallel branch" if theory_model in ("full_stix", "stix", "parallel_stix") else "Whistler\nasymptote"
        labels = [theory_label, "Radial eigenmode\n(mesh-screened)" if eigen_resolved else "Radial eigenmode\n(UNVERIFIED)"]
        values = [abs(k_theory.real) / 100, abs(k_eigenmode.real) / 100]
        colors = ["steelblue", "seagreen" if eigen_resolved else "gray"]
        if np.isfinite(k_sim):
            labels.append("Driven-field\nphase fit")
            values.append(abs(k_sim) / 100)
            colors.append("coral")
        ax.bar(labels, values, color=colors)
        ax.set_ylabel(r"$|\mathrm{Re}(k_z)|$, cm$^{-1}$")
        ax.set_title("Asymptotic theory, radial eigenmode and source-driven field")
        ax.grid(True, alpha=0.3, axis="y")
        self._save(fig, "theory_vs_sim.png")

        err_eigen = abs(abs(k_eigenmode.real) - abs(k_theory)) / max(abs(k_theory), 1e-30) * 100
        err_field = (
            abs(abs(k_sim) - abs(k_theory)) / max(abs(k_theory), 1e-30) * 100
            if np.isfinite(k_sim) else float("nan")
        )
        print(f"[theory reference] k_z = {abs(k_theory)/100:.5f} 1/cm")
        print(f"[radial eigenmode]   k_z = {k_eigenmode.real/100:.5f} 1/cm, "
              f"Im(k_z) = {k_eigenmode.imag/100:.5f} 1/cm")
        if not eigen_resolved:
            print(f"[mesh warning] Unverified radial structure (roughness={eigen_roughness:.3f}); "
                  "do not treat the selected eigenvalue as a physical result")
        if np.isfinite(k_sim):
            print(f"[driven-field fit]   k_z = {abs(k_sim)/100:.5f} 1/cm, phase-fit R^2={quality:.3f}")
        else:
            print(f"[driven-field fit]   rejected: {getattr(s, 'kz_fit_reason', 'insufficient evidence')}")
        print(f"[eigenmode delta vs asymptote] {err_eigen:.2f}% (comparison indicator, not a guaranteed error bound)")
        if np.isfinite(err_field):
            print(f"[field-fit delta vs asymptote] {err_field:.2f}% (source-driven field may contain several modes)")
        f_lh = np.sqrt(s.stix.omega_ci * s.stix.omega_ce) / (2 * np.pi)
        if f_lh > 0 and abs(s.omega / (2 * np.pi) - f_lh) / f_lh < 0.2:
            print(f"[physics warning] f={s.omega/(2*np.pi)/1e6:.3f} MHz is near f_LH≈{f_lh/1e6:.3f} MHz; "
                  "the parallel reference branch is not a full radial H/TG dispersion solution here.")
        formulation = self.solver.cfg.get("boundary", {}).get("pml_formulation", "legacy_stretched")
        print(f"[NOTE] The local radial eigenmode uses this code's discretized cold-plasma model and {formulation} boundary; "
              "it is not a full Chen/Arnush H-TG benchmark until boundary/model convergence is checked.")
        return k_theory, k_sim, err_field
