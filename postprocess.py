"""Re-analyze archived fields without another sparse factorization."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import scipy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from domain import physical_mask
from solver import HeliconSolver
from wave_analysis import wave_result_report


class StoredField:
    compute_wave_structure = HeliconSolver.compute_wave_structure

    def __init__(self, config: dict[str, Any], archive: Path):
        self.cfg = config
        self._solved = True
        self.provenance = {'archive_metadata_verified':False,'full_configuration_verified':False}
        self.audit_arrays = {}
        with np.load(archive, allow_pickle=False) as data:
            self.r = data['r'].copy()
            self.z = data['z'].copy()
            self._magnetic = tuple(data[name].copy() for name in ('B_r','B_phi','B_z'))
            for name in ('absorbed_power','dielectric_loss','physical_mask','B0_r','B0_z','ne'):
                if name in data:
                    self.audit_arrays[name] = data[name].copy()
        self.Nr, self.Nz = len(self.r),len(self.z)
        if [self.Nr,self.Nz] != [int(config['grid']['Nr']),int(config['grid']['Nz'])]:
            raise ValueError('Archived field grid does not match case_config.yaml')
        if min(self.Nr,self.Nz) < 2:
            raise ValueError('Archived grid is too short')
        self.r0,self.L = float(config['plasma']['radius']),float(config['plasma']['length'])
        self.dr,self.dz = float(self.r[1]-self.r[0]),float(self.z[1]-self.z[0])
        metadata_path = archive.parent/'fields_metadata.json'
        self.run_fingerprint = None
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding='utf8'))
            expected = (float(config['wave']['frequency']),int(config['wave'].get('m_mode',0)),[self.Nr,self.Nz])
            actual = (float(metadata['frequency_Hz']),int(metadata['m']),metadata['grid'])
            if expected != actual or metadata.get('boundary') != config.get('boundary',{}):
                raise ValueError('fields_metadata.json disagrees with case_config.yaml')
            if metadata.get('axis_regularization') != config.get('solver',{}).get('axis_regularization','legacy'):
                raise ValueError('Archived axis condition disagrees with case_config.yaml')
            if metadata.get('config_sha256') is not None:
                actual_config_hash=hashlib.sha256(yaml.safe_dump(config,sort_keys=True).encode('utf8')).hexdigest()
                if metadata['config_sha256'] != actual_config_hash:
                    raise ValueError('Archived full configuration hash disagrees with case_config.yaml')
                self.provenance['full_configuration_verified']=True
            self.provenance['metadata_checked_fields']=['frequency_Hz','m','grid','boundary','axis_regularization']
            self.run_fingerprint = metadata.get('source_fingerprint')
            self.provenance.update(archive_metadata_verified=True,source_fingerprint=self.run_fingerprint)
        self.provenance.update(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                               case_config_sha256=hashlib.sha256((archive.parent/'case_config.yaml').read_bytes()).hexdigest())

    def compute_magnetic_field(self):
        return self._magnetic


def _archive_audit(model, root):
    audit = {'physical_validation_established':False,'linear_residual_recomputed':False,
             'source_power_recomputed':False,
             'meaning':'archive consistency checks; not an independent Maxwell or mesh-convergence benchmark'}
    data = model.audit_arrays
    if 'absorbed_power' not in data:
        audit['absorption_check'] = 'unavailable'
        return audit
    q = data['absorbed_power'] + data.get('dielectric_loss',0.)
    mask = physical_mask(model.cfg,model.r,model.z,model.dr,model.dz)
    if q.shape != mask.shape or not np.all(np.isfinite(q[mask])):
        raise ValueError('Invalid physical absorption array in archive')
    if 'physical_mask' in data and not np.array_equal(data['physical_mask'].astype(bool),mask):
        raise ValueError('Archived physical mask disagrees with the configured domain')
    volume = 2*np.pi*model.r[:,None]*model.dr*model.dz
    power = float(np.sum(np.where(mask,q,0)*volume))
    negative = float(np.sum(np.where(mask,np.maximum(-q,0),0)*volume))
    total_abs = float(np.sum(np.where(mask,abs(q),0)*volume))
    audit.update(physical_absorbed_power_reintegrated_W=power,
                 negative_absorption_fraction=negative/max(total_abs,1e-300),
                 nonnegative_absorption_passed=negative <= 1e-10*max(total_abs,1e-300))
    path = root/'energy_budget.json'
    if path.is_file():
        budget = json.loads(path.read_text(encoding='utf8'))
        archived = budget['physical']['absorbed_power_W']
        relative = abs(power-archived)/max(abs(power),abs(archived),1e-300)
        audit.update(absorption_matches_energy_budget=relative < 1e-8,
                     absorption_reintegration_relative_difference=relative,
                     archived_boundary_passivity_passed=budget.get('boundary_passivity_passed'),
                     archived_surface_balance_defect=budget['physical']['relative_balance_defect'])
    return audit


def _plot_background_audit(model, target):
    if not all(name in model.audit_arrays for name in ('B0_r','B0_z','absorbed_power')):
        return
    from matplotlib import pyplot as plt
    data = model.audit_arrays
    fig,axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
    for rad in (.005,.017,.024):
        i = int(np.argmin(abs(model.r-rad)))
        magnitude = np.hypot(data['B0_r'][i],data['B0_z'][i])
        axes[0].plot(model.z*100,magnitude*1000,label=f'r={model.r[i]*100:.2f} cm')
    axes[0].set(ylabel='|B0|, mT',title='Prescribed background: a minimum in absorption is not by itself a minimum in B0')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
    mask = physical_mask(model.cfg,model.r,model.z,model.dr,model.dz)
    axial_abs = np.sum(np.where(mask,data['absorbed_power'],0)*2*np.pi*model.r[:,None]*model.dr,axis=0)
    axes[1].plot(model.z*100,axial_abs*1e9)
    axes[1].set(xlabel='z, cm',ylabel='absorbed power per length, nW/m',title='Physical absorption, integrated radially; absorber excluded')
    sections=model.cfg.get('plasma',{}).get('magnetic_field',{}).get('solenoid',{}).get('sections',[])
    for section in sections[:-1]:
        for ax in axes:ax.axvline(float(section['z_end_m'])*100,color='gray',ls='--',lw=.8)
    fig.tight_layout();fig.savefig(target/'background_absorption_audit.png',dpi=160);plt.close(fig)


def analyze_saved_case(case_dir: str|Path, settings: dict[str,float]|None=None,
                       output_dir: str|Path|None=None, *, plots=False) -> dict[str,Any]:
    root = Path(case_dir).resolve()
    config_path,field_path = root/'case_config.yaml',root/'fields.npz'
    if not config_path.is_file() or not field_path.is_file():
        raise FileNotFoundError(f'Missing case_config.yaml or fields.npz in {root}')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    model = StoredField(config,field_path)
    # Provenance is checked BEFORE applying postprocessing-only overrides.
    if settings:
        allowed={'kz_fit_z_min_m','kz_fit_z_max_m','kz_fit_min_cycles','kz_fit_min_purity',
                 'kz_fit_max_rad_m','kz_fit_max_alpha_m_inv','kz_r_min_fraction','kz_r_max_fraction',
                 'kz_fit_compare_two_waves','kz_fit_window_diagnostics'}
        if set(settings)-allowed:
            raise ValueError('Only wave-analysis settings can be overridden during postprocessing')
        config.setdefault('solver',{}).update(settings)
    model.compute_wave_structure()
    result = model.wave_result
    report = wave_result_report(result,model.r)
    report.update(case=root.name,frequency_Hz=float(config['wave']['frequency']),
                  m_mode=int(config['wave'].get('m_mode',0)),field_solve_repeated=False,
                  provenance=model.provenance,postprocessing_overrides=settings or {},
                  analysis_source_sha256=hashlib.sha256(Path(__file__).with_name('wave_analysis.py').read_bytes()).hexdigest(),
                  postprocess_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  runtime={'system':platform.system(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
                  archive_audit=_archive_audit(model,root))
    target = root if output_dir is None else Path(output_dir).resolve()
    target.mkdir(parents=True,exist_ok=True)
    (target/'wavefit_postprocessed.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    np.savez_compressed(target/'wave_analysis_traces.npz',z=result.z,phase=result.phase,
                        phase_fit=result.phase_fit,apparent_kz_rad_m=result.local_kz,
                        apparent_kz_low_rad_m=result.local_kz_low,apparent_kz_high_rad_m=result.local_kz_high)
    if plots:
        from diagnostics import Diagnostics
        diag=Diagnostics(model,str(target),config.get('output',{}).get('dpi',160))
        diag.plot_wave_structure();diag.plot_wave_analysis_diagnostics()
        _plot_background_audit(model,target)
    return report


def main(directory: str, *, all_cases=False,settings=None,output_dir=None,plots=True):
    root=Path(directory).resolve()
    cases=sorted(x.parent for x in root.glob('*/fields.npz')) if all_cases else [root]
    if not cases:
        raise ValueError(f'No archived field cases found in {root}')
    reports=[]
    for case in cases:
        destination=(Path(output_dir)/case.name if all_cases else Path(output_dir)) if output_dir else case/'wave_analysis_recheck'
        try:
            report=analyze_saved_case(case,settings,output_dir=destination,plots=plots)
            reports.append(report)
            label='accepted' if report['accepted'] else 'rejected'
            print(f"[{label}] {case.name}: signed kz={report['kz_cm_inv']} cm^-1; rank-one ceiling={report['rank_one_ceiling']:.3f}; {report['rejection_reasons']}")
        except (ValueError,KeyError,OSError,RuntimeError) as exc:
            print(f'[error] {case.name}: {type(exc).__name__}: {exc}')
    if all_cases and reports:
        target=Path(output_dir) if output_dir else root/'wave_analysis_recheck'
        target.mkdir(parents=True,exist_ok=True)
        with (target/'wavefit_postprocessed.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            keys=['case','frequency_Hz','m_mode','accepted','kz_rad_m','kz_cm_inv','attenuation_m_inv',
                  'purity','rank_one_ceiling','phase_cycles','observed_phase_cycles','rejection_reasons']
            writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(reports)
    return reports


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',help='case directory, or scan directory with --all')
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--output',help='new destination; raw field and original dispersion files are not changed')
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--z-min',type=float,help='explicit downstream physical window start, m')
    parser.add_argument('--z-max',type=float,help='explicit downstream physical window end, m')
    parser.add_argument('--min-cycles',type=float)
    parser.add_argument('--min-purity',type=float)
    args=parser.parse_args()
    settings={key:value for key,value in [('kz_fit_z_min_m',args.z_min),('kz_fit_z_max_m',args.z_max),
              ('kz_fit_min_cycles',args.min_cycles),('kz_fit_min_purity',args.min_purity)] if value is not None}
    if not main(args.directory,all_cases=args.all,settings=settings,output_dir=args.output,plots=not args.no_plots):
        raise SystemExit(1)
