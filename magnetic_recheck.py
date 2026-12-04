"""Audit the uniform-winding solenoid integral without an RF-field solve."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from scipy.constants import mu_0

from main import load_config
from magnetic_system import _solenoid_field


def audit(config_path,output=None):
    cfg=load_config(config_path)
    original=cfg['plasma']['magnetic_field']
    if original.get('model') != 'plmm_assembly':
        raise ValueError('This audit requires the plmm_assembly magnetic model')
    length=float(cfg['plasma']['length']);radius=float(cfg['plasma']['radius'])
    r=np.linspace(0,radius,9);z=np.linspace(0,length,801)
    R,Z=np.meshgrid(r,z,indexing='ij')
    fields={}
    for label,method,samples in [('legacy16','legacy_equal_endpoints',16),
                                 ('gauss64','gauss_legendre',64),('gauss128','gauss_legendre',128)]:
        spec=copy.deepcopy(original);spec['solenoid']['axial_quadrature']=method
        for section in spec['solenoid']['sections']:
            section['axial_samples']=samples;section.pop('axial_quadrature',None)
        fields[label]=_solenoid_field(R,Z,spec,length)
    expected=np.zeros_like(z)
    coil_radius=float(original['solenoid']['radius_m'])
    for section in original['solenoid']['sections']:
        a,b=float(section['z_start_m']),float(section['z_end_m'])
        density=float(section['turns'])/(b-a)
        current=float(section['current_A'])*float(section.get('current_sign',1.))
        expected+=mu_0*density*current/2*((z-a)/np.sqrt(coil_radius**2+(z-a)**2)
                    -(z-b)/np.sqrt(coil_radius**2+(z-b)**2))
    fine=fields['gauss128'];scale=float(np.max(np.hypot(*fine)))
    error64=float(np.max(np.hypot(fields['gauss64'][0]-fine[0],fields['gauss64'][1]-fine[1]))/scale)
    result={'scope':'solenoid only, uniform winding density; no magnets, no RF solve, no experimental calibration',
            'gauss64_vs_gauss128_relative_max_vector_change':error64,
            'gauss64_axis_error_vs_analytic_finite_solenoid':float(np.max(abs(fields['gauss64'][1][0]-expected))/np.max(abs(expected))),
            'original_config':str(Path(config_path).name),'physical_mode_validated':False}
    target=Path(output) if output else Path(config_path).resolve().parent/'results_magnetic_recheck'
    target.mkdir(parents=True,exist_ok=True)
    (target/'magnetic_recheck.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    normalization=original.get('normalization',{});center=float(normalization.get('center_m',length/2));window=float(normalization.get('window_m',length/4))
    ref=(z>=center-window)&(z<=center+window)
    target_b=float(normalization.get('target_B0_T',cfg['plasma']['B0']))
    normalized={label:np.hypot(*field)*(target_b/np.mean(field[1][0,ref])) for label,field in fields.items()}
    with (target/'solenoid_sampling.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream);writer.writerow(['r_m','z_m','legacy16_T','gauss64_T','gauss128_T'])
        for i,rr in enumerate(r):
            writer.writerows([rr,zz,*[normalized[label][i,j] for label in fields]] for j,zz in enumerate(z))
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    i=np.argmin(abs(r-.017))
    for label,style in [('legacy16','--'),('gauss64','-'),('gauss128',':')]:
        axes[0].plot(z*100,normalized[label][i]*1000,style,label=label)
    axes[0].set(ylabel='|B0|, mT',title=f'Solenoid integral, r={r[i]*100:.2f} cm; equal axis-mean normalization')
    axes[0].legend();axes[0].grid(alpha=.25)
    error=np.max(np.hypot(fields['gauss64'][0]-fine[0],fields['gauss64'][1]-fine[1]),axis=0)/scale
    axes[1].plot(z*100,error);axes[1].set(xlabel='z, cm',ylabel='relative vector difference',title='Gauss64 vs Gauss128 inside the plasma radius')
    axes[1].grid(alpha=.25);fig.tight_layout();fig.savefig(target/'solenoid_sampling.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='config_phase_corrected_10MHz_200x800.yaml')
    parser.add_argument('--output')
    args=parser.parse_args();audit(args.config,args.output)
