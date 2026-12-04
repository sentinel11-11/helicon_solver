import json
import numpy as np
import pytest
import yaml

from postprocess import StoredField, analyze_saved_case
from test_wave_analysis import SyntheticSolver
from wave_analysis import _phase_trace, analyze_axial_wave


@pytest.mark.parametrize('k',[13.,-13.,42.,-42.])
def test_known_signed_waves_are_recovered(k):
    result=analyze_axial_wave(SyntheticSolver(k=k))
    assert not result.reason
    assert result.kz == pytest.approx(k,abs=.05)
    assert result.alpha == pytest.approx(1.8,abs=.05)
    assert result.diagnostics['rank_one_ceiling'] == pytest.approx(1,abs=1e-12)
    assert result.quality > .99


def test_independent_counterphase_fit_recovers_known_wave_number():
    result=analyze_axial_wave(SyntheticSolver(reflection=.9))
    two=result.diagnostics['two_wave']
    assert np.isnan(result.kz)
    assert two['identified']
    assert two['purity'] > .99999
    assert abs(two['kz']) == pytest.approx(13,abs=.08)
    assert 'reflection' in result.reason


def test_nonseparable_modes_cannot_be_promoted_by_a_linear_phase():
    s=SyntheticSolver()
    rshape=np.exp(-((s.r-.017)/.014)**2)[:,None]
    w1=np.exp(-1j*18*s.z);w2=np.exp(-1j*42*s.z)
    s.fields=[rshape*w1,rshape*w2,rshape*(w1+w2)]
    result=analyze_axial_wave(s)
    assert np.isnan(result.kz)
    assert result.diagnostics['rank_one_ceiling'] < .85
    assert result.purity <= result.diagnostics['rank_one_ceiling']+1e-10
    assert 'not axially separable' in result.reason


def test_phase_is_never_unwrapped_across_an_amplitude_gap():
    z=np.linspace(0,1,401);signal=np.exp(-1j*19*z)
    signal[160:200]=1e-10;signal[200:]*=np.exp(1j*2.7)
    phase,estimate=_phase_trace(z,signal)
    assert np.all(np.isnan(phase[160:200]))
    assert estimate['kz'] == pytest.approx(19,abs=1e-10)
    assert estimate['r2'] > .99999
    assert np.nanmax(abs(np.diff(phase))) < .1


def test_phase_quality_is_not_zeroed_just_because_cycles_fail():
    result=analyze_axial_wave(SyntheticSolver(k=4.))
    assert np.isnan(result.kz)
    assert 'insufficient phase cycles' in result.reason
    assert result.quality > .99999
    assert result.diagnostics['candidate_kz_rad_m'] == pytest.approx(4,abs=.05)


def test_good_subwindows_do_not_replace_a_bad_global_model():
    s=SyntheticSolver(k=30,alpha=.3)
    chirp=np.exp(-1j*60*(s.z-.6)**2/2)
    s.fields=[b*chirp for b in s.fields]
    result=analyze_axial_wave(s)
    assert np.isnan(result.kz)
    assert result.diagnostics['rank_one_ceiling'] > .999
    assert result.purity < .85
    assert len(result.diagnostics['windows']) == 3
    assert any(w['accepted'] for w in result.diagnostics['windows'])


@pytest.mark.parametrize('lo,hi',[(.20,.8),(.28,1.05),(.7,.5)])
def test_manual_windows_cannot_enter_source_absorber_or_buffer(lo,hi):
    s=SyntheticSolver();s.cfg['solver'].update(kz_fit_z_min_m=lo,kz_fit_z_max_m=hi)
    with pytest.raises(ValueError,match='window must stay downstream'):
        analyze_axial_wave(s)


def test_active_antenna_length_excludes_the_actual_source():
    s=SyntheticSolver();s.cfg['antenna']['active_length_m']=.3
    result=analyze_axial_wave(s)
    assert result.z[0] >= .15+.3+.02


@pytest.mark.parametrize('invalid',[float('nan'),float('inf')])
def test_nonfinite_data_are_rejected(invalid):
    s=SyntheticSolver();s.fields[0][45,400]=invalid
    with pytest.raises(ValueError,match='Nonfinite'):
        analyze_axial_wave(s)


def test_zero_signal_is_not_a_wave():
    s=SyntheticSolver();s.fields=[b*0 for b in s.fields]
    with pytest.raises(ValueError,match='Zero magnetic'):
        analyze_axial_wave(s)


def _archive(tmp_path):
    s=SyntheticSolver();s.cfg['plasma']={'radius':s.r0,'length':s.L}
    s.cfg['grid'].update(Nr=s.Nr,Nz=s.Nz,pml_r=4,radial_extent=.035)
    s.cfg['wave']={'frequency':10e6,'m_mode':1}
    s.cfg['solver']['kz_fit_window_diagnostics']=False
    (tmp_path/'case_config.yaml').write_text(yaml.safe_dump(s.cfg),encoding='utf8')
    archive=tmp_path/'fields.npz'
    np.savez(archive,r=s.r,z=s.z,B_r=s.fields[0],B_phi=s.fields[1],B_z=s.fields[2])
    return s,archive


def test_saved_recheck_does_not_change_raw_fields_or_old_dispersion(tmp_path):
    _,archive=_archive(tmp_path);before=archive.read_bytes()
    (tmp_path/'dispersion_scan.csv').write_text('original scan')
    result=analyze_saved_case(tmp_path,output_dir=tmp_path/'analysis')
    assert result['accepted']
    assert not result['field_solve_repeated']
    assert not result['archive_audit']['physical_validation_established']
    assert not result['provenance']['archive_metadata_verified']
    assert archive.read_bytes()==before
    assert (tmp_path/'dispersion_scan.csv').read_text()=='original scan'
    assert (tmp_path/'analysis'/'wavefit_postprocessed.json').exists()


def test_stale_archive_metadata_must_not_be_relabelled(tmp_path):
    s,archive=_archive(tmp_path)
    (tmp_path/'fields_metadata.json').write_text(json.dumps({'frequency_Hz':5e6,'m':1,
        'grid':[s.Nr,s.Nz],'boundary':{},'axis_regularization':'legacy'}))
    with pytest.raises(ValueError,match='disagrees'):
        StoredField(s.cfg,archive)


def test_configuration_hash_detects_changed_density_even_with_matching_grid(tmp_path):
    import hashlib
    s,archive=_archive(tmp_path)
    metadata={'frequency_Hz':1e7,'m':1,'grid':[s.Nr,s.Nz],
              'boundary':{},'axis_regularization':'legacy',
              'config_sha256':hashlib.sha256(yaml.safe_dump(s.cfg,sort_keys=True).encode('utf8')).hexdigest()}
    (tmp_path/'fields_metadata.json').write_text(json.dumps(metadata))
    original=StoredField(s.cfg,archive)
    assert original.provenance['full_configuration_verified']
    s.cfg['plasma']['n_e_peak']=2e18
    with pytest.raises(ValueError,match='full configuration hash'):
        StoredField(s.cfg,archive)


def test_postprocess_cannot_override_the_physical_operator(tmp_path):
    _archive(tmp_path)
    with pytest.raises(ValueError,match='Only wave-analysis settings'):
        analyze_saved_case(tmp_path,settings={'axis_regularization':'coupled_m1'})
