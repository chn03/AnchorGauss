import copy
import json
import shutil
from types import SimpleNamespace

import pytest
import torch
import yaml

from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as experiment
from tools import ablate_architecture as arch
from tools.v2_tv_common import calibrate_voxel_bundle
from med_guidance.frozen_volume_regularizer import (
    FrozenVolumeRegularizer, file_digest, save_bundle, validate_fixed_config)
from med_guidance.growth_comparison import CONFIG_KEYS, validate_config
from med_guidance.regional_allocation import project_volume, volume_digest
from med_guidance.regularization_components import derive_bundle
from test_frozen_regularization import build_bundle


def native():
    base = yaml.safe_load((v2.BASELINE/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    return v2.make_configs(base)['V0_3dgr']


def test_interventions_retain_v2_and_separate_initialization_capacity_tv():
    source = native()
    before = copy.deepcopy(source)
    configs = experiment.make_configs(source)
    assert source == before
    assert len(configs) == 11  # 9 new measured conditions + 2 shared warmups
    assert {k for k in source if source[k]!=configs['C1_freeze'][k]} == {'freeze_densify_after_low_res'}
    for cfg in configs.values():
        for key in ('acquisition_protocol', 'acquisition_protocol_record', 'projection_loss_normalization',
                    'low_reso_supervision_mode', 'initialization_downsample_mode', 'transition_iters',
                    'max_iter', 'non_xyz_lr_decay_start', 'non_xyz_lr_decay_end', 'tv_weight', 'ablation_seed'):
            assert cfg[key] == source[key]
        assert not cfg['med_guidance']['enabled']
        assert cfg['early_stop_patience'] == 0
    assert configs['C2_growth_low']['growth_comparison_initialization'] == 'low'
    assert configs['C3_growth_full']['growth_comparison_initialization'] == 'full'
    for name in ['C2_growth_low','C3_growth_full','W_growth_full','T4_growth_edge','T5_growth_structure']:
        validate_config(configs[name])
    for name in ['C4_fixed_full','W_fixed','T1_fixed_uniform','T2_fixed_edge','T3_fixed_structure']:
        assert validate_fixed_config(configs[name]) == 300000
    for name in ('C3_growth_full','T4_growth_edge','T5_growth_structure'):
        assert all(configs[name][k] == configs['W_growth_full'][k] for k in CONFIG_KEYS)
    assert configs['W_fixed']['max_iter'] == configs['W_growth_full']['max_iter'] == 15000
    assert configs['W_fixed']['stop_after_step'] == configs['W_growth_full']['stop_after_step'] == 5000
    assert all('stop_after_step' not in configs[c] for c in experiment.BRANCHES)
    assert configs['T1_fixed_uniform']['frozen_regularization_mode']=='uniform'
    with pytest.raises(ValueError, match="projection_loss_normalization='ray'; expected 'voxel'"):
        experiment.make_configs(dict(source, projection_loss_normalization='ray'))


def test_voxel_scaled_tv_matches_ten_percent_of_actual_projection_gradient(tmp_path):
    reference, projector, observed, checkpoint, raw_path, raw = build_bundle(tmp_path)
    hashes = {k: volume_digest(v) for k,v in raw['features'].items()}
    original_coefficients = dict(raw['coefficients'])
    original_norm = raw['metadata']['data_gradient_norm']
    calibrated = calibrate_voxel_bundle(raw, file_digest(raw_path), reference.shape)
    scale = reference.shape[-1]/.128
    assert calibrated['metadata']['projection_gradient_scale'] == pytest.approx(scale**2)
    assert calibrated['metadata']['data_gradient_norm'] == pytest.approx(original_norm*scale**2)
    assert raw['coefficients'] == original_coefficients
    assert raw['metadata']['data_gradient_norm'] == original_norm
    assert hashes == {k: volume_digest(v) for k,v in calibrated['features'].items()}
    path = tmp_path/'voxel.pt'
    save_bundle(path, calibrated)
    edge = derive_bundle(calibrated, file_digest(path), 'gradient_edge')
    edge_path = tmp_path/'edge.pt'
    save_bundle(edge_path, edge)
    query = reference.clone().requires_grad_(True)
    data_gradient, = torch.autograd.grad(((project_volume(projector,query)-observed)*scale).square().mean(),query)
    for prior,mode in [(path,'uniform'),(path,'structure'),(edge_path,'structure')]:
        regularizer = FrozenVolumeRegularizer(prior,file_digest(prior),file_digest(checkpoint),300000,mode,5000,ramp=0)
        volume=reference.clone().requires_grad_(True)
        gradient,=torch.autograd.grad(regularizer.loss(volume,5000),volume)
        assert float(gradient.double().norm()/data_gradient.double().norm()) == pytest.approx(.1,rel=3e-5)
    with pytest.raises(ValueError,match='double calibration'):
        calibrate_voxel_bundle(calibrated,'unused',reference.shape)


def scores(psnr):
    return dict(zip(arch.METRICS,(psnr,.5,.01)))


def test_full_history_includes_early_peak_and_does_not_fill_pending_metrics():
    warm=dict(evaluations={'4400':scores(24.),'5000':scores(23.)})
    branch=dict(evaluations={'5100':scores(23.1),'15000':scores(22.)})
    result=experiment.history_metrics(branch,warm)
    assert result['whole_best']['step']==4400
    assert result['postfork_best']['step']==5100
    assert set(result['evaluations'])=={'4400','5000','5100','15000'}
    assert experiment.history_metrics(dict(status='not_run'),warm)['whole_best'] is None


def source_fixture(tmp_path, overrides=None, stopped=15000):
    source=tmp_path/'source'
    args=SimpleNamespace(suite=source,scenes=['abdomen'],views=[6],seeds=[2027],repeats=1,
        model_path='test-model',model_python='',inference_slots_per_gpu=1,save_images=False)
    v2.prepare(args)
    manifest=arch.read_manifest(source)
    exp=next(e for e in manifest['experiments'] if e['condition']=='V0_3dgr')
    if overrides:
        path=source/exp['config']
        cfg=yaml.safe_load(path.read_text(encoding='utf-8')); cfg.update(overrides)
        path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        exp['config_sha256']=file_digest(path)
        arch.dump_json(source/'manifest.json',manifest)
    directory=source/'test_only_synthetic_V0'
    directory.mkdir()
    train,val=v2.angle_arrays(6)
    records=[dict(event='initial_state',parameter_sha256='test-only-initialization'),
        dict(event='test',global_step=4400,**scores(24.),**{'test/gaussian_count':300000}),
        dict(event='test',global_step=stopped,**scores(22.),**{'test/gaussian_count':300000}),
        dict(event='run_end',stopped_iteration=stopped,stop_reason='early_stop' if stopped<15000 else 'max_iter',
            acquisition_protocol=v2.protocol_record(),
            eval_protocol=dict(train_angles_rad=train.tolist(),val_angles_rad=val.tolist()))]
    (directory/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in records),encoding='utf-8')
    attempt=source/'runs'/f'{exp["id"]}_s{exp["seed"]}'/'attempt_001'
    attempt.mkdir(parents=True)
    arch.dump_json(attempt/'result.json',dict(status='complete',exit_code=0,run_directory=directory.relative_to(source).as_posix()))
    return source,directory


def test_completed_server_v0_with_patience20_is_reused_without_rewriting_it(tmp_path):
    # The user's actual settings: valid v2 protocol, no freeze, patience=20.
    source,directory=source_fixture(tmp_path,dict(early_stop_patience=20,
        freeze_densify_after_low_res=False),stopped=6400)
    before={str(p):file_digest(p) for p in source.rglob('*') if p.is_file()}
    suite=tmp_path/'new'
    experiment.prepare(SimpleNamespace(suite=suite,source_suite=source,gradient_fraction=.1))
    manifest=experiment.verify(suite)
    assert manifest['source_schedule']['early_stop_patience']==20
    assert manifest['source_schedule']['stopped_iteration']==6400
    for exp in manifest['experiments']:
        cfg=experiment.read_config(suite,exp)
        assert cfg['early_stop_patience']==(20 if exp['condition'] in ('C0_native','C1_freeze') else 0)
        assert cfg['max_iter']==cfg['non_xyz_lr_decay_end']==15000
        if cfg.get('fixed_gaussian_count'):
            validate_fixed_config(cfg)
        if cfg.get('growth_comparison_initialization'):
            validate_config(cfg)
    assert not experiment.unique(manifest,'C1_freeze').get('reused_directory')
    payload=experiment.report(suite)
    baseline=next(r for r in payload['runs'] if r['condition']=='C0_native')
    assert baseline['status']=='complete' and baseline['whole_best']['step']==4400
    assert baseline['stopped_iteration']==6400 and '15000' not in baseline['evaluations']
    assert before=={str(p):file_digest(p) for p in source.rglob('*') if p.is_file()}


@pytest.mark.parametrize('overrides', [dict(freeze_densify_after_low_res=True),
    dict(freeze_densify_after_low_res=False,densify_until_iter=5000)])
def test_equivalent_freeze_control_is_reused_and_excluded_from_training(tmp_path,capsys,overrides):
    source,directory=source_fixture(tmp_path,overrides)
    suite=tmp_path/'new'
    experiment.prepare(SimpleNamespace(suite=suite,source_suite=source,gradient_fraction=.1))
    manifest=experiment.verify(suite)
    alias=experiment.unique(manifest,'C1_freeze')
    assert alias['reuse_of']=='C0_native' and alias['reused_directory']==str(directory)
    payload=experiment.report(suite)
    assert not payload['comparisons']  # An alias is not another measurement.
    args=SimpleNamespace(suite=suite,phase='standalone',dry_run=True,conditions=None,
        gpus=['0'],workers_per_gpu=1,cpu_threads_per_worker=1,retry=False,
        wandb_project='test',wandb_entity='test')
    capsys.readouterr()
    experiment.run(args)
    commands=capsys.readouterr().out
    assert 'abdomen_v6_C2_growth_low' in commands
    assert 'abdomen_v6_C1_freeze' not in commands and 'abdomen_v6_C0_native' not in commands
    args.conditions=['C1_freeze']
    experiment.run(args)
    assert not capsys.readouterr().out
    assert not (suite/'runs').exists()


def test_comparisons_do_not_use_later_peak_against_early_stopped_baseline():
    def row(name,values):
        return dict(condition=name,**experiment.history_metrics(dict(evaluations=values)))
    control=row('C0_native',{'4400':scores(24.),'5200':scores(23.),'6400':scores(22.)})
    child=row('C2_growth_low',{'4400':scores(23.),'5200':scores(22.),
        '6400':scores(21.),'15000':scores(30.)})
    pair=experiment.compare_history(child,control)
    assert pair['common_end_step']==6400 and pair['common_steps']==[4400,5200,6400]
    assert pair['delta_common_best'][arch.METRICS[0]]==-1.
    assert pair['delta_common_postfork_best'][arch.METRICS[0]]==-1.
    assert pair['common_child_best']['step']==4400
    assert pair['delta_whole_best'] is None and pair['delta_postfork_best'] is None
    assert '15000' not in pair['delta_fixed_steps']
    early=row('C1_freeze',{'4400':scores(24.)})
    assert experiment.compare_history(child,early)['delta_common_postfork_best'] is None
    same=row('C3_growth_full',dict(control['evaluations']))
    assert experiment.compare_history(same,control)['delta_whole_best'][arch.METRICS[0]]==0.


def test_prepare_reuses_only_completed_v0_and_leaves_source_untouched(tmp_path):
    source,directory=source_fixture(tmp_path)
    files={str(p):file_digest(p) for p in source.rglob('*') if p.is_file()}
    suite=tmp_path/'new'
    experiment.prepare(SimpleNamespace(suite=suite,source_suite=source,gradient_fraction=.1))
    manifest=experiment.verify(suite)
    assert manifest['repeats']==1 and manifest['seeds']==[2027]
    assert len(manifest['experiments'])==12
    assert experiment.unique(manifest,'C0_native')['reused_directory']==str(directory)
    assert sum(e.get('reused_directory') is not None for e in manifest['experiments'])==1
    assert not any(e.get('resume_checkpoint') for e in manifest['experiments'])
    payload=experiment.report(suite)
    assert len(payload['runs'])==12 and not payload['comparisons']
    assert sum(r['status']=='complete' for r in payload['runs'])==1
    assert not any(r.get('whole_best') for r in payload['runs'] if r['status']=='not_run')
    assert files == {str(p):file_digest(p) for p in source.rglob('*') if p.is_file()}
    log=directory/'train_log.jsonl'
    log.write_text(log.read_text(encoding='utf-8')+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='Pinned control/artifact changed'):
        experiment.verify(suite)


def test_incomplete_v0_is_not_silently_rerun(tmp_path):
    source,_=source_fixture(tmp_path)
    manifest=arch.read_manifest(source)
    exp=next(e for e in manifest['experiments'] if e['condition']=='V0_3dgr')
    path=source/'runs'/f'{exp["id"]}_s{exp["seed"]}'/'attempt_001/result.json'
    receipt=json.loads(path.read_text(encoding='utf-8')); receipt['status']='running'
    arch.dump_json(path,receipt)
    with pytest.raises(ValueError,match='never reruns'):
        experiment.reference_control(source)


def test_bind_priors_keeps_distinct_training_forks_and_shared_tv(tmp_path, monkeypatch):
    source,_=source_fixture(tmp_path)
    suite=tmp_path/'new'
    experiment.prepare(SimpleNamespace(suite=suite,source_suite=source,gradient_fraction=.1))
    manifest=experiment.verify(suite)
    fixed=suite/'warm_fixed/checkpoints'; fixed.mkdir(parents=True)
    growth=suite/'warm_growth/checkpoints'; growth.mkdir(parents=True)
    _,_,_,checkpoint,prior,_=build_bundle(fixed)
    shutil.copyfile(checkpoint,fixed/'last_model.pth')
    shutil.copyfile(prior,fixed/'frozen_volume_prior.pt')
    (growth/'last_model.pth').write_bytes(b'different-growth-history-fork')
    paths={'W_fixed':fixed.parent,'W_growth_full':growth.parent}
    monkeypatch.setattr(experiment,'load_row',lambda s,m,e:dict(status='complete',directory=str(paths[e['condition']])))
    experiment.bind_priors(suite,manifest)
    manifest=experiment.verify(suite)
    fixed_arm=experiment.unique(manifest,'T2_fixed_edge')
    growth_arm=experiment.unique(manifest,'T4_growth_edge')
    assert fixed_arm['resume_sha256'] != growth_arm['resume_sha256']
    assert fixed_arm['prior_reference_checkpoint_sha256'] == growth_arm['prior_reference_checkpoint_sha256']
    assert fixed_arm['frozen_volume_prior_sha256'] == growth_arm['frozen_volume_prior_sha256']
    assert all(experiment.unique(manifest,c)['fork_step']==5000 for c in experiment.BRANCHES)
    cfg=experiment.read_config(suite,growth_arm)
    assert cfg['shared_prior_checkpoint_sha256']==fixed_arm['resume_sha256']
    checksums=copy.deepcopy(manifest['external_sha256'])
    experiment.bind_priors(suite,manifest)
    assert manifest['external_sha256']==checksums
    args=SimpleNamespace(original_root=None,wandb_project='test',wandb_entity='test')
    _,command=arch.training_command(args,suite,growth_arm,suite/'attempt','0')
    assert command[command.index('--resume')+1]==growth_arm['resume_checkpoint']
    assert command[command.index('--frozen-volume-prior')+1]==growth_arm['frozen_volume_prior']
