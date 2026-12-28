import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.checkpoint import save_training_checkpoint
from med_guidance.frozen_volume_regularizer import file_digest
from med_guidance.growth_comparison import GrowthComparison, load_shared_regularizer
from tools import ablate_architecture as arch
from tools import ablate_frozen_regularization as original
from tools import ablate_structure_components as components
from tools import ablate_growth_vs_fixed as experiment
from model_harness import load_model_class, make_model, populate_adam
from test_frozen_regularization import build_bundle
from test_full_budget import volume
from test_structure_components import fake_source, write_completed

ROOT = Path(__file__).resolve().parents[1]


def tiny_config(initial=6, cap=13, full_step=3):
    return dict(growth_comparison_initialization='full', growth_comparison_full_step=full_step,
        low_reso_stage=full_step, num_gaussian=initial, max_gaussians=cap, do_density_control=True,
        freeze_densify_after_low_res=True, density_operations=dict(clone=True, split=True, prune=True),
        med_guidance=dict(enabled=False), frozen_regularization_mode='none')


def test_real_density_operations_never_overshoot_the_cap(monkeypatch):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    controller = GrowthComparison(model, tiny_config(cap=9), lambda event: None)
    model.density_operations = dict(clone=True, split=True, prune=True)
    model._xyz.grad = torch.ones_like(model._xyz)
    with torch.no_grad():
        model.densify_and_prune(1e-5, .0001, 2.)
    assert len(model.get_xyz) == 9
    assert controller.state['peak_count'] == 9
    assert controller.state['rejected_candidates'] > 0
    controller.observe(1)
    controller.observe(2)
    controller.observe(3)
    assert controller.state['topup_added'] == 0
    assert controller.state['first_cap_step'] == 1
    # Exercise strict-cap split's remove-before-append path with the real model.
    split_model = make_model(load_model_class(monkeypatch))
    split_model.percent_dense = .001
    split_ctl = GrowthComparison(split_model, tiny_config(cap=8), lambda event: None)
    split_model._xyz.grad = torch.ones_like(split_model._xyz)
    with torch.no_grad():
        split_model.densify_and_prune(1e-5, .0001, 2.)
    assert len(split_model.get_xyz) == split_ctl.state['peak_count'] == 8
    assert split_model.last_density_stats['split_parents'] == 2


def test_boundary_fill_preserves_field_and_parent_adam_and_resume_history(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    events = []
    config = tiny_config(cap=19)
    controller = GrowthComparison(model, config, events.append)
    points = model.get_xyz.detach().clone()
    before = volume(model, points).detach()
    states = [copy.deepcopy(model.optimizer.state[g['params'][0]]) for g in model.optimizer.param_groups]
    controller.observe(1)
    controller.observe(2)
    assert len(model.get_xyz) == 6
    controller.observe(3)
    assert len(model.get_xyz) == 19
    assert (model.get_intensity > 0).all()
    assert torch.allclose(volume(model, points), before, rtol=1e-6, atol=1e-7)
    assert events[0]['event'] == 'growth_boundary_topup' and events[0]['added'] == 13
    for group, previous in zip(model.optimizer.param_groups, states):
        current = model.optimizer.state[group['params'][0]]
        for key in ('exp_avg', 'exp_avg_sq'):
            assert torch.equal(current[key][:6], previous[key])
            assert current[key][6:].count_nonzero() == 0
    path = tmp_path/'checkpoint.pth'
    save_training_checkpoint(path, model, 3, config, None, dict(growth_comparison=controller.state_dict()))
    payload = torch.load(path, map_location='cpu', weights_only=False)
    resumed = GrowthComparison(model, config, events.append, payload)
    resumed.observe(4)
    assert resumed.state['observed_steps'] == 4 and resumed.state['count_sum'] == 6+6+19+19
    assert resumed.state['exact_checks'] == 2 and resumed.state['topup_added'] == 13
    with pytest.raises(ValueError, match='protocol mismatch'):
        GrowthComparison(model, dict(config, num_gaussian=5), events.append, payload)
    with torch.no_grad():
        model.prune_points(torch.arange(19) == 0)
    with pytest.raises(RuntimeError, match='violated'):
        resumed.observe(5)


def test_shared_regularizer_uses_reference_checkpoint_not_growth_checkpoint(tmp_path):
    reference, _, _, checkpoint, path, bundle = build_bundle(tmp_path)
    config = dict(tiny_config(), growth_comparison_full_step=5000, max_gaussians=300000,
        shared_prior_checkpoint_sha256=file_digest(checkpoint),
        frozen_regularization_mode='uniform', frozen_regularization_ramp=200)
    opts = SimpleNamespace(frozen_volume_prior=str(path), frozen_volume_prior_sha256=file_digest(path),
                          fork_step=5000, resume_sha256='different-progressive-checkpoint')
    reg = load_shared_regularizer(config, opts, {'iteration': 5000}, 5000)
    assert reg.evidence['training_fork_sha256'] == 'different-progressive-checkpoint'
    assert reg.evidence['checkpoint_sha256'] == file_digest(checkpoint)
    assert reg.evidence['prior_scope'] == 'external_common_fixed_backbone_reference'
    assert reg.normalization == bundle['metadata']['normalization']
    assert reg.loss(reference, 5000) > 0
    with pytest.raises(ValueError, match='Warmup cannot'):
        load_shared_regularizer(config, opts, None, 0)


def test_inactive_growth_hooks_restore_exact_previous_trainer_source():
    source = (ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    stripped = experiment.trainer_without_growth_hooks(source)
    # Recorded after the unified_ct_v2 acquisition/evaluation alignment. The
    # growth hooks remain the only changes stripped by this compatibility test.
    previous = hashlib.sha256(stripped.replace('\n', '\r\n').encode()).hexdigest()
    assert previous == '01f5d3bcd8f28404f758b9355a4da739fa1ab690a3450f13bb949db4f82127cf'


def test_growth_configs_keep_transition_and_change_only_initial_grid():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text())
    fixed = original.make_configs(base)['N0_3dgr_fixed']
    configs = experiment.make_growth_configs(fixed, 'reference')
    low, full = configs['G0_growth_low_none'], configs['G1_growth_full_none']
    differing = {k for k in low if low[k] != full[k]}
    assert differing == {'growth_comparison_initialization'}
    assert low['num_gaussian'] == 50000 and low['max_gaussians'] == 300000
    assert low['low_reso_stage'] == 5000 and low['transition_iters'] == 1000
    assert low['train_angle_protocol'] == 'configured_start'
    assert low['low_reso_geometry_mode'] == 'full_reference'
    assert low['low_reso_supervision_mode'] == 'average_pool'
    assert not low['med_guidance']['enabled'] and not low['early_stop_patience']
    assert configs['W_growth_low']['stop_after_step'] == 5000
    assert {k for k in low if low[k] != configs['G3_growth_low_edge'][k]} == {'frozen_regularization_mode'}


def write_fixture_run(suite, exp, bundle=None, mode='none', growth=False, fork=5000):
    directory = suite/'outputs'/exp['id']
    directory.mkdir(parents=True)
    warmup = exp.get('is_warmup', False)
    end = exp['expected_steps']
    records = []
    if bundle is not None:
        evidence = dict(event='frozen_regularization', mode=mode,
            prior_sha256=exp['frozen_volume_prior_sha256'], **bundle['metadata'],
            coefficient=bundle['coefficients'].get(mode, 0), calibration=bundle['calibration'].get(mode))
        if growth:
            evidence['training_fork_sha256'] = exp['resume_sha256']
        records.append(evidence)
    for step in ([5000] if warmup else [5200, 6000, 8000]):
        records.append(dict(event='test', global_step=step, **{'test/psnr_3d': 28.-step/100000,
            'test/ssim_3d': .8, 'test/vol_mse': .002, 'test/gaussian_count': 300000}))
    records.append(dict(event='train', **{'train/regularization_loss': .01 if mode != 'none' else 0}))
    if growth:
        records.append(dict(event='growth_budget_verified', global_step=end, observed_steps=end,
            full_step=fork, cap=300000, final_count=300000, cap_violations=0, peak_count=300000,
            initial_count=50000, exact_checks=end-fork+1, first_cap_step=5000,
            topup_added=123, mean_count=200000))
    else:
        records.append(dict(event='fixed_budget_verified', global_step=end, gaussian_count=300000,
            checks=end-fork, density_control=False))
    records.append(dict(event='run_end', stopped_iteration=end, stop_reason='max_iter'))
    (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    receipt = suite/'runs'/f'{exp["id"]}_s{exp["seed"]}'/'attempt_001'/'result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt, dict(status='complete', exit_code=0, run_directory=str(directory)))
    if warmup:
        (directory/'checkpoints').mkdir()
        (directory/'checkpoints'/'last_model.pth').write_bytes(f'fixture {exp["id"]}'.encode())


def test_complete_prepare_fork_reuse_dry_run_and_report(tmp_path, monkeypatch, capsys):
    frozen_dir = tmp_path/'frozen'
    frozen_dir.mkdir()
    frozen = build_bundle(frozen_dir)
    source = fake_source(tmp_path, frozen)
    old = arch.read_manifest(source)
    configs = original.make_configs(yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text()))
    for repeat in (1, 2):
        exp = copy.deepcopy(next(e for e in old['experiments'] if e['repeat'] == repeat))
        exp.update(condition='N0_3dgr_fixed', id=f'N0_3dgr_fixed_r{repeat}')
        config_path = source/'configs'/f'{exp["id"]}.yaml'
        config_path.write_text(yaml.safe_dump(configs['N0_3dgr_fixed']))
        exp.update(config=config_path.relative_to(source).as_posix(), config_sha256=arch.digest(config_path))
        old['experiments'].append(exp)
        write_fixture_run(source, exp, frozen[-1])
        warmup = dict(exp, condition='W_physical', id=f'W_physical_r{repeat}',
                      expected_steps=5000, is_warmup=True)
        warm_path = source/'configs'/f'{warmup["id"]}.yaml'
        warm_path.write_text(yaml.safe_dump(configs['W_physical']))
        warmup.update(config=warm_path.relative_to(source).as_posix(), config_sha256=arch.digest(warm_path))
        old['experiments'].append(warmup)
        write_fixture_run(source, warmup)
        (source/'outputs'/warmup['id']/'checkpoints'/'last_model.pth').write_bytes(frozen[3].read_bytes())
    arch.dump_json(source/'manifest.json', old)
    edge = tmp_path/'edge'
    components.prepare(SimpleNamespace(suite=edge, source_suite=source, cpu_threads=1))
    d_manifest = arch.read_manifest(edge)
    for exp in d_manifest['experiments']:
        if exp['condition'] == 'D1_gradient_edge_tv':
            bundle = torch.load(exp['frozen_volume_prior'], map_location='cpu', weights_only=True)
            write_completed(edge, exp, bundle, exp['frozen_volume_prior_sha256'])
    suite = tmp_path/'comparison'
    experiment.prepare(SimpleNamespace(suite=suite, source_suite=source, edge_suite=edge))
    manifest = experiment.verified_manifest(suite)
    assert len(manifest['experiments']) == 16
    assert sum(e['is_warmup'] for e in manifest['experiments']) == 4
    assert sum(bool(e.get('reused_from')) for e in manifest['experiments']) == 4
    result = experiment.report(suite)
    assert len(result['comparisons']) == 2
    capsys.readouterr()
    monkeypatch.setattr(experiment.sys, 'argv', ['growth', 'run', '--suite', str(suite), '--dry-run'])
    experiment.main()
    output = capsys.readouterr().out
    assert output.count('--wandb_run_name') == 4 and '--resume ' not in output
    for exp in manifest['experiments']:
        if exp['is_warmup']:
            write_fixture_run(suite, exp, growth=True)
    experiment.bind_growth_checkpoints(suite, manifest)
    experiment.main()
    output = capsys.readouterr().out
    assert output.count('--resume-sha256') == 8 and output.count('--fork-step 5000') == 8
    for exp in manifest['experiments']:
        if not exp['is_warmup'] and not exp.get('reused_from'):
            bundle = torch.load(exp['frozen_volume_prior'], map_location='cpu', weights_only=True)
            write_fixture_run(suite, exp, bundle, exp['tv_mode'], growth=True)
    result = experiment.report(suite)
    assert len(result['comparisons']) == 18
    assert len(result['whole_history_runs']) == 12
    assert all(r['best']['step'] == 5000 for r in result['whole_history_runs']
               if r['condition'] != 'G5_fixed_edge')
    assert {p['initialization'] for p in result['comparisons']} == {
        'same_growth_history_fork', 'different_growth_history_shared_TV_reference'}
    assert not list(suite.rglob('*.png')) and not list(suite.rglob('*.zip')) and not list(suite.glob('*report*'))
    imported = next(e for e in manifest['experiments'] if e.get('reused_from'))
    path = Path(imported['reused_directory'])/'train_log.jsonl'
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError, match='Pinned growth comparison input changed'):
        experiment.verified_manifest(suite)
