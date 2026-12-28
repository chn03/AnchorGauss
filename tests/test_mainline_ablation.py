import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.early_stopping import EarlyStopMonitor
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.densify_gate import DensifyGate
from tools import ablate_architecture as arch
from tools import ablate_mainline as mainline

ROOT = Path(__file__).resolve().parents[1]


def test_each_scene_stops_independently_without_losing_early_peak():
    a, b = [EarlyStopMonitor(patience=2, start_step=6000) for _ in range(2)]
    for step in (1000, 2000, 5000, 5900):
        assert not a.update(30. - step/1000., step)
        assert a.bad_count == 0
    for step, score in ((6000, 23.), (6100, 22.9)):
        assert not a.update(score, step)
    assert a.update(22.8, 6200)
    assert not b.update(24., 6000)
    assert not b.update(24.1, 6100)
    assert not b.update(24., 6200)
    assert b.update(23.9, 6300)
    # Disabled stopping still accepts/logs evaluations.
    off = EarlyStopMonitor(patience=0)
    assert not any(off.update(10.-step, step) for step in range(10))


def test_stopping_resume_and_min_delta_are_independent_from_exact_peak():
    monitor = EarlyStopMonitor(patience=2, min_delta=.01)
    assert not monitor.update(24., 100)
    assert not monitor.update(24.005, 200)
    resumed = EarlyStopMonitor(patience=2, min_delta=.01)
    resumed.load_state_dict(monitor.state_dict())
    assert resumed.update(24.009, 300)  # exact best improves, significant gain does not
    with pytest.raises(ValueError, match='finite'):
        resumed.update(float('nan'), 400)


def differences(a, b, prefix=''):
    result = set()
    for key in set(a) | set(b):
        path = f'{prefix}{key}'
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            result.update(differences(a[key], b[key], path+'.'))
        elif a.get(key) != b.get(key):
            result.add(path)
    return result


def test_all_five_scenes_and_views_share_rule_and_isolate_priority_channels():
    for scene in mainline.SCENES:
        for views in (6, 8, 10):
            base = yaml.safe_load((ROOT/'configs'/f'{scene}_{views}.yaml').read_text(encoding='utf-8'))
            configs = mainline.make_mainline_configs(base, 2027)
            assert len(configs) == 6
            for cfg in configs.values():
                assert (cfg['data'], cfg['num_proj']) == (scene, views)
                assert cfg['train_angle_protocol'] == 'configured_start'
                assert cfg['startAngle'] == 0
                assert cfg['early_stop_start_iter'] == 6000
                assert cfg['early_stop_patience'] == 15
                assert cfg['ssim_iter'] == cfg['val_iter'] == 100
                assert not cfg['save_result_images']
                assert not cfg['med_guidance']['recycle_enabled']
                assert not cfg['med_guidance']['semantic_in_confidence']
            assert not configs['C0_3dgr']['med_guidance']['enabled']
            assert configs['C0_3dgr']['freeze_densify_after_low_res']
            assert configs['C0_3dgr']['low_reso_supervision_mode'] == 'interleaved'
            assert differences(configs['C4_med_observe'], configs['C3_priority']) == {'med_guidance.semantic_enabled'}
            assert differences(configs['C5_semantic_priority'], configs['C4_med_observe']) == {'med_guidance.semantic_in_priority'}
            assert differences(configs['C3_priority'], configs['C2_capacity']) == {
                'med_guidance.confidence_enabled', 'med_guidance.budget_priority_enabled',
                'med_guidance.clone_budget_priority_enabled'}
            assert differences(configs['C2_capacity'], configs['C1_physics']) == {
                'freeze_densify_after_low_res', 'densify_until_iter', 'med_guidance.enabled',
                'med_guidance.density_budget_mode', 'med_guidance.split_quota_scale'}
            for name in list(configs)[2:]:
                cfg = configs[name]
                assert cfg['max_gaussians'] == 300000
                assert cfg['med_guidance']['semantic_update_iters'] == [5100]
                assert cfg['densify_until_iter'] > 5100
                assert cfg['med_guidance']['structural_start_iter'] < cfg['densify_until_iter']


def write_log(run, psnr, end=None, steps=(3000, 6000, 7500)):
    run.mkdir(parents=True, exist_ok=True)
    rows = [dict(event='initial_state', parameter_sha256='same')]
    for step, value in zip(steps, psnr):
        rows.append(dict(event='test', global_step=step, **{
            arch.METRICS[0]: value, arch.METRICS[1]: value/50, arch.METRICS[2]: 1/value}))
    if end:
        rows.append(dict(event='run_end', **end))
    (run/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')


def test_early_stopped_run_is_complete_but_interrupted_run_is_not(tmp_path):
    write_log(tmp_path, [25.,24.,23.], dict(stop_reason='early_stop', stopped_iteration=7500))
    result = arch.collect_run(tmp_path, 15000)
    assert result['status'] == 'complete'
    assert result['best']['step'] == 3000
    assert result['best'][arch.METRICS[1]] == .5
    assert '15000' not in result['fixed_steps']
    write_log(tmp_path, [25.,24.,23.])
    assert arch.collect_run(tmp_path, 15000)['status'] == 'incomplete'
    write_log(tmp_path, [25.,24.,23.], dict(stop_reason='early_stop', stopped_iteration=7600))
    assert arch.collect_run(tmp_path, 15000)['status'] == 'incomplete'


def test_semantic_counter_measures_change_against_same_nonsemantic_candidates():
    tracker = GaussianTracker(torch.zeros(4,3))
    tracker.data['allocation_priority_base'] = torch.tensor([.8,.6,.4,.2])
    tracker.data['allocation_priority_semantic'] = torch.tensor([0.,0.,0.,1.])
    tracker.data['allocation_priority'] = tracker.data['allocation_priority_base'] + tracker.data['allocation_priority_semantic']
    cfg = GuidanceConfig(enabled=True, probation_enabled=False, use_confidence_gate=False)
    gate = DensifyGate(cfg, tracker, 6)
    chosen = gate.filter_operations(torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), 5100)
    assert chosen.tolist() == [True, False, False, True]
    assert gate.counters['semantic_priority_changed_selection'] == 1
    assert gate.counters['semantic_supported_candidates'] == 1
    # No binding budget means the semantic ranking cannot change admission.
    gate = DensifyGate(cfg, tracker, 10)
    assert gate.filter_operations(torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), 5100).all()
    assert gate.counters['semantic_priority_changed_selection'] == 0


def test_report_keeps_different_peak_steps_and_negative_effects(tmp_path):
    experiments = []
    for condition, scores in [('C3_priority',[25.,24.,23.]), ('C4_med_observe',[24.,24.5,23.])]:
        ident = mainline.experiment_id('abdomen',6,condition,1)
        config = dict(med_guidance=dict(semantic_update_iters=[5100], semantic_enabled=condition=='C4_med_observe'))
        (tmp_path/f'{ident}.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        exp = dict(id=ident, seed=2027, scene='abdomen', views=6, condition=condition, repeat=1,
            parent=mainline.experiment_id('abdomen',6,'C3_priority',1) if condition=='C4_med_observe' else None,
            config=f'{ident}.yaml')
        experiments.append(exp)
        run = tmp_path/'runs'/f'{ident}_s2027'/'attempt_001'
        write_log(run, scores, dict(stop_reason='early_stop', stopped_iteration=7500))
        (run/'result.json').write_text(json.dumps(dict(status='complete', exit_code=0,
            run_directory=run.relative_to(tmp_path).as_posix())), encoding='utf-8')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(kind='mainline', steps=15000,
        experiments=experiments, selection_scope='same_volume_gt_oracle')), encoding='utf-8')
    arch.report(tmp_path)
    report = json.loads((tmp_path/'mainline_report.json').read_text(encoding='utf-8'))
    pair = report['paired_peak_comparisons'][0]
    assert (pair['child_best_step'],pair['parent_best_step']) == (6000,3000)
    assert pair['delta_peak'][arch.METRICS[0]] == -.5
    assert pair['delta_peak'][arch.METRICS[1]] == pytest.approx(-.01)
    assert pair['delta_at_step']['6000'][arch.METRICS[0]] == .5
    assert report['paired_repeat_summary'][0]['psnr_wins'] == 0


def test_prepare_manifest_hashes_all_datasets_and_repeats_are_identical(tmp_path, monkeypatch):
    root = tmp_path/'project'
    (root/'configs').mkdir(parents=True)
    (root/'data').mkdir()
    (root/'models').mkdir()
    (root/'models/gaussian_model.py').write_bytes((ROOT/'models/gaussian_model.py').read_bytes())
    for scene in mainline.SCENES:
        base = yaml.safe_load((ROOT/'configs'/f'{scene}_6.yaml').read_text(encoding='utf-8'))
        base['img_path'] = f'data/{scene}.npz'
        (root/base['img_path']).write_bytes(scene.encode())
        (root/'configs'/f'{scene}_6.yaml').write_text(yaml.safe_dump(base), encoding='utf-8')
    monkeypatch.setattr(mainline, 'ROOT', root)
    monkeypatch.setattr(arch, 'ROOT', root)
    monkeypatch.setattr(arch, 'source_hashes', lambda: {})
    args = SimpleNamespace(suite=tmp_path/'suite', scenes=list(mainline.SCENES), views=[6], seed=2027,
        repeats=2, steps=15000, patience=15, min_delta=.001, save_images=False,
        model_path='local_model', model_python='', inference_slots_per_gpu=1)
    mainline.prepare(args)
    manifest = arch.read_manifest(args.suite)
    assert len(manifest['experiments']) == 60
    assert len(manifest['datasets']) == 5
    arch.verify_suite(args.suite, manifest)
    first = manifest['experiments'][0]
    repeat = manifest['experiments'][30]
    assert first['config_sha256'] == repeat['config_sha256']
    (root/'data/jaw.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Dataset changed'):
        arch.verify_suite(args.suite, manifest)
