import copy
import json
from pathlib import Path
import random
import threading
import time
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml

from model_harness import load_model_class, make_model, populate_adam, training_config
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_confidence import evaluate_confidence
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.densify_gate import DensifyGate
from tools.ablate_architecture import (make_configs, SPECS, collect_run, METRICS, report,
                                       GROUPS, parallel_map_by_gpu, resolve_gpus, training_command)

ROOT = Path(__file__).resolve().parents[1]


def flatten(data, prefix=''):
    result = {}
    for key, value in data.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        else:
            result[name] = value
    return result


def test_parallel_scheduler_uses_each_gpu_once_at_a_time():
    active, assignments, lock = set(), [], threading.Lock()
    max_active = 0
    def worker(plan, gpu):
        nonlocal max_active
        with lock:
            assert gpu not in active
            active.add(gpu)
            assignments.append((plan, gpu))
            max_active = max(max_active, len(active))
        time.sleep(.02)
        with lock:
            active.remove(gpu)
    assert parallel_map_by_gpu(list(range(6)), ['0', '1'], worker) == []
    assert max_active == 2
    assert {gpu for _, gpu in assignments} == {'0', '1'}
    assert sorted(plan for plan, _ in assignments) == list(range(6))


def test_parallel_scheduler_allows_user_controlled_multiple_workers_per_gpu():
    active = {'0': 0, '1': 0}
    peaks = {'0': 0, '1': 0}
    lock = threading.Lock()
    def worker(plan, gpu):
        with lock:
            active[gpu] += 1
            peaks[gpu] = max(peaks[gpu], active[gpu])
        time.sleep(.03)
        with lock:
            active[gpu] -= 1
    slots = [gpu for _ in range(2) for gpu in ['0', '1']]
    assert parallel_map_by_gpu(list(range(8)), slots, worker) == []
    assert peaks == {'0': 2, '1': 2}


def test_gpu_arguments_and_child_command_map_one_physical_gpu(tmp_path):
    assert resolve_gpus(SimpleNamespace(gpus=['0', '1'], gpu=None)) == ['0', '1']
    assert resolve_gpus(SimpleNamespace(gpus=None, gpu='1')) == ['1']
    with pytest.raises(ValueError, match='unique'):
        resolve_gpus(SimpleNamespace(gpus=['0', '0'], gpu=None))
    args = SimpleNamespace(original_root=None, wandb_project='p', wandb_entity='')
    exp = dict(id='A4_priority', seed=2026, config='configs/A4.yaml')
    _, command = training_command(args, tmp_path, exp, tmp_path/'attempt', '1')
    assert command[command.index('--gpu')+1] == '1'
    assert '--gpu_ids' not in command  # wrapper sets the visible device before torch import


def test_matrix_changes_exactly_declared_switches_and_keeps_original_anchor():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, 2026)
    for name, (parent, expected, _) in SPECS.items():
        if parent:
            before, after = flatten(configs[parent]), flatten(configs[name])
            changes = {key: after[key] for key in after if after[key] != before[key]}
            assert changes == expected
        cfg = configs[name]
        for key in ('img_path', 'img_size', 'num_proj', 'proj_size', 'tv_weight',
                    'max_gaussians', 'low_reso_stage', 'densification_interval', 'num_gaussian'):
            assert cfg[key] == base[key]
        assert cfg['early_stop_patience'] == 0
        assert cfg['non_xyz_lr_decay_end'] == 15000
        assert cfg['save_result_images'] is False
    assert not configs['A0_3dgr']['med_guidance']['enabled']
    assert configs['A0_3dgr']['freeze_densify_after_low_res']
    assert configs['A0_3dgr']['do_density_control']
    full = configs['A9_full']['med_guidance']
    legacy = GuidanceConfig(enabled=True).to_dict()
    assert {k: v for k, v in full.items() if v != legacy[k]} == {'preserve_semantic_rng': True}
    short = make_configs(base, 2026, 5000)
    assert short['A4_priority']['non_xyz_lr_decay_end'] == 15000
    assert GROUPS['split_priority'] == [
        'A3_probation', 'A4_priority', 'P0_op_stable',
        'P1_clone_priority', 'P2_split_priority', 'P3_both_priority']
    assert short['P1_clone_priority']['med_guidance']['clone_budget_priority_enabled']
    assert not short['P1_clone_priority']['med_guidance']['split_budget_priority_enabled']
    assert not short['P2_split_priority']['med_guidance']['clone_budget_priority_enabled']
    assert short['P2_split_priority']['med_guidance']['split_budget_priority_enabled']
    assert all(short[name]['med_guidance']['confidence_enabled']
               for name in ('P0_op_stable', 'P1_clone_priority',
                            'P2_split_priority', 'P3_both_priority'))
    assert GROUPS['split_quota'] == [
        'A3_probation', 'Q0_split_000', 'Q1_split_0125',
        'Q2_split_0250', 'Q3_split_0500', 'Q4_split_1000']
    assert [short[name]['med_guidance']['split_quota_scale']
            for name in GROUPS['split_quota'][1:]] == [0.0, 0.125, 0.25, 0.5, 1.0]
    for name in GROUPS['split_quota'][1:]:
        med = short[name]['med_guidance']
        assert med['clone_budget_priority_enabled']
        assert not med['split_budget_priority_enabled']
        assert med['confidence_enabled']
    assert GROUPS['medgemma_stage1'] == [
        'A3_probation', 'Q0_split_000', 'M1_gate_q0',
        'M2_med_observe_q0', 'M3_sem_confidence_q0', 'M4_sem_priority_q0']
    stage = [short[name]['med_guidance'] for name in GROUPS['medgemma_stage1'][1:]]
    assert all(item['split_quota_scale'] == 0 for item in stage)
    assert [item['use_confidence_gate'] for item in stage] == [False, True, True, True, True]
    assert [item['semantic_enabled'] for item in stage] == [False, False, True, True, True]
    assert [item['semantic_in_confidence'] for item in stage] == [False, False, False, True, True]
    assert [item['semantic_in_priority'] for item in stage] == [False, False, False, False, True]
    assert not any(item['recycle_enabled'] for item in stage)


def test_semantic_feedback_channels_are_independent():
    pos = torch.full((2, 3), .5)
    volume = torch.ones(3, 3, 3)
    outputs = {}
    for confidence, priority in ((False, False), (True, False), (True, True)):
        tracker = GaussianTracker(pos)
        cfg = GuidanceConfig(semantic_in_confidence=confidence, semantic_in_priority=priority)
        evaluate_confidence(tracker, pos, volume*.2, volume, volume*.5, cfg, 6000)
        outputs[confidence, priority] = copy.deepcopy(tracker.data)
    off, conf, both = outputs[False, False], outputs[True, False], outputs[True, True]
    assert torch.allclose(conf['confidence_score']-off['confidence_score'], torch.full((2,), .2))
    assert torch.equal(conf['allocation_priority'], off['allocation_priority'])
    assert torch.equal(conf['confidence_score'], both['confidence_score'])
    assert torch.allclose(both['allocation_priority']-conf['allocation_priority'], torch.full((2,), .1))


def test_seed_2027_semantic_priority_grid_changes_only_priority_strength_and_radius():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, 2027)
    names = GROUPS['semantic_priority_2027']
    assert len(names) == 17
    assert names[:2] == ['Q0_split_000', 'L0_med_observe_strict']

    q0 = configs['Q0_split_000']['med_guidance']
    observe = configs['L0_med_observe_strict']['med_guidance']
    assert not q0['semantic_enabled']
    assert observe['semantic_enabled']
    for med in (q0, observe):
        assert med['split_quota_scale'] == 0
        assert not med['use_confidence_gate']
        assert not med['semantic_in_confidence']
        assert not med['semantic_in_priority']
        assert not med['recycle_enabled']

    settings = set()
    for name in names[2:]:
        med = configs[name]['med_guidance']
        assert med['semantic_enabled']
        assert med['split_quota_scale'] == 0
        assert not med['use_confidence_gate']
        assert not med['semantic_in_confidence']
        assert med['semantic_in_priority']
        assert not med['recycle_enabled']
        settings.add((med['semantic_weight'], med['semantic_plane_radius']))
    assert settings == {
        (weight, radius)
        for weight in (0.025, 0.05, 0.1, 0.2, 0.4)
        for radius in (4.0, 8.0, 16.0)
    }


def test_seed_2027_boundary_grid_has_exact_repeats_and_isolates_switches():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, 2027)
    names = GROUPS['boundary_2027']
    assert len(names) == 20
    for condition, repeat in zip(names[::2], names[1::2]):
        assert configs[condition] == configs[repeat]

    assert configs['A0_3dgr']['freeze_densify_after_low_res']
    assert configs['Q0_split_000']['transition_iters'] == 1000
    assert configs['Q0_split_000']['med_guidance']['probation_enabled']

    no_probation = configs['R2_no_probation']['med_guidance']
    assert not no_probation['probation_enabled']
    assert not no_probation['semantic_enabled']
    assert not no_probation['use_confidence_gate']
    assert not no_probation['recycle_enabled']
    assert no_probation['split_quota_scale'] == 0

    delayed = configs['R3_probation_9000']['med_guidance']
    assert delayed['probation_enabled']
    assert delayed['gate_start_iter'] == 9000

    assert configs['R4_density_stop_5000']['densify_until_iter'] == 5000
    assert configs['R5_density_stop_6000']['densify_until_iter'] == 6000
    assert configs['R6_density_stop_9000']['densify_until_iter'] == 9000
    assert configs['R7_transition_0000']['transition_iters'] == 0
    assert configs['R8_transition_2000']['transition_iters'] == 2000
    assert not configs['R9_clone_stable']['med_guidance']['clone_budget_priority_enabled']
    for name in names[4:]:
        assert not configs[name]['med_guidance']['semantic_enabled']
        assert not configs[name]['med_guidance']['recycle_enabled']


def test_seed_2027_physics_protocol_grid_is_paired_and_cumulative():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, 2027)
    names = GROUPS['physics_protocol_2027']
    assert len(names) == 10
    for condition, repeat in zip(names[::2], names[1::2]):
        assert configs[condition] == configs[repeat]

    assert configs['A0_3dgr']['train_angle_protocol'] == 'legacy'
    assert configs['A0_3dgr']['low_reso_geometry_mode'] == 'legacy'
    assert configs['A0_3dgr']['low_reso_supervision_mode'] == 'interleaved'

    g1 = configs['G1_train_angles']
    assert g1['train_angle_protocol'] == 'configured_start'
    assert g1['low_reso_geometry_mode'] == 'legacy'
    assert g1['low_reso_supervision_mode'] == 'interleaved'
    g2 = configs['G2_low_geometry']
    assert g2['train_angle_protocol'] == 'configured_start'
    assert g2['low_reso_geometry_mode'] == 'full_reference'
    assert g2['low_reso_supervision_mode'] == 'interleaved'
    g3 = configs['G3_average_pool']
    assert g3['train_angle_protocol'] == 'configured_start'
    assert g3['low_reso_geometry_mode'] == 'full_reference'
    assert g3['low_reso_supervision_mode'] == 'average_pool'

    s0 = configs['G4_s0_corrected']
    assert s0['densify_until_iter'] == 5000
    assert s0['med_guidance']['split_quota_scale'] == 0
    assert not s0['med_guidance']['semantic_enabled']
    assert not s0['med_guidance']['recycle_enabled']
    assert s0['train_angle_protocol'] == 'configured_start'
    assert s0['low_reso_geometry_mode'] == 'full_reference'
    assert s0['low_reso_supervision_mode'] == 'average_pool'


def test_init_supervision_grid_changes_only_two_factors_under_shared_capacity_control():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, 2027)
    names = GROUPS['init_supervision_2027']
    assert len(names) == 8
    controls = []
    factors = set()
    for first, repeat in zip(names[::2], names[1::2]):
        assert configs[first] == configs[repeat]
        cfg = copy.deepcopy(configs[first])
        factors.add((cfg.pop('initialization_downsample_mode'), cfg.pop('low_reso_supervision_mode')))
        assert cfg['train_angle_protocol'] == 'configured_start'
        assert cfg['low_reso_geometry_mode'] == 'full_reference'
        assert cfg['densify_until_iter'] == 5000
        assert cfg['max_gaussians'] == 300000
        med = cfg['med_guidance']
        assert med['enabled'] and med['phase'] >= 3
        assert med['density_budget_mode'] == 'operation_quota'
        assert med['split_quota_scale'] == 0
        assert not any(med[k] for k in ('budget_priority_enabled', 'clone_budget_priority_enabled',
            'confidence_enabled', 'use_confidence_gate', 'probation_enabled',
            'semantic_enabled', 'recycle_enabled'))
        assert med['semantic_update_iters'] == []
        controls.append(cfg)
    assert factors == {(i, s) for i in ('interleaved', 'average_pool')
                       for s in ('interleaved', 'average_pool')}
    assert all(cfg == controls[0] for cfg in controls)


def test_priority_can_change_density_before_semantics_or_confidence_gate():
    pos = torch.full((4, 3), .5)
    candidates = torch.ones(4, dtype=torch.bool)
    results = []
    for ranking in (False, True):
        tracker = GaussianTracker(pos)
        tracker.data['gradient_ema'] = torch.tensor([1., 2., 3., 4.])
        cfg = GuidanceConfig(enabled=True, budget_priority_enabled=ranking)
        evaluate_confidence(tracker, pos, None, None, None, cfg, 3000)
        gate = DensifyGate(cfg, tracker, max_gaussians=6)
        results.append(gate.filter(candidates, 3000).nonzero().reshape(-1).tolist())
        assert gate.counters['densify_rejected_by_confidence'] == 0
        assert gate.counters['budget_priority_changed_selection'] == (2 if ranking else 0)
    assert results == [[0, 1], [2, 3]]


def test_observation_only_medgemma_restores_training_rng_even_on_exception(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    model.grid_sample = lambda grid: grid[..., :1]
    cfg = training_config(phase=12, snapshot_shape=[3,3,3], semantic_update_iters=[6000],
                          preserve_semantic_rng=True, save_debug=False)
    manager = GuidanceManager(model, cfg, tmp_path)
    def consume_and_fail(*args):
        random.random()
        np.random.rand()
        torch.rand(3)
        raise RuntimeError('synthetic inference failure')
    monkeypatch.setattr(manager, 'maybe_update_semantics', consume_and_fail)
    from med_guidance.checkpoint import capture_rng, restore_rng
    state = capture_rng()
    expected = (random.random(), np.random.rand(), torch.rand(3))
    restore_rng(state)
    axis = torch.linspace(0,1,3)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    with pytest.raises(RuntimeError, match='synthetic'):
        manager.on_iteration_begin(6000, grid)
    actual = (random.random(), np.random.rand(), torch.rand(3))
    assert expected[:2] == actual[:2]
    assert torch.equal(expected[2], actual[2])


@pytest.mark.parametrize('disabled', ['clone', 'split', 'prune'])
def test_density_operation_ablations_keep_tracker_and_adam_aligned(monkeypatch, tmp_path, disabled):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    with torch.no_grad():
        model._scaling[3:] = -2.
        model._intensity[0] = -20.
    model.density_operations = {disabled: False}
    cfg = training_config(phase=12, probation_enabled=False, confidence_enabled=False, semantic_enabled=False,
                          recycle_enabled=False)
    manager = GuidanceManager(model, cfg, tmp_path)
    model._xyz.grad = torch.ones_like(model._xyz)
    torch.manual_seed(2026)
    with torch.no_grad():
        model.densify_and_prune(1e-5, .0001, 2)
    stats = model.last_density_stats
    key = {'clone': 'clone_added', 'split': 'split_parents', 'prune': 'pruned'}[disabled]
    assert stats[key] == 0
    assert len(model.get_xyz) == len(manager.tracker) <= 8
    for group in model.optimizer.param_groups:
        param = group['params'][0]
        assert model.optimizer.state[param]['exp_avg'].shape == param.shape
        assert model.optimizer.state[param]['exp_avg_sq'].shape == param.shape
    if disabled == 'clone':
        # Disabled clone candidates must not consume the split budget.
        assert stats['split_parents'] == 2


def test_report_does_not_substitute_nearby_steps_or_double_count_recycling(tmp_path):
    records = [dict(event='test', global_step=s, **{k: v for k, v in zip(METRICS, vals)})
               for s, vals in [(1, [10., .1, .1]), (5900, [24., .65, .003]), (15000, [21., .5, .008])]]
    records.append(dict(event='run_end'))
    (tmp_path/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in records), encoding='utf-8')
    (tmp_path/'med_guidance').mkdir()
    events = [dict(event='allocation_metrics', actual_recycled_count=12),
              dict(event='recycle', actual_recycled_count=12),
              dict(event='medgemma_inference_slot', wait_sec=1.25)]
    (tmp_path/'med_guidance/guidance.jsonl').write_text('\n'.join(json.dumps(r) for r in events), encoding='utf-8')
    failure = tmp_path/'med_guidance/iter_006000'
    failure.mkdir()
    (failure/'semantic_error.json').write_text('{}', encoding='utf-8')
    result = collect_run(tmp_path, 15000)
    assert result['status'] == 'complete'
    assert result['best']['step'] == 5900
    assert '6000' not in result['fixed_steps']
    assert result['counters']['actual_recycled'] == 12
    assert result['counters']['semantic_failures'] == 1
    assert result['counters']['medgemma_inference_calls'] == 1
    assert result['counters']['medgemma_lock_wait_sec'] == 1.25


def test_aggregate_excludes_mismatched_initialization(tmp_path):
    experiments = [dict(id=name, seed=1, parent=parent) for name, parent in [('A0_3dgr', None), ('A1_schedule', 'A0_3dgr')]]
    (tmp_path/'manifest.json').write_text(json.dumps(dict(steps=15000, experiments=experiments)), encoding='utf-8')
    for index, exp in enumerate(experiments):
        run = tmp_path/'runs'/f'{exp["id"]}_s1'/'attempt_001'
        run.mkdir(parents=True)
        receipt = dict(status='complete', exit_code=0, run_directory=run.relative_to(tmp_path).as_posix())
        (run/'result.json').write_text(json.dumps(receipt), encoding='utf-8')
        records = [dict(event='initial_state', parameter_sha256=f'different_{index}'),
            dict(event='test', global_step=15000, **{k: v for k,v in zip(METRICS,[20.+index,.5,.01])}), dict(event='run_end')]
        (run/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in records), encoding='utf-8')
    report(tmp_path)
    result = json.loads((tmp_path/'ablation_report.json').read_text(encoding='utf-8'))
    assert result['paired_comparisons'][0]['initialization'] == 'mismatch'
    assert result['paired_seed_summary'] == []
