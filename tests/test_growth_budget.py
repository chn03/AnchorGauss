import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.densify_gate import DensifyGate
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.guidance_manager import GuidanceManager
from model_harness import load_model_class, make_model, populate_adam, training_config
from tools import ablate_mainline as mainline
from tools import ablate_architecture as arch
from test_mainline_ablation import differences, write_log

ROOT = Path(__file__).resolve().parents[1]


def config(**changes):
    values = dict(enabled=True, phase=12, probation_enabled=False, use_confidence_gate=False,
        semantic_enabled=False, semantic_in_priority=False, recycle_enabled=False,
        growth_budget_enabled=True, growth_budget_knots=[(0,6),(100,8),(200,20)],
        growth_max_add_per_event=2)
    values.update(changes)
    return GuidanceConfig.from_dict(values)


@pytest.mark.parametrize('changes', [
    dict(growth_budget_knots=[]), dict(growth_budget_knots=[(1,6),(100,8)]),
    dict(growth_budget_knots=[(0,6),(0,8)]), dict(growth_budget_knots=[(0,8),(100,6)]),
    dict(growth_budget_knots=[(0,6),(100,8.5)]), dict(growth_max_add_per_event=0),
    dict(growth_max_add_per_event=-1), dict(growth_max_add_per_event=1.5), dict(phase=2),
])
def test_bad_growth_settings_fail_before_training(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_integer_cap_boundaries_limit_and_disabled_compatibility():
    tracker = GaussianTracker(torch.zeros(6,3))
    gate = DensifyGate(config(), tracker, 20)
    assert [gate.budget_cap(t) for t in (0,49,50,99,100,150,199,200,1000)] == [6,6,7,7,8,14,19,20,20]
    assert [gate.available_growth(t) for t in (0,50,100,200)] == [0,1,2,2]
    candidates = torch.ones(6, dtype=torch.bool)
    assert gate.filter(candidates,100,cost=2).sum() == 1
    assert gate.filter(candidates,50,cost=2).sum() == 0
    off = DensifyGate(config(growth_budget_enabled=False), tracker, 20)
    assert off.budget_cap(0) == 20
    assert off.filter(candidates,0).all()
    with pytest.raises(ValueError, match='exceed max_gaussians'):
        DensifyGate(config(), tracker, 10)


@pytest.mark.parametrize('mode', ['global','operation_quota'])
def test_schedule_resists_candidate_spikes_and_pruning_catchup(mode):
    tracker = GaussianTracker(torch.zeros(6,3))
    gate = DensifyGate(config(density_budget_mode=mode), tracker, 20)
    counts = []
    for iteration in range(0,201,10):
        before = len(tracker)
        candidates = torch.ones(before, dtype=torch.bool)
        if mode == 'global':
            selected = gate.filter(candidates, iteration)
        else:
            clone = candidates.clone()
            clone[before//2:] = False
            selected = gate.filter_operations(clone, ~clone, iteration)
        n = int(selected.sum())
        assert n <= 2 and before + n <= gate.budget_cap(iteration)
        tracker.append(torch.zeros(n,3), iteration)
        counts.append(len(tracker))
        if iteration == 130:
            tracker.prune(torch.arange(len(tracker)) >= 4)
    assert counts[0] == 6
    assert max(counts) <= 20


def test_real_clone_split_share_growth_limit_before_threshold_pruning(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    with torch.no_grad():
        model._scaling[3:] = -2.
        model._intensity[0] = -20.
    cfg = training_config(**{k:v for k,v in config(density_budget_mode='operation_quota',
        budget_priority_enabled=False).to_dict().items() if k!='enabled'})
    cfg['max_gaussians'] = 20
    manager = GuidanceManager(model, cfg, tmp_path, iteration=100)
    counts = []
    original_append = model.densification_postfix
    def checked_append(*args, **kwargs):
        original_append(*args, **kwargs)
        counts.append(len(model.get_xyz))
        assert len(model.get_xyz) <= manager.gate.budget_cap(manager.iteration)
    monkeypatch.setattr(model, 'densification_postfix', checked_append)
    model._xyz.grad = torch.ones_like(model._xyz)
    with torch.no_grad():
        model.densify_and_prune(1e-5,.0001,2)
    event = manager.last_growth_event
    assert event['net_added'] == 2
    assert event['created'] == 3  # one clone + two split children
    assert event['pre_prune_count'] == 8
    assert event['pruned'] == 2
    assert event['count_after'] == 6
    assert max(counts) == 8
    assert len(model.get_xyz) == len(manager.tracker)
    for group in model.optimizer.param_groups:
        param = group['params'][0]
        assert model.optimizer.state[param]['exp_avg'].shape == param.shape
        assert model.optimizer.state[param]['exp_avg_sq'].shape == param.shape
    # Same parameters/tracker can resume against the later scheduled cap.
    restored = GuidanceManager(model, cfg, tmp_path/'resume', iteration=101)
    restored.load_state_dict(manager.state_dict(), 101)
    assert restored.gate.available_growth(101) == 2


def test_incompatible_initial_or_resumed_count_is_not_silently_pruned(monkeypatch,tmp_path):
    model = make_model(load_model_class(monkeypatch),n=7)
    cfg = training_config(**{k:v for k,v in config().to_dict().items() if k!='enabled'})
    cfg['max_gaussians'] = 20
    with pytest.raises(ValueError, match='scheduled growth cap'):
        GuidanceManager(model,cfg,tmp_path,iteration=0)
    assert len(model.get_xyz) == 7
    assert len(GuidanceManager(model,cfg,tmp_path/'later',iteration=100).tracker) == 7


def test_four_cells_change_only_growth_controls_and_semantic_feedback():
    for scene in ('foot','abdomen'):
        base = yaml.safe_load((ROOT/'configs'/f'{scene}_6.yaml').read_text(encoding='utf-8'))
        cells = mainline.make_growth_configs(base,2027)
        original = mainline.make_mainline_configs(base,2027)
        assert cells['GR0_fast_observe'] == original['C4_med_observe']
        assert cells['GR1_fast_semantic'] == original['C5_semantic_priority']
        assert differences(cells['GR3_ramp_semantic'],cells['GR2_ramp_observe']) == {'med_guidance.semantic_in_priority'}
        assert differences(cells['GR2_ramp_observe'],cells['GR0_fast_observe']) == {
            'med_guidance.growth_budget_enabled','med_guidance.growth_budget_knots',
            'med_guidance.growth_max_add_per_event'}
        for cfg in cells.values():
            assert cfg['med_guidance']['semantic_update_iters'] == [5100]
            assert cfg['med_guidance']['split_quota_scale'] == 0
            assert not cfg['med_guidance']['recycle_enabled']
            assert cfg['early_stop_start_iter'] == cfg['densify_until_iter'] == 6000
            assert cfg['early_stop_patience'] == 15
            assert cfg['train_angle_protocol'] == 'configured_start'


def test_growth_suite_prepare_and_stdout_summary_write_no_reports(tmp_path,monkeypatch,capsys):
    suite = tmp_path/'growth'
    args = SimpleNamespace(suite=suite,design='growth_semantic',scenes=['foot','abdomen'],views=[6],
        seed=2027,repeats=2,steps=15000,patience=15,min_delta=.001,save_images=False,
        model_path='local_weights',model_python='',inference_slots_per_gpu=1)
    mainline.prepare(args)
    manifest = arch.read_manifest(suite)
    assert len(manifest['experiments']) == 16
    arch.verify_suite(suite,manifest)
    configs = [yaml.safe_load((suite/e['config']).read_text(encoding='utf-8')) for e in manifest['experiments']]
    assert configs[:8] == configs[8:]
    result = mainline.report_mainline(suite,stdout_only=True)
    assert len(result['runs']) == 16
    assert not list(suite.glob('*report*')) and not list(suite.glob('*.csv'))
    assert '| foot | GR2_ramp_observe' in capsys.readouterr().out
    args.views = [8]
    args.suite = tmp_path/'invalid'
    with pytest.raises(ValueError,match='only'):
        mainline.prepare(args)
    assert not args.suite.exists()


def test_factorial_summary_has_all_four_contrasts_and_does_not_hide_negative_interaction(capsys):
    rows = []
    for condition,score in zip(mainline.GROWTH_CONDITIONS, [20.,21.,23.,23.5]):
        values = {k:v for k,v in zip(arch.METRICS,[score,.5,.01])}
        rows.append(dict(scene='foot',seed=2027,repeat=1,views=6,condition=condition,
            status='complete',best=dict(step=5700,**values),evaluations={'5700':values},
            initial_parameter_sha256='same'))
    result = mainline.print_growth_results(rows)
    assert len(result['comparisons']) == 4
    assert result['interactions'][0]['delta'][arch.METRICS[0]] == -.5
    assert 'missing events are unverified' in capsys.readouterr().out


def test_report_verifies_growth_events_and_semantic_effect_before_best(tmp_path):
    ident = mainline.experiment_id('foot',6,'GR3_ramp_semantic',1)
    cfg = dict(med_guidance=dict(semantic_update_iters=[5100],semantic_enabled=True))
    (tmp_path/'config.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    exp = dict(id=ident,condition='GR3_ramp_semantic',scene='foot',views=6,seed=2027,repeat=1,
               config='config.yaml',parent=None)
    run = tmp_path/'runs'/f'{ident}_s2027'/'attempt_001'
    write_log(run,[20.,25.,24.],dict(stop_reason='early_stop',stopped_iteration=7500),steps=(5000,5700,7500))
    (run/'result.json').write_text(json.dumps(dict(status='complete',exit_code=0,
        run_directory=run.relative_to(tmp_path).as_posix())),encoding='utf-8')
    (run/'med_guidance').mkdir()
    events = [dict(event='growth_budget',iteration=t,completed_steps=t+1,net_added=3000,
        allowed_net_add=3000,pre_prune_count=cap,scheduled_cap=cap)
        for t,cap in ((5100,273000),(5600,288000),(5700,291000))]
    (run/'med_guidance'/'guidance.jsonl').write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')
    rows = mainline.load_rows(tmp_path,dict(experiments=[exp],steps=15000))
    assert rows[0]['growth_checks'] == dict(events=3,max_net_add=3000,violations=0,
        net_added_after_semantic_before_best=6000)
