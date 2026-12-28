from pathlib import Path

import pytest
import torch
import yaml

from med_guidance.gaussian_confidence import evaluate_confidence, normalize_signal
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.guidance_config import GuidanceConfig
from tools import ablate_architecture as arch
from tools import ablate_mainline as mainline
from test_mainline_ablation import differences


ROOT = Path(__file__).resolve().parents[1]


def test_module_matrix_retains_references_and_isolates_score_terms():
    base = yaml.safe_load((ROOT/'configs'/'abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = mainline.make_module_configs(base,2027)
    original = mainline.make_mainline_configs(base,2027)
    assert list(configs) == list(mainline.MODULE_CONDITIONS)
    for new, old in [('M0_3dgr','C0_3dgr'), ('M1_physics','C1_physics'),
                     ('M2_capacity','C2_capacity'), ('M4_structure','C3_priority'),
                     ('M5_med_observe','C4_med_observe'), ('M6_full','C5_semantic_priority')]:
        assert configs[new] == original[old]
    for child,parent,field in [
        ('M4_structure','M3_temporal','structural_priority_enabled'),
        ('M5_med_observe','M4_structure','semantic_enabled'),
        ('M6_full','M5_med_observe','semantic_in_priority'),
        ('M7_no_temporal','M6_full','temporal_priority_enabled'),
        ('M8_no_structure','M6_full','structural_priority_enabled')]:
        assert differences(configs[child],configs[parent]) == {f'med_guidance.{field}'}
    for cfg in configs.values():
        med = cfg['med_guidance']
        assert (cfg['data'],cfg['num_proj'],cfg['startAngle'],cfg['totalAngle']) == ('abdomen',6,0.,180.)
        assert cfg['train_angle_protocol'] == 'configured_start'
        assert med['semantic_update_iters'] == [5100]
        assert cfg['early_stop_start_iter'] == 6000 and cfg['early_stop_patience'] == 15
        assert cfg['max_gaussians'] == 300000 and not cfg['save_result_images']
        assert not med['recycle_enabled'] and not med['growth_budget_enabled']
        assert not med['use_confidence_gate'] and not med['probation_enabled']
        assert not med['semantic_in_confidence']
        assert med['semantic_weight'] == .2 and med['structure_weight'] == .35
    for name in list(configs)[2:]:
        assert configs[name]['densify_until_iter'] == 6000
        assert configs[name]['med_guidance']['split_quota_scale'] == 0.
    for changes in [dict(data='foot'),dict(num_proj=8)]:
        with pytest.raises(ValueError,match='only abdomen'):
            mainline.make_module_configs(dict(base,**changes),2027)


@pytest.mark.parametrize('temporal,structural,semantic', [
    (True,True,True), (False,True,True), (True,False,True), (True,True,False),
])
def test_ablation_removes_only_requested_allocation_score_term(temporal,structural,semantic):
    positions = torch.full((2,3),.5)
    tracker = GaussianTracker(positions)
    tracker.data['gradient_ema'].copy_(torch.tensor([1.,4.]))
    cfg = GuidanceConfig(temporal_priority_enabled=temporal,structural_priority_enabled=structural,
        semantic_in_priority=semantic,semantic_in_confidence=False,confidence_ema_decay=0.)
    structure,importance = torch.full((3,3,3),.6),torch.full((3,3,3),.8)
    t = normalize_signal(tracker.data['gradient_ema'],cfg.normalization_quantile,cfg.epsilon)
    s = torch.full((2,),cfg.structure_weight*.6)
    m = torch.full((2,),cfg.semantic_weight*.8)
    evaluate_confidence(tracker,positions,structure,importance,importance,cfg,5100)
    expected = (t if temporal else torch.zeros_like(t))
    expected_s = s if structural else torch.zeros_like(s)
    expected_m = m if semantic else torch.zeros_like(m)
    assert torch.allclose(tracker.data['allocation_priority'], expected+expected_m+expected_s)
    assert torch.allclose(tracker.data['allocation_priority_base'], expected+expected_s)
    assert torch.allclose(tracker.data['allocation_priority_semantic'], expected_m)
    # Removing a ranking module must not corrupt the tracker or confidence path.
    assert torch.equal(tracker.data['gradient_ema'],torch.tensor([1.,4.]))
    assert torch.allclose(tracker.data['structural_score'],torch.full((2,),.6))
    assert torch.allclose(tracker.data['confidence_score'],torch.full((2,),.45+.35*.6))
    if temporal and structural and semantic:
        # Preserve the exact historical arithmetic with all flags at defaults.
        sampled_s = tracker.data['structural_score']
        expected_legacy = t + cfg.semantic_weight*cfg.semantic_factor(5100)*torch.full((2,),.8) + cfg.structure_weight*sampled_s
        assert torch.equal(tracker.data['allocation_priority'],expected_legacy)


def test_module_cli_defaults_to_abdomen_and_prints_without_report_files(tmp_path,monkeypatch,capsys):
    suite = tmp_path/'modules'
    monkeypatch.setattr(mainline.sys,'argv', ['ablate_mainline.py','prepare',
        '--suite',str(suite),'--design','abdomen_modules'])
    mainline.main()
    manifest = arch.read_manifest(suite)
    assert manifest['scenes'] == ['abdomen'] and manifest['views'] == [6]
    assert manifest['seeds'] == [2027] and manifest['repeats'] == 2
    assert len(manifest['experiments']) == 18
    arch.verify_suite(suite,manifest)
    configs = [yaml.safe_load((suite/e['config']).read_text(encoding='utf-8')) for e in manifest['experiments']]
    assert configs[:9] == configs[9:]
    result = mainline.report_mainline(suite)
    assert len(result['runs']) == 18 and not result['comparisons']
    assert not list(suite.glob('*report*')) and not list(suite.glob('*.csv'))
    assert 'M0 is the original algorithm reference' in capsys.readouterr().out
    invalid = tmp_path/'invalid'
    monkeypatch.setattr(mainline.sys,'argv', ['ablate_mainline.py','prepare',
        '--suite',str(invalid),'--design','abdomen_modules','--scenes','foot'])
    with pytest.raises(ValueError,match='only --scenes abdomen'):
        mainline.main()
    assert not invalid.exists()


def test_report_includes_addition_removal_and_strong_baseline_comparisons(capsys):
    rows = []
    for repeat in (1,2):
        for i,condition in enumerate(mainline.MODULE_CONDITIONS):
            # Full improves over its observer but loses to the simpler capacity baseline.
            score = [24.,26.,27.2,27.1,26.9,26.9,27.,27.05,26.95][i]
            metrics = dict(zip(arch.METRICS,[score,.7,.002]))
            rows.append(dict(scene='abdomen',seed=2027,repeat=repeat,views=6,condition=condition,
                status='complete',best=dict(step=5700,**metrics),evaluations={'5700':metrics},
                initial_parameter_sha256='original' if i==0 else 'same'))
    result = mainline.print_module_results(rows)
    assert len(result['comparisons']) == 20
    pairs = {(v['child'],v['parent'],v['repeat']):v for v in result['comparisons']}
    assert pairs['M6_full','M5_med_observe',1]['delta_peak'][arch.METRICS[0]] > 0
    assert pairs['M6_full','M2_capacity',1]['delta_peak'][arch.METRICS[0]] < 0
    assert pairs['M6_full','M7_no_temporal',1]['delta_peak'][arch.METRICS[0]] < 0
    assert pairs['M6_full','M8_no_structure',1]['delta_peak'][arch.METRICS[0]] > 0
    assert pairs['M1_physics','M0_3dgr',1]['initialization'] == 'mismatch'
    summary = result['paired_repeat_summary']
    assert len(summary) == 10 and all(v['n'] == 2 for v in summary)
    assert 'M6_full - M2_capacity' in capsys.readouterr().out
