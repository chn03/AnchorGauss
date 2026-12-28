import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml

from med_guidance.guidance_config import GuidanceConfig
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.densify_gate import DensifyGate
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.regional_allocation import (projection_demand, project_volume, select_targets,
    shuffled_prior, allocate_quotas, admission_amplitude, admit_regional_gaussians)
from med_guidance.semantic_reference import shared_reference
from med_guidance.semantic_volume import build_semantic_volume
from model_harness import load_model_class, make_model, populate_adam, training_config
from test_mainline_ablation import differences
from test_semantics import result as roi_result
from tools import ablate_mainline as mainline
from tools import ablate_architecture as arch


def settings(**changes):
    config = dict(enabled=True, phase=12, regional_budget_enabled=True, regional_birth_enabled=True,
        recycle_enabled=False, semantic_enabled=False, semantic_in_confidence=False,
        semantic_in_priority=False, confidence_enabled=False, probation_enabled=False,
        use_confidence_gate=False, density_budget_mode='operation_quota', split_quota_scale=0.,
        regional_max_add=2, regional_bins=2, regional_cell_size=2)
    config.update(changes)
    return GuidanceConfig.from_dict(config)


def test_projection_derivative_uses_forward_scaling_and_layout():
    class Rays:
        def forward_project(self, volume):
            return volume.sum(-1) / 7
    volume = torch.randn(4,4,4)
    observed = torch.ones(1,4,4)
    demand,predicted,loss = projection_demand(volume,Rays(),observed)
    expected = (2*(observed-predicted)/observed.numel()/7).clamp_min(0)
    # Training's transpose(1,4) sends [1,z,y,x,1] to [1,y,x,z].
    expected = expected[...,None].expand(1,4,4,4)[0].permute(2,0,1)
    assert torch.allclose(demand,expected)
    assert not demand.requires_grad and not volume.requires_grad
    assert loss == pytest.approx(float(((predicted-observed)**2).mean()))
    zero,_,_ = projection_demand(torch.ones(4,4,4),Rays(),torch.zeros(1,4,4))
    assert zero.count_nonzero() == 0


def test_quota_capacity_and_semantic_only_gate_positive_demand():
    assert allocate_quotas(torch.tensor([100.,1.,0.]),torch.tensor([1,5,5]),5).tolist() == [1,4,0]
    c = settings(regional_semantic_weight=2)
    demand = torch.ones(8,8,8)
    prior = torch.zeros_like(demand)
    prior[:4,:4,:4] = 1
    base,base_diag = select_targets(demand,16,c)
    selected,diag = select_targets(demand,16,c,prior)
    assert len(selected) == len(selected.unique()) == 16
    assert diag['region_quotas'][0] > base_diag['region_quotas'][0]
    assert not torch.equal(selected,base)
    demand[:4,:4,:4] = 0
    _,diag = select_targets(demand,16,c,prior)
    assert diag['region_quotas'][0] == 0
    empty,_ = select_targets(torch.zeros_like(demand),16,c,prior)
    assert len(empty) == 0
    all_ids,_ = select_targets(torch.ones_like(demand),9999,c)
    assert len(all_ids) == 4**3


def test_physical_tiebreak_limits_semantic_replacements_to_declared_fraction():
    generator = torch.Generator().manual_seed(17)
    demand = torch.rand(8,8,8,generator=generator)
    c = settings(regional_semantic_strategy='physical_tiebreak', regional_semantic_fraction=.25,
                 regional_semantic_pool_factor=2., regional_semantic_weight=4.)
    base, _ = select_targets(demand,16,c)
    maxima, indices = F.max_pool3d(demand[None,None],2,2,return_indices=True)
    ids, scores = indices.flatten(), maxima.flatten()
    pool = ids[torch.argsort(scores,descending=True,stable=True)[:32]]
    novel = pool[~torch.isin(pool,base)]
    prior = torch.zeros_like(demand)
    prior.flatten()[novel] = 1
    selected, diagnostics = select_targets(demand,16,c,prior)
    changed = int((~torch.isin(selected,base)).sum())
    assert 0 < changed <= 4
    assert diagnostics['semantic_max_replacements'] == 4
    assert diagnostics['semantic_replacements'] == changed
    assert diagnostics['semantic_candidate_pool'] == 32


def test_shuffle_is_reproducible_histogram_preserving_and_rng_independent():
    prior = torch.arange(512).float().reshape(8,8,8)
    state = torch.get_rng_state().clone()
    shuffled = shuffled_prior(prior,2,2027)
    assert torch.equal(torch.get_rng_state(),state)
    assert torch.equal(prior.flatten().sort().values,shuffled.flatten().sort().values)
    assert not torch.equal(prior,shuffled)
    assert torch.equal(shuffled,shuffled_prior(prior,2,2027))


def test_line_search_rejects_wrong_direction_and_bounds_intensity():
    predicted,observed = torch.zeros(4),torch.ones(4)
    alpha,after = admission_amplitude(predicted,observed,torch.ones(4),.05,.0002)
    assert alpha == .05 and after < 1
    for direction in (-torch.ones(4),torch.zeros(4),torch.full((4,),float('nan'))):
        assert admission_amplitude(predicted,observed,direction,.05,.0002)[0] == 0
    assert admission_amplitude(predicted,observed,torch.ones(4)*1e8,.05,.0002)[0] == 0


def test_reserve_ceiling_no_early_event_throttle_and_late_shared_limit():
    tracker = GaussianTracker(torch.zeros(50000,3))
    gate = DensifyGate(settings(regional_max_add=1000),tracker,300000)
    assert [gate.budget_cap(t) for t in (0,2999,3000,3100,5000,5900,6000)] == [270000,270000,270000,271000,290000,299000,300000]
    assert gate.available_growth(100) == 220000
    assert gate.available_growth(3100) == 1000


def analytic_renderer(model):
    def compute(xyz, grid_expanded, intensity, inv_cov, scales):
        grid = grid_expanded.squeeze(-2)
        diff = grid[...,None,:] - xyz
        exponent = (diff.square()/scales.square()).sum(-1) * -.5
        return (exponent.exp()*intensity[:,0]).sum(-1,keepdim=True)
    model.compute_intensity = compute
    model.grid_sample = lambda grid: compute(model.get_xyz, grid.unsqueeze(-2), model.get_intensity,
                                            None, model.get_scaling)


def test_real_adam_append_physical_admission_and_checkpoint(monkeypatch,tmp_path):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    analytic_renderer(model)
    cfg = training_config(**{k:v for k,v in settings().to_dict().items() if k != 'enabled'})
    cfg.update(max_gaussians=20,min_intensity=.0001,densification_interval=100)
    manager = GuidanceManager(model,cfg,tmp_path)
    manager.iteration = 4000
    axis = torch.linspace(0,1,8)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    projector = SimpleNamespace(forward_project=lambda x:x)
    before = model.grid_sample(grid)[0,...,0].detach()
    observed = project_volume(projector,before+.02)
    old_states = [copy.deepcopy(model.optimizer.state[g['params'][0]]) for g in model.optimizer.param_groups]
    event = admit_regional_gaussians(manager,grid,projector,observed)
    assert event['added'] == 2 and event['count_after'] == 8
    assert event['predicted_projection_mse_after'] < event['projection_mse_before']
    actual = project_volume(projector,model.grid_sample(grid)[0,...,0])
    assert float(((actual-observed)**2).mean()) == pytest.approx(event['predicted_projection_mse_after'],rel=1e-5)
    assert len(manager.tracker) == 8
    for group,old in zip(model.optimizer.param_groups,old_states):
        state = model.optimizer.state[group['params'][0]]
        assert state['exp_avg'].shape[0] == 8
        assert torch.equal(state['exp_avg'][:6],old['exp_avg'])
        assert state['exp_avg'][6:].count_nonzero() == 0
    manager.semantic_reference_sha256 = 'shared-prior'
    restored = GuidanceManager(model,cfg,tmp_path/'resume')
    restored.load_state_dict(manager.state_dict(),4000)
    assert restored.semantic_reference_sha256 == 'shared-prior'
    # Excess attenuation cannot justify new positive Gaussians.
    no_add = admit_regional_gaussians(restored,grid,projector,torch.zeros_like(observed))
    assert no_add['added'] == 0 and len(model.get_xyz) == 8


def test_active_birth_disables_clone_split_but_not_threshold_pruning(monkeypatch,tmp_path):
    model = make_model(load_model_class(monkeypatch))
    model._xyz.grad = torch.ones_like(model.get_xyz)
    cfg = training_config(**{k:v for k,v in settings().to_dict().items() if k != 'enabled'})
    cfg.update(max_gaussians=20,densification_interval=100)
    manager = GuidanceManager(model,cfg,tmp_path)
    manager.iteration=3100
    model._intensity.data[0] = -100
    with torch.no_grad():
        model.densify_and_prune(0.,.0001,2)
    assert model.last_density_stats['clone_added'] == model.last_density_stats['split_parents'] == 0
    assert model.last_density_stats['pruned'] == 1 and len(manager.tracker) == 5
    assert manager.regional_birth_due(5900) and not manager.regional_birth_due(6000)


def test_frozen_reference_reused_and_identity_checked(tmp_path):
    events=[]
    c=settings(semantic_reference_cache=str(tmp_path/'reference.json'), semantic_update_iters=[3000])
    manager=SimpleNamespace(config=c,training_config=dict(data='abdomen',num_proj=6),
        iteration=3000,output_directory=tmp_path,logger=SimpleNamespace(event=events.append))
    results=[roi_result('axial')]
    first=shared_reference(manager,torch.ones(9,9,9),lambda:results)
    sha=manager.semantic_reference_sha256
    second=shared_reference(manager,torch.zeros(9,9,9),lambda:pytest.fail('duplicate inference'))
    assert first == second and manager.semantic_reference_sha256 == sha
    assert events[-1]['cache_hit'] and events[-1]['source_snapshot_sha256'] != events[-1]['current_snapshot_sha256']
    manager.training_config['data']='foot'
    with pytest.raises(ValueError,match='identity mismatch'):
        shared_reference(manager,torch.ones(4,4,4),lambda:results)


def test_plateau_prior_is_confidence_support_not_self_reported_importance():
    roi=roi_result('axial')
    prior,importance=build_semantic_volume([roi],(9,9,9),GuidanceConfig(semantic_fusion='plateau_max'))
    assert prior[4,4,4] == pytest.approx(.95)
    assert prior[4,2,2] == prior[4,4,4]
    assert torch.allclose(importance,prior*.25)


def test_regional_suite_isolates_modules_and_keeps_new_protocol_baseline(tmp_path,monkeypatch,capsys):
    root=Path(__file__).resolve().parents[1]
    base=yaml.safe_load((root/'configs/abdomen_6.yaml').read_text())
    configs=mainline.make_regional_configs(base,2027)
    previous=mainline.make_mainline_configs(base,2027)
    assert configs['P0_3dgr_new'] == previous['C1_physics']
    assert configs['P1_capacity'] == previous['C2_capacity']
    for child,parent,field in [('P3_physical','P2_reserve_clone','regional_birth_enabled'),
        ('P4_observe','P3_physical','semantic_enabled'),
        ('P5_semantic','P4_observe','regional_semantic_mode'),
        ('P6_shuffled','P5_semantic','regional_semantic_mode')]:
        assert differences(configs[child],configs[parent]) == {f'med_guidance.{field}'}
    suite=tmp_path/'regional'
    monkeypatch.setattr(mainline.sys,'argv',['ablate_mainline.py','prepare','--suite',str(suite),
                                         '--design','abdomen_regional'])
    mainline.main()
    manifest=arch.read_manifest(suite)
    assert len(manifest['experiments']) == 14 and manifest['scenes'] == ['abdomen']
    arch.verify_suite(suite,manifest)
    paths={}
    for exp in manifest['experiments']:
        cfg=yaml.safe_load((suite/exp['config']).read_text())
        if exp['condition'] in ('P4_observe','P5_semantic','P6_shuffled'):
            paths.setdefault(exp['repeat'],set()).add(cfg['med_guidance']['semantic_reference_cache'])
    assert all(len(p)==1 for p in paths.values()) and paths[1] != paths[2]
    report=mainline.report_mainline(suite)
    assert len(report['runs']) == 14 and not report['comparisons']
    assert not list(suite.glob('*report*'))
    assert 'MAIN BASELINE = P0' in capsys.readouterr().out


def test_semantic_adapter_suite_uses_full_budget_physical_backbone():
    root=Path(__file__).resolve().parents[1]
    base=yaml.safe_load((root/'configs/abdomen_6.yaml').read_text())
    configs=mainline.make_semantic_adapter_configs(base,2027)
    full=mainline.make_full_budget_configs(base,2027)
    regional=mainline.make_regional_configs(base,2027)
    assert configs['S0_3dgr_new'] == regional['P0_3dgr_new']
    assert configs['S1_physical'] == full['F1_physical']
    observe=configs['S2_observe_adapter']['med_guidance']
    assert observe['full_budget_enabled'] and observe['semantic_axis_mode']=='axial_context'
    assert observe['semantic_input_mode']=='relative_multicontrast'
    assert observe['semantic_fusion']=='axial_consensus_boundary'
    assert observe['regional_semantic_strategy']=='physical_tiebreak'
    assert differences(configs['S3_semantic_adapter'],configs['S2_observe_adapter']) == {
        'med_guidance.regional_semantic_mode'}
    assert differences(configs['S4_shuffled_adapter'],configs['S3_semantic_adapter']) == {
        'med_guidance.regional_semantic_mode'}


def test_regional_report_uses_shared_prior_and_retains_strong_baseline(capsys):
    rows=[]
    for condition in mainline.REGIONAL_CONDITIONS:
        metrics=dict(zip(arch.METRICS,[27.,.73,.002]))
        rows.append(dict(scene='abdomen',views=6,seed=2027,repeat=1,condition=condition,
            status='complete',best=dict(step=5700,**metrics),evaluations={'6000':metrics},
            initial_parameter_sha256='same',regional_checks=dict(prior_sha256='frozen')))
    report=mainline.print_regional_results(rows)
    pairs={(p['child'],p['parent']):p for p in report['comparisons']}
    assert ('P5_semantic','P0_3dgr_new') in pairs
    assert ('P5_semantic','P1_capacity') in pairs
    assert pairs['P5_semantic','P6_shuffled']['shared_prior'] == 'matched'
    assert 'Fixed-step 6000' in capsys.readouterr().out
    rows[-1]['regional_checks']['prior_sha256']='different'
    report=mainline.print_regional_results(rows)
    mismatch=[p for p in report['comparisons'] if p['parent']=='P6_shuffled'][0]
    assert mismatch['shared_prior']=='UNVERIFIED/MISMATCH'
    rows[-1]['status']='failed'
    report=mainline.print_regional_results(rows)
    assert not any(p['parent']=='P6_shuffled' for p in report['comparisons'])


@pytest.mark.parametrize('changes', [dict(regional_birth_enabled=True,regional_budget_enabled=False),
    dict(regional_start_iter=0),dict(regional_reserve_fraction=0),dict(regional_max_add=0),
    dict(recycle_enabled=True),dict(regional_semantic_mode='true'),
    dict(semantic_allow_lowres_snapshot=True,semantic_update_iters=[0]),
    dict(semantic_reference_cache='x',semantic_update_iters=[3100])])
def test_invalid_regional_experiments_fail_before_training(changes):
    with pytest.raises(ValueError):
        settings(**changes)
