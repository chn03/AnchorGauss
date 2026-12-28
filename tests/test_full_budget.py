import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from med_guidance.full_budget import distribute_copies
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.guidance_manager import GuidanceManager
from model_harness import load_model_class, make_model, populate_adam, training_config
from test_mainline_ablation import differences
from tools import ablate_mainline as mainline
from tools import ablate_architecture as arch


ROOT = Path(__file__).resolve().parents[1]


def config(target=20, **changes):
    med=dict(full_budget_enabled=True, full_budget_start_step=3000, recycle_enabled=False,
        semantic_enabled=False, semantic_in_priority=False, semantic_in_confidence=False,
        confidence_enabled=False, probation_enabled=False, use_confidence_gate=False,
        density_budget_mode='operation_quota', split_quota_scale=0.)
    med.update(changes)
    return dict(training_config(**med), max_gaussians=target, min_intensity=.0001,
                densification_interval=100)


def volume(model, points):
    diff=points[:,None,:] - model.get_xyz[None]
    return ((-.5*(diff.square()/model.get_scaling[None].square()).sum(-1)).exp()
            * model.get_intensity[:,0]).sum(-1)


def test_fill_preserves_volume_and_parent_adam_state_without_zero_padding(monkeypatch,tmp_path):
    model=make_model(load_model_class(monkeypatch))
    populate_adam(model)
    generator=torch.Generator().manual_seed(2027)
    with torch.no_grad():
        model._xyz.copy_(torch.rand((6,3),generator=generator))
        model._scaling.copy_((torch.rand((6,3),generator=generator)*.1+.01).log())
    manager=GuidanceManager(model,config(target=19),tmp_path)
    manager.iteration=2999
    manager.full_budget_candidate_ids=manager.tracker.data['gaussian_id'][1:3].clone()
    points=torch.cat([model.get_xyz.detach().clone(),torch.rand((50,3),generator=generator)])
    before=volume(model,points).detach()
    old_states=[copy.deepcopy(model.optimizer.state[g['params'][0]]) for g in model.optimizer.param_groups]
    manager.enforce_full_budget()
    assert len(model.get_xyz)==len(manager.tracker)==19
    assert torch.allclose(volume(model,points),before,atol=2e-7,rtol=1e-6)
    assert (model.get_intensity >= .0002).all()
    assert manager.last_full_budget_event['added']==13
    assert manager.last_full_budget_event['qualified_copies']==13
    assert manager.last_full_budget_event['fallback_copies']==0
    for group,old in zip(model.optimizer.param_groups,old_states):
        state=model.optimizer.state[group['params'][0]]
        for key in ('exp_avg','exp_avg_sq'):
            assert torch.equal(state[key][:6],old[key])
            assert state[key][6:].count_nonzero()==0
    assert len(manager.tracker.data['gaussian_id'].unique())==19


def test_exactly_300000_real_rows_and_post_pruning_refill(monkeypatch,tmp_path):
    model=make_model(load_model_class(monkeypatch),n=298500)
    manager=GuidanceManager(model,config(target=300000),tmp_path)
    manager.on_iteration_begin(2998)
    assert len(model.get_xyz)==298500  # completed step 2999: not yet enabled
    manager.on_iteration_begin(2999)
    assert len(model.get_xyz)==len(manager.tracker)==300000
    assert manager.last_full_budget_event['fallback_copies']==1500
    # At the ceiling, cloning has no free slots, but density control MUST still
    # prune; maintenance then reuses the freed rows at the end of this step.
    with torch.no_grad():
        model._intensity[:1700]=-100
    model._xyz.grad=torch.ones_like(model._xyz)
    manager.on_iteration_begin(3000)
    with torch.no_grad():
        model.densify_and_prune(1e-5,.0001,2)
    assert len(model.get_xyz)==298300
    manager.on_iteration_end()
    assert len(model.get_xyz)==len(manager.tracker)==300000
    assert manager.last_full_budget_event['added']==1700  # exceeds old 1000 limit
    manager.on_iteration_begin(7000)
    manager.on_iteration_end()
    assert len(model.get_xyz)==300000  # still full after densification stopped


def test_fill_uses_fallback_and_fails_explicitly_if_valid_mass_is_insufficient(monkeypatch,tmp_path):
    model=make_model(load_model_class(monkeypatch),n=3)
    with torch.no_grad():
        model._intensity.copy_(model.inverse_intensity_activation(torch.tensor([[.0004],[.5],[.5]])))
    manager=GuidanceManager(model,config(target=8),tmp_path)
    manager.iteration=3000
    manager.full_budget_candidate_ids=manager.tracker.data['gaussian_id'][:1].clone()
    manager.enforce_full_budget()
    assert len(model.get_xyz)==8 and manager.last_full_budget_event['fallback_copies']>0
    model=make_model(load_model_class(monkeypatch),n=3)
    with torch.no_grad():
        model._intensity.copy_(model.inverse_intensity_activation(torch.full((3,1),.00025)))
    manager=GuidanceManager(model,config(target=8),tmp_path/'insufficient')
    originals=[v.detach().clone() for v in (model._xyz,model._intensity,model._scaling,model._rotation)]
    manager.iteration=3000
    with pytest.raises(RuntimeError,match='No model parameters were changed'):
        manager.enforce_full_budget()
    for before,after in zip(originals,(model._xyz,model._intensity,model._scaling,model._rotation)):
        assert torch.equal(before,after)
    assert len(manager.tracker)==3


def test_copy_distribution_does_not_overshoot_or_loop_on_exhausted_parents():
    copies,missing=distribute_copies(torch.tensor([1,0,2,20]),torch.tensor([0,1,2,3]),10)
    assert copies.sum()==10 and missing==0
    assert copies[0]==1 and copies[1]==0 and copies[2]==2
    copies,missing=distribute_copies(torch.tensor([1,0]),torch.arange(2),10)
    assert copies.tolist()==[1,0] and missing==9


def test_full_budget_removes_regional_reserve_and_preserves_old_configs(monkeypatch,tmp_path):
    base=yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text())
    old=mainline.make_regional_configs(base,2027)
    configs=mainline.make_full_budget_configs(base,2027)
    assert not old['P5_semantic']['med_guidance']['full_budget_enabled']
    for child,parent,field in [('F1_physical','F0_capacity','regional_birth_enabled'),
        ('F2_observe','F1_physical','semantic_enabled'),
        ('F3_semantic','F2_observe','regional_semantic_mode'),
        ('F4_shuffled','F3_semantic','regional_semantic_mode')]:
        assert differences(configs[child],configs[parent])=={f'med_guidance.{field}'}
    for name,cfg in configs.items():
        model=make_model(load_model_class(monkeypatch))
        manager=GuidanceManager(model,cfg,tmp_path/name)
        assert [manager.gate.budget_cap(t) for t in (0,2000,3000,5000,6000)]==[300000]*5
        assert not manager.full_budget_active(2998) and manager.full_budget_active(2999)


def test_full_budget_suite_prepares_ten_jobs_and_audits_every_late_evaluation(tmp_path,monkeypatch,capsys):
    suite=tmp_path/'full'
    monkeypatch.setattr(mainline.sys,'argv',['ablate_mainline.py','prepare','--suite',str(suite),
        '--design','abdomen_full_budget'])
    mainline.main()
    manifest=arch.read_manifest(suite)
    assert len(manifest['experiments'])==10 and manifest['scenes']==['abdomen']
    arch.verify_suite(suite,manifest)
    exp=manifest['experiments'][0]
    run=suite/'fake_run'
    (run/'med_guidance').mkdir(parents=True)
    metric=dict(zip(arch.METRICS,[27.,.73,.002]))
    logs=[dict(event='test',global_step=s,**metric,**{'test/gaussian_count':n})
          for s,n in ((2900,298000),(3000,300000),(4000,299999),(6000,300000))]
    logs.append(dict(event='run_end',stopped_iteration=6000,stop_reason='early_stop'))
    (run/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in logs))
    monkeypatch.setattr(arch,'latest_receipt',lambda suite,e: dict(status='complete',exit_code=0,
                      run_directory='fake_run') if e['id']==exp['id'] else None)
    report=mainline.report_mainline(suite)
    check=report['runs'][0]['full_budget_checks']
    assert check['checked_evaluations']==3 and check['violations']==1
    assert check['min_count']==299999 and check['max_count']==300000
    assert not list(suite.glob('*report*'))
    assert 'EXACT COUNT' in capsys.readouterr().out


@pytest.mark.parametrize('changes',[dict(full_budget_start_step=0),dict(full_budget_start_step=1.5),
                                  dict(phase=2),dict(recycle_enabled=True)])
def test_full_budget_invalid_settings_fail(changes):
    with pytest.raises(ValueError):
        GuidanceConfig.from_dict(config(**changes)['med_guidance'])
