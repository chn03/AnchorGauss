import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.budgeted_allocation import donor_slots, due, fit_replacement, transport
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.regional_allocation import project_volume, select_targets
from med_guidance.tissue_prior import prepare_tissue_support
from med_guidance.semantic_reference import reference_identity, shared_reference
from med_guidance.slice_sampler import sample_slices
from med_guidance.tissue_single import plan_records, prepare_single_queries
from model_harness import load_model_class, make_model, populate_adam, training_config
from test_regional_allocation import analytic_renderer
from test_tissue_guidance import config as tissue_config, reference, result
from test_mainline_ablation import differences
from tools import ablate_semantic_mechanisms as mechanisms, ablate_architecture as arch


def fixture(monkeypatch,tmp_path,**changes):
    cls = load_model_class(monkeypatch)
    # Only the CPU renderer is replaced; parameter tensors and Adam are real.
    monkeypatch.setattr(cls,'get_inv_covariance',property(lambda self:torch.diag_embed(self.get_scaling.reciprocal().square())))
    model = make_model(cls)
    populate_adam(model)
    with torch.no_grad():
        model._xyz.fill_(.5)
        model._scaling.fill_(torch.tensor(.08).log())
        model._intensity.copy_(model.inverse_intensity_activation(torch.full((6,1),.002)))
    analytic_renderer(model)
    med = dict(full_budget_enabled=True,regional_budget_enabled=True,regional_birth_enabled=True,
        recycle_enabled=False,semantic_enabled=False,semantic_in_priority=False,semantic_in_confidence=False,
        confidence_enabled=False,regularization_mode='none',allocation_mode='physical',
        allocation_max_slots=1,regional_bins=2,regional_cell_size=2,regional_semantic_fraction=1.,
        regional_semantic_strategy='physical_tiebreak',regional_semantic_pool_factor=2.,
        probation_enabled=False,use_confidence_gate=False)
    med.update(changes)
    cfg = dict(training_config(**med),max_gaussians=6,min_intensity=.0001,densification_interval=100)
    manager = GuidanceManager(model,cfg,tmp_path)
    manager.iteration=5000
    axis = torch.linspace(0,1,8)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    projector = SimpleNamespace(forward_project=lambda x:x)
    before = model.grid_sample(grid)[0,...,0].detach()
    center = grid[0,1,1,1]
    delta = .04*torch.exp(-.5*((grid[0]-center)/(1/7)).square().sum(-1))
    observed = project_volume(projector,before+delta)
    return manager,grid,projector,observed


def snapshot_state(model,tracker):
    return ([g['params'][0].detach().clone() for g in model.optimizer.param_groups],
            copy.deepcopy(model.optimizer.state_dict()),copy.deepcopy(tracker.state_dict()))


def assert_state_equal(before,model,tracker):
    for expected,group in zip(before[0],model.optimizer.param_groups):
        assert torch.equal(expected,group['params'][0])
    current = model.optimizer.state_dict()
    for i,state in before[1]['state'].items():
        for key,value in state.items():
            assert torch.equal(value,current['state'][i][key])
    assert tracker.next_id==before[2]['next_id']
    for key,value in before[2]['data'].items():
        assert torch.equal(value,tracker.data[key])


def test_transport_moves_real_rows_and_preserves_count_and_untouched_adam(monkeypatch,tmp_path):
    manager,grid,projector,observed = fixture(monkeypatch,tmp_path)
    model,tracker = manager.model,manager.tracker
    before = snapshot_state(model,tracker)
    pointers = [id(g['params'][0]) for g in model.optimizer.param_groups]
    event = transport(manager,grid,projector,observed)
    assert event['reason']=='accepted' and event['moved']==1
    assert event['count_before']==event['count_after']==len(model.get_xyz)==len(tracker)==6
    assert event['actual_projection_mse_after']<event['projection_mse_before']
    assert event['mean_displacement']>0
    assert [id(g['params'][0]) for g in model.optimizer.param_groups]==pointers
    assert (model.get_intensity>.0001).all()
    for index,group in enumerate(model.optimizer.param_groups):
        state = model.optimizer.state[group['params'][0]]
        assert state['exp_avg'][0].count_nonzero()==0
        assert torch.equal(state['exp_avg'][1:],before[1]['state'][index]['exp_avg'][1:])
    assert tracker.data['recycle_count'][0]==1
    assert tracker.data['birth_iteration'][0]==5000
    ids,_ = donor_slots(model,tracker,6000,manager.config)
    assert 0 not in ids.tolist()  # a transported row is not repeatedly harvested
    restored = GuidanceManager(model,manager.training_config,tmp_path/'restored',iteration=5000)
    restored.load_state_dict(manager.state_dict(),5000)
    assert restored.tracker.data['recycle_count'][0]==1


@pytest.mark.parametrize('failure',['loss','exception'])
def test_actual_renderer_rejection_or_exception_rolls_back_parameters_and_optimizer(monkeypatch,tmp_path,failure):
    manager,grid,projector,observed = fixture(monkeypatch,tmp_path)
    model = manager.model
    before = snapshot_state(model,manager.tracker)
    render = model.grid_sample
    def checked(grid):
        if not torch.equal(model.get_xyz,before[0][0]):
            if failure=='exception':
                raise RuntimeError('fixture actual-render failure')
            return render(grid)*0+100
        return render(grid)
    model.grid_sample=checked
    if failure=='exception':
        with pytest.raises(RuntimeError,match='actual-render failure'):
            transport(manager,grid,projector,observed)
    else:
        event = transport(manager,grid,projector,observed)
        assert event['reason']=='actual_projection_check_rejected' and event['moved']==0
    assert_state_equal(before,model,manager.tracker)


def test_no_demand_or_no_mature_source_causes_no_mutation(monkeypatch,tmp_path):
    manager,grid,projector,observed = fixture(monkeypatch,tmp_path)
    before = snapshot_state(manager.model,manager.tracker)
    observed = project_volume(projector,manager.model.grid_sample(grid)[0,...,0]).detach()
    assert transport(manager,grid,projector,observed)['reason']=='no_positive_projection_demand'
    assert_state_equal(before,manager.model,manager.tracker)
    manager.tracker.data['birth_iteration'].fill_(4999)
    assert transport(manager,grid,projector,observed)['reason']=='no_mature_donor'


def test_source_removal_cost_is_included_and_schedule_is_explicit():
    predicted,observed = torch.zeros(4),torch.tensor([0.,0.,1.,1.])
    added = torch.tensor([0.,0.,1.,1.])
    assert fit_replacement(predicted,observed,torch.zeros(4),added,1.,.001)[0]==1.
    assert fit_replacement(predicted,observed,torch.tensor([10.,10.,0.,0.]),added,1.,.001)[0]==0
    cfg = GuidanceConfig(allocation_mode='physical')
    assert [due(cfg,s) for s in (4999,5000,5001,5100,5900,6000)]==[False,True,False,True,True,False]


def test_semantics_only_rerank_positive_physical_candidates():
    d = torch.zeros(8,8,8)
    d[0,0,0]=1.
    d[2,0,0]=.9
    prior = torch.zeros_like(d)
    prior[2,0,0]=1
    prior[7,7,7]=1  # no physical demand: never selected
    cfg = GuidanceConfig(regional_bins=1,regional_cell_size=2,regional_semantic_strategy='physical_tiebreak',
        regional_semantic_pool_factor=2.,regional_semantic_fraction=1.,regional_semantic_weight=2.)
    physical,_ = select_targets(d,1,cfg)
    semantic,_ = select_targets(d,1,cfg,prior)
    assert physical.tolist()==[0] and semantic.tolist()==[128]
    assert torch.equal(select_targets(d,1,cfg,torch.zeros_like(d))[0],physical)


def test_single_class_allocation_support_does_not_fabricate_bone_or_relax_tissue_tv(tmp_path):
    cfg = tissue_config(regularization_mode='none',tissue_prior_use='allocation',
        semantic_in_priority=False,semantic_in_confidence=False)
    support = torch.zeros(2,16,16,16)
    support[1,4:9,4:9,4:9]=.8
    maps = prepare_tissue_support(reference(),support,cfg,require_both=False)
    assert not maps[0].any() and maps[1].any()
    with pytest.raises(ValueError,match='Both bone'):
        prepare_tissue_support(reference(),support,cfg)
    with pytest.raises(ValueError,match='No confirmed'):
        prepare_tissue_support(reference(),torch.zeros_like(support),cfg,require_both=False)
    cfg = replace(cfg,semantic_reference_cache=str(tmp_path/'prior.json'))
    manager = SimpleNamespace(config=cfg,training_config={},iteration=5000,output_directory=tmp_path,
                              logger=SimpleNamespace(event=lambda e:None))
    results = [result(4,[[9,'soft_tissue',.8]]),result(8,[[9,'soft_tissue',.8]])]
    shared_reference(manager,reference(),lambda:results)
    assert (tmp_path/'prior.json').is_file()
    assert shared_reference(manager,reference(),lambda:pytest.fail('cache should be reused'))==results


def test_full_range_retains_high_values_without_changing_candidate_selection():
    volume = reference()
    volume[8,5,5]=2.
    volume[8,5,6]=4.
    base = tissue_config(tissue_query_mode='single_patch',tissue_patch_max_cells=16)
    wide = sample_slices(volume,'abdomen',6,base)
    full = sample_slices(volume,'abdomen',6,replace(base,single_patch_display='full_range'))
    assert wide[1]['image'].tobytes()==full[1]['image'].tobytes()  # selection image is unchanged
    assert wide[1]['image'].getpixel((5,5))[0]==wide[1]['image'].getpixel((6,5))[0]==255
    extra = full[1]['single_patch_display_image']
    assert extra.getpixel((5,5))[0]<extra.getpixel((6,5))[0]
    assert [r['metadata']['planned_cell_ids'] for r in plan_records(wide,base)] == [
        r['metadata']['planned_cell_ids'] for r in plan_records(full,replace(base,single_patch_display='full_range'))]
    q = prepare_single_queries(plan_records(full,replace(base,single_patch_display='full_range'))[1],
                               replace(base,single_patch_display='full_range'))
    assert all(r['metadata']['single_patch_input']['display']=='full_range' for r in q)


def test_allocation_suite_changes_only_transport_mode_and_shares_prior_identity(tmp_path,monkeypatch,capsys):
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    configs = mechanisms.make_configs(base,design='allocation')
    identities=[]
    for name,mode in mechanisms.ALLOCATION_MODES.items():
        cfg = GuidanceConfig.from_dict(configs[name]['med_guidance'])
        assert cfg.allocation_mode==mode and cfg.regularization_mode=='none'
        assert cfg.full_budget_enabled and cfg.single_patch_display=='full_range'
        assert cfg.tissue_prior_use=='allocation'
        if name!='V0_observe':
            assert differences(configs[name],configs['V0_observe'])=={'med_guidance.allocation_mode'}
        identities.append(reference_identity(SimpleNamespace(config=cfg,training_config={},iteration=5000)))
    assert len(set(identities))==1
    suite = tmp_path/'suite'
    monkeypatch.setattr(mechanisms.sys,'argv',['ablate_semantic_mechanisms.py','prepare','--suite',str(suite),
                                             '--design','allocation','--repeats','2'])
    mechanisms.main()
    manifest = arch.read_manifest(suite)
    assert len(manifest['experiments'])==10  # two warmups plus eight branches
    arch.verify_suite(suite,manifest)
    mechanisms.report(suite)
    assert 'exact-300k' in capsys.readouterr().out
    assert not list(suite.glob('*report*'))
