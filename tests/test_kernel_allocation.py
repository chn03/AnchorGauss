import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.budgeted_allocation import propose_transport, apply_proposal, transport
from med_guidance.kernel_allocation import kernel_candidates, rank_candidates, attach_query_demand, tissue_at_targets
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.semantic_reference import reference_identity
from med_guidance.tissue_single import plan_records
from tools.audit_allocation_effects import decompose, continue_projection_training, trainer_helpers
from tools import ablate_semantic_mechanisms as mechanisms
from test_budgeted_allocation import fixture, snapshot_state, assert_state_equal
from test_tissue_single import single_config, records_for
from test_mainline_ablation import differences


def local_fixture(monkeypatch,tmp_path):
    manager,grid,projector,_ = fixture(monkeypatch,tmp_path,allocation_operator='local_kernel')
    from med_guidance.regional_allocation import project_volume
    with torch.no_grad():
        original=manager.model._xyz[0].clone()
        manager.model._xyz[0,0]+=.05
        observed=project_volume(projector,manager.model.grid_sample(grid)[0,...,0]).detach()
        manager.model._xyz[0]=original
    return manager,grid,projector,observed


def test_local_proposal_and_attribution_are_read_only_then_preserve_shape_mass_adam(monkeypatch,tmp_path):
    manager,grid,projector,observed = local_fixture(monkeypatch,tmp_path)
    model = manager.model
    before = snapshot_state(model,manager.tracker)
    gradients = [g['params'][0].grad.clone() if g['params'][0].grad is not None else None for g in model.optimizer.param_groups]
    event,proposal = propose_transport(manager,grid,projector,observed)
    assert proposal is not None
    fields,error = decompose(model,grid,proposal)
    assert error < 1e-7
    assert torch.allclose(fields['combined'],fields['removal_only']+fields['insertion_only']-fields['baseline'],atol=1e-7)
    assert_state_equal(before,model,manager.tracker)
    for previous, group in zip(gradients,model.optimizer.param_groups):
        assert previous is None and group['params'][0].grad is None or torch.equal(previous,group['params'][0].grad)
    result = apply_proposal(manager,grid,projector,observed,event,proposal)
    assert result['moved']==1 and result['reason']=='accepted'
    assert result['actual_projection_mse_after'] < result['projection_mse_before']
    assert ((model.get_xyz-before[0][0])*7).norm(dim=-1).max() <= 1.00001
    for previous,group in zip(before[0],model.optimizer.param_groups):
        if group['name']!='xyz':
            assert torch.equal(previous,group['params'][0])
    current = model.optimizer.state_dict()
    for index,state in before[1]['state'].items():
        for key,value in state.items():
            assert torch.equal(current['state'][index][key],value)
    assert len(model.get_xyz)==len(manager.tracker)==6


def test_local_actual_renderer_rejection_restores_everything(monkeypatch,tmp_path):
    manager,grid,projector,observed = local_fixture(monkeypatch,tmp_path)
    before = snapshot_state(manager.model,manager.tracker)
    event,proposal = propose_transport(manager,grid,projector,observed)
    render=manager.model.grid_sample
    manager.model.grid_sample=lambda g:render(g)*0+100
    assert apply_proposal(manager,grid,projector,observed,event,proposal)['reason']=='actual_projection_check_rejected'
    assert_state_equal(before,manager.model,manager.tracker)


def test_kernel_gradient_uses_actual_forward_and_does_not_fabricate_demand(monkeypatch,tmp_path):
    manager,grid,projector,observed = fixture(monkeypatch,tmp_path,allocation_operator='local_kernel')
    from med_guidance.regional_allocation import project_volume
    measured=project_volume(projector,manager.model.grid_sample(grid)[0,...,0]).detach()
    assert not len(kernel_candidates(manager,grid,projector,measured)['slots'])
    assert transport(manager,grid,projector,measured)['reason']=='no_positive_kernel_demand'
    # Reversing a small residual reverses first-order spatial demand.
    candidates=kernel_candidates(manager,grid,projector,observed)
    mirror=kernel_candidates(manager,grid,projector,2*measured-observed)
    origin=manager.model.get_xyz[candidates['slots']].detach()
    assert torch.allclose(candidates['xyz']-origin,-(mirror['xyz']-origin),atol=1e-6)


def test_semantics_rerank_without_changing_targets_and_keep_two_channels():
    config=GuidanceConfig(regional_semantic_pool_factor=2.,regional_semantic_fraction=1.,regional_semantic_weight=2.)
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,1.]])
    candidates=dict(xyz=xyz,scores=torch.tensor([4.,3.,2.9,2.8]))
    tissue=torch.zeros(2,8,8,8)
    tissue[0,0,7,0]=.9
    tissue[1,7,7,7]=.8
    selected,stats=rank_candidates(candidates,2,config,tissue)
    assert set(selected.tolist())=={2,3}
    assert stats['selected_tissue_counts']==dict(bone=1,soft_tissue=1,unknown=0)
    assert rank_candidates(candidates,2,config,torch.zeros_like(tissue))[0].tolist()==[0,1]
    capped, stats = rank_candidates(candidates,2,config,tissue,replacement_limit=1)
    assert stats['semantic_replacements']==1 and len(capped)==2
    tissue[1,0,7,0]=1
    with pytest.raises(ValueError,match='Conflicting'):
        tissue_at_targets(tissue,xyz)


def test_queries_follow_physical_demand_and_share_positions_across_slices():
    config=replace(single_config(),tissue_patch_selection='kernel_demand',tissue_patch_max_cells=1)
    records=records_for(config)[6:9]
    from med_guidance.tissue_patches import describe_cells
    eligible=[c for c in describe_cells(records[1],config) if c['foreground_fraction']>=config.tissue_patch_min_foreground]
    target=eligible[-1]
    y0,x0,y1,x1=target['bounds_yx']
    depth,h,w=records[1]['metadata']['volume_shape']
    xyz=torch.tensor([[records[1]['metadata']['slice_index']/(depth-1),(y0+y1)/2/h,(x0+x1)/2/w]])
    attach_query_demand(records,dict(xyz=xyz,scores=torch.tensor([3.])),config)
    planned=plan_records(records,config)
    assert all(r['metadata']['planned_cell_ids']==[target['cell_id']] for r in planned)
    missing=records_for(config)[6:9]
    with pytest.raises(ValueError,match='requires observed-projection'):
        plan_records(missing,config)


def test_short_continuation_uses_only_observed_projections_and_preserves_count(monkeypatch,tmp_path):
    manager,grid,projector,observed=fixture(monkeypatch,tmp_path)
    cfg=dict(manager.training_config,low_reso_stage=0,transition_iters=0,max_iter=8000,tv_weight=0.,clip_grad_norm=1.)
    before=manager.model.get_xyz.detach().clone()
    continue_projection_training(manager.model,cfg,5000,2,grid,projector,observed,[grid],projector,[observed],trainer_helpers())
    assert len(manager.model.get_xyz)==6
    assert not torch.equal(before,manager.model.get_xyz)


def test_kernel_suite_has_identical_counts_schedule_and_shared_demand_prior():
    base=yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    configs=mechanisms.make_configs(base,design='kernel_allocation')
    identities=[]
    for name in mechanisms.KERNEL_MODES:
        config=GuidanceConfig.from_dict(configs[name]['med_guidance'])
        assert config.full_budget_enabled and config.full_budget_start_step==3000
        assert config.tissue_patch_selection=='kernel_demand'
        assert config.regularization_mode=='none'
        identities.append(reference_identity(SimpleNamespace(config=config,training_config={},iteration=5000)))
    assert len(set(identities))==1
    assert differences(configs['K3_local_med'],configs['K2_local_physical'])=={'med_guidance.allocation_mode'}
    assert differences(configs['K1_legacy_move'],configs['K2_local_physical'])=={'med_guidance.allocation_operator'}
    wide=replace(config,tissue_patch_selection='tail_diverse')
    assert reference_identity(SimpleNamespace(config=wide,training_config={},iteration=5000))!=identities[0]


def test_kernel_suite_prepare_and_cli_report(tmp_path,monkeypatch,capsys):
    from tools import ablate_architecture as arch
    suite=tmp_path/'suite'
    monkeypatch.setattr(mechanisms.sys,'argv',['ablate_semantic_mechanisms.py','prepare',
        '--suite',str(suite),'--design','kernel_allocation','--repeats','2'])
    mechanisms.main()
    manifest=arch.read_manifest(suite)
    assert len(manifest['experiments'])==12
    arch.verify_suite(suite,manifest)
    mechanisms.report(suite)
    assert 'actual projector gradients' in capsys.readouterr().out


def test_saved_prior_does_not_depend_on_the_new_operator_default():
    base=yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    configs=mechanisms.make_configs(base,design='allocation')
    cfg=GuidanceConfig.from_dict(configs['V1_physical_move']['med_guidance'])
    manager=lambda c:SimpleNamespace(config=c,training_config={},iteration=5000)
    assert reference_identity(manager(cfg))==reference_identity(manager(replace(cfg,allocation_operator='local_kernel')))


def test_audit_end_to_end_with_cpu_renderer_and_projection_backend(monkeypatch,tmp_path):
    """Exercise load/restore, all four fields, continuation and JSON; no real CUDA claim."""
    import hashlib
    import json
    import sys
    from tools import audit_allocation_effects as audit
    from med_guidance.checkpoint import capture_rng
    from test_regional_allocation import analytic_renderer
    manager,grid,projector,observed=local_fixture(monkeypatch,tmp_path/'fixture')
    cls=type(manager.model)
    cfg=copy.deepcopy(manager.training_config)
    cfg.update(img_path='unused.npz',img_size=[8]*3,proj_size=[8]*2,
        train_angle_protocol='configured_start',low_reso_supervision_mode='average_pool',
        low_reso_geometry_mode='full_reference',tv_weight=0.,max_iter=8000)
    checkpoint=tmp_path/'fork.pth'
    torch.save(dict(iteration=5000,model_args=manager.model.capture(),
        med_guidance=manager.state_dict(),rng_state=capture_rng()),checkpoint)
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(audit,'resolve_fork',lambda suite,repeat:(checkpoint,cfg,digest))
    # Identity projector's layout is [1,y,x,z], so invert it for the dataset.
    volume=observed[0].permute(2,0,1)[...,None]
    monkeypatch.setitem(sys.modules,'data',SimpleNamespace(ImageDataset_3D=lambda *a:[(grid[0],volume)]))
    def model_factory():
        result=cls()
        analytic_renderer(result)
        return result
    monkeypatch.setitem(sys.modules,'models.gaussian_model',SimpleNamespace(GaussianModel=model_factory))
    import projection_protocol
    monkeypatch.setattr(projection_protocol,'make_conebeam_projector',lambda *a,**kw:projector)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:False)
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self,*a,**kw:self)
    original_load=torch.load
    monkeypatch.setattr(torch,'load',lambda p,**kw:original_load(p,map_location='cpu',weights_only=False))
    output=tmp_path/'audit.json'
    result=audit.run(SimpleNamespace(suite=tmp_path,repeat=1,steps=1,cpu_threads=1,
        modes=['physical'],operators=['legacy_reset','local_kernel'],output=output))
    assert len(result['arms'])==2
    assert set(result['arms'][1]['immediate'])=={'baseline','removal_only','insertion_only','combined'}
    assert result['arms'][1]['acceptance']['count_before']==result['arms'][1]['acceptance']['count_after']==6
    assert json.loads(output.read_text())['checkpoint_sha256']==digest
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest


def test_warmup_reuse_allows_only_exact_observation_binding_trainer_change(monkeypatch,tmp_path):
    import hashlib
    from tools import ablate_architecture as arch
    text=(mechanisms.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    hook='        guidance_manager.bind_query_observations(grid, ct_projector, projs)\n'
    old_hash=hashlib.sha256(text.replace(hook,'').encode()).hexdigest()
    old=dict(kind='semantic_mechanisms',datasets=[],fork_step=5000,
             source_sha256={'train_ct_recon.py':old_hash},experiments=[])
    new=dict(old,repeats=0,source_sha256={'train_ct_recon.py':arch.digest(mechanisms.ROOT/'train_ct_recon.py')})
    monkeypatch.setattr(arch,'read_manifest',lambda path:old)
    mechanisms.reuse_warmups(tmp_path,new,tmp_path/'old')
    old['source_sha256']['train_ct_recon.py']='0'*64
    with pytest.raises(ValueError,match='Physical warmup source differs'):
        mechanisms.reuse_warmups(tmp_path,new,tmp_path/'old')
