import copy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import yaml

from med_guidance.guidance_config import GuidanceConfig
from med_guidance.semantic_volume import build_semantic_volume
from med_guidance.semantic_regularizer import (weighted_tv, make_weights,
    calibrate_coefficient, SemanticRegularizer)
from tools import ablate_semantic_mechanisms as mechanisms
from tools import ablate_architecture as arch


def config(**values):
    return GuidanceConfig(semantic_axis_mode='axial_context', semantic_context_radius=2,
        semantic_allowed_structures=('kidney',), semantic_min_adjacent_support=2,
        semantic_fusion='axial_consensus_support', slice_stride=4, **values)


def roi_slice(z, boxes):
    return dict(status='ok', metadata=dict(axis='axial',slice_index=z,volume_shape=[16]*3,
        original_slice_shape=[16,16],model_input_shape=[16,16],
        transform=dict(crop_box=[0,0,16,16],resized_shape=[16,16],padding=[0]*4)),
        rois=[dict(structure_name='kidney',confidence=.8,bbox_2d=box,importance=.2) for box in boxes])


def test_consensus_preserves_two_instances_and_rejects_spatial_jump():
    left,right=[250,100,750,400],[250,600,750,900]
    support,_=build_semantic_volume([roi_slice(4,[left,right]),roi_slice(8,[left,right])],(16,)*3,config())
    assert support[6,8,3]>0 and support[6,8,12]>0
    assert support[6,8,8]==0 and support[:4].count_nonzero()==0
    # Same label alone is insufficient: separate kidneys cannot be connected.
    bad,_=build_semantic_volume([roi_slice(4,[left]),roi_slice(8,[right])],(16,)*3,config())
    assert bad.count_nonzero()==0
    # A failed or empty sampled center must interrupt interpolation.
    gap,_=build_semantic_volume([roi_slice(4,[left]),roi_slice(8,[]),roi_slice(12,[left])],(16,)*3,config())
    assert gap.count_nonzero()==0


def reference():
    z,y,x=torch.meshgrid(*[torch.linspace(0,1,16)]*3,indexing='ij')
    return .2*z + .1*y + .4*(x>.4).float() + .1*(y>.7).float()


def test_regularizer_uniform_equivalence_mean_budget_and_real_edges():
    ref=reference()
    support=torch.zeros_like(ref)
    support[3:13,3:13,3:10]=1
    uniform=make_weights(ref,support,config(regularization_mode='uniform'))
    assert weighted_tv(ref,uniform)==weighted_tv(ref)
    weights=make_weights(ref,support,config(regularization_mode='semantic'))
    assert all(float(w.min())>0 and float(w.mean())==pytest.approx(1.,abs=1e-6) for w in weights)
    assert not torch.equal(weights[2],uniform[2])
    # A box alone in a constant image creates NO spurious organ edge.
    flat=make_weights(torch.ones_like(ref),support,config(regularization_mode='semantic'))
    assert all(torch.equal(w,torch.ones_like(w)) for w in flat)
    shuffled=make_weights(ref,support,config(regularization_mode='shuffled'))
    assert any(not torch.equal(a,b) for a,b in zip(weights,shuffled))


def test_calibration_is_data_only_and_differentiable_checkpoint_roundtrip():
    ref=reference()
    projector=SimpleNamespace(forward_project=lambda value:value)
    from med_guidance.regional_allocation import project_volume
    observed=project_volume(projector,ref+.1)
    coefficient,evidence=calibrate_coefficient(ref,projector,observed,.1)
    assert coefficient*evidence['uniform_tv_gradient_norm']/evidence['data_gradient_norm']==pytest.approx(.1)
    c=config(regularization_mode='semantic',regularization_ramp_iters=0)
    reg=SemanticRegularizer(c)
    events=[]
    logger=SimpleNamespace(event=events.append)
    current=ref.clone().requires_grad_(True)
    frozen=ref.clone().requires_grad_(True)
    support=torch.ones_like(ref)
    loss=reg.loss(current,frozen,support,projector,observed,5000,logger)
    loss.backward()
    assert current.grad is not None and current.grad.abs().sum()>0 and frozen.grad is None
    assert reg.coefficient==pytest.approx(coefficient)
    restored=SemanticRegularizer(c)
    restored.load_state_dict(copy.deepcopy(reg.state_dict()))
    actual=restored.loss(current,None,None,projector,observed,5000,logger)
    assert torch.equal(actual,loss) and len(events)==1


def test_mechanism_suite_only_changes_controlled_mechanisms(tmp_path,monkeypatch,capsys):
    root=Path(__file__).resolve().parents[1]
    base=yaml.safe_load((root/'configs/abdomen_6.yaml').read_text())
    cfgs=mechanisms.make_configs(base)
    from test_mainline_ablation import differences
    assert cfgs['W_physical']['max_iter']==8000 and cfgs['W_physical']['stop_after_step']==5000
    assert cfgs['T0_observe']==cfgs['T7_observe_repeat']
    for name in ('T1_uniform_tv','T2_structure_tv','T3_semantic_tv','T4_shuffled_tv'):
        assert differences(cfgs[name],cfgs['T0_observe'])=={'med_guidance.regularization_mode'}
    for name in ('T5_semantic_birth','T6_shuffled_birth'):
        assert differences(cfgs[name],cfgs['T0_observe'])=={'med_guidance.regional_semantic_mode'}
    suite=tmp_path/'suite'
    monkeypatch.setattr(mechanisms.sys,'argv',['ablate_semantic_mechanisms.py','prepare','--suite',str(suite)])
    mechanisms.main()
    manifest=arch.read_manifest(suite)
    assert len(manifest['experiments'])==18
    arch.verify_suite(suite,manifest)
    result=mechanisms.report(suite)
    assert len(result['runs'])==18 and result['comparisons']==[]
    assert not list(suite.glob('*report*'))


def test_common_checkpoint_binding_and_launch_integrity(tmp_path):
    checkpoint=tmp_path/'warmup/checkpoints/last_model.pth'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'checkpoint fixture')
    manifest=dict(repeats=1,fork_step=5000,experiments=[
        dict(id='warmup',condition='W_physical',repeat=1,seed=2027),
        dict(id='branch',condition='T3_semantic_tv',repeat=1,seed=2027,config='config.yaml')])
    receipt=tmp_path/'runs/warmup_s2027/attempt_001/result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt,dict(status='complete',run_directory='warmup'))
    mechanisms.bind_checkpoints(tmp_path,manifest)
    exp=manifest['experiments'][1]
    args=SimpleNamespace(original_root=None,wandb_project='test',wandb_entity='')
    _,command=arch.training_command(args,tmp_path,exp,tmp_path/'attempt','0')
    assert command[command.index('--fork-step')+1]=='5000'
    assert command[command.index('--resume-sha256')+1]==arch.digest(checkpoint)
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint changed'):
        arch.training_command(args,tmp_path,exp,tmp_path/'attempt','0')
