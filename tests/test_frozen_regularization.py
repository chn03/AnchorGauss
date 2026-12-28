import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from med_guidance.frozen_volume_regularizer import (MODES, extract_features, normalize_reference,
    make_frozen_weights, prepare_bundle, save_bundle, file_digest, FrozenVolumeRegularizer,
    validate_fixed_config, assert_fixed_count)
from med_guidance.regional_allocation import project_volume
from med_guidance.semantic_regularizer import weighted_tv
from tools import ablate_frozen_regularization as experiment
from tools import ablate_architecture as arch
from test_mainline_ablation import differences

ROOT = Path(__file__).resolve().parents[1]


def phantom():
    z, y, x = np.mgrid[:24, :24, :24].astype(np.float32)
    body = ((z-12)**2+(y-12)**2+(x-12)**2 < 100)
    return (body*(.2+.25*(x >= 12)+.03*z/24)).astype(np.float32)


@pytest.fixture(scope='module')
def features():
    return extract_features(phantom(), np.ones((24,)*3, dtype=np.float32))[0]


def test_float_volume_not_display_pixels_and_common_unclipped_normalization(features):
    reference = phantom()
    normalized, meta = normalize_reference(reference)
    assert np.allclose(normalized*meta['scale']+meta['lower'], reference)
    shifted, _ = normalize_reference(3*reference+7)
    assert np.allclose(shifted, normalized, atol=3e-6)
    with pytest.raises(ValueError, match='floating-point 3D'):
        normalize_reference((reference*255).astype(np.uint8))
    with pytest.raises(ValueError, match='floating-point 3D'):
        normalize_reference(reference[0])
    reference[5, 5, 5] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        normalize_reference(reference)
    assert features['foreground'][12,12,12] == 1
    assert features['allocation_priority'].min() >= .1


def test_face_weights_preserve_dark_and_unknown_regions(features):
    weights = {mode:make_frozen_weights(features,mode) for mode in MODES[1:]}
    for mode in weights:
        for axis,w in enumerate(weights[mode]):
            shape = list(phantom().shape)
            shape[axis] -= 1
            assert list(w.shape) == shape
            assert w.min() > 0 and torch.isfinite(w).all()
            assert float(w.mean()) == pytest.approx(1., abs=1e-6)
    assert all(torch.equal(w, torch.ones_like(w)) for w in weights['uniform'])
    assert any((w-1).abs().max() > .01 for w in weights['intensity'])
    assert any((w-1).abs().max() > .001 for w in weights['structure'])
    # With no physical demand, the joint protection becomes uniform TV.
    zero_demand = dict(features, demand=torch.zeros_like(features['demand']))
    assert all(torch.equal(w,torch.ones_like(w)) for w in make_frozen_weights(zero_demand,'structure_demand'))


def test_multiscale_direction_and_isolated_response():
    plane = np.zeros((32,)*3, dtype=np.float32)
    plane[:, :, 16:] = .6
    plane[:, :, :16] = .2
    plane[7, 7, 6] = .9
    feature,_ = extract_features(plane, np.ones_like(plane))
    normal = feature['structure_normal'][12:20,12:20,15:17]
    assert normal[...,2].abs().mean() > .95
    confidence = feature['structure_confidence']
    assert confidence[12:20,12:20,15:17].mean() > confidence[7,7,6]
    weights = make_frozen_weights(feature,'structure')
    assert weights[2][16,16,15] < weights[0][16,16,15]


def build_bundle(tmp_path):
    reference = torch.from_numpy(phantom())
    projector = SimpleNamespace(forward_project=lambda value:value.sum(1, keepdim=True))
    observed = project_volume(projector, reference)*.95
    checkpoint = tmp_path/'fork.pth'
    checkpoint.write_bytes(b'trusted common checkpoint fixture')
    bundle = prepare_bundle(reference, projector, observed, checkpoint, 5000, 300000, .1)
    path = tmp_path/'prior.pt'
    save_bundle(path,bundle)
    return reference, projector, observed, checkpoint, path, bundle


def test_equal_initial_gradient_budget_loss_and_prior_hash(tmp_path):
    reference, projector, observed, checkpoint, path, bundle = build_bundle(tmp_path)
    data_query = reference.clone().requires_grad_(True)
    data_gradient, = torch.autograd.grad((project_volume(projector,data_query)-observed).square().mean(),data_query)
    for mode in MODES:
        reg = FrozenVolumeRegularizer(path, file_digest(path), file_digest(checkpoint),300000,mode,5000,ramp=0)
        current = reference.clone().requires_grad_(True)
        loss = reg.loss(current,5000)
        if mode == 'none':
            assert loss == 0
            continue
        gradient, = torch.autograd.grad(loss,current)
        assert float(gradient.norm()/data_gradient.norm()) == pytest.approx(.1, rel=2e-5)
        assert all(not w.requires_grad for w in reg.weights)
        assert not reg.loss(current,4999).requires_grad
        assert reg.evidence['normalization'] == bundle['metadata']['normalization']
    with pytest.raises(ValueError,match='do not match'):
        FrozenVolumeRegularizer(path,file_digest(path),'wrong-fork',300000,'uniform',5000)
    with pytest.raises(ValueError,match='do not match'):
        FrozenVolumeRegularizer(path,file_digest(path),file_digest(checkpoint),30000,'uniform',5000)
    with pytest.raises(FileExistsError):
        save_bundle(path,bundle)
    expected = file_digest(path)
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='changed'):
        FrozenVolumeRegularizer(path,expected,file_digest(checkpoint),300000,'uniform',5000)


def test_configs_only_regularizer_differs_and_exact_budget_guard():
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text())
    configs = experiment.make_configs(base)
    control = configs['N0_3dgr_fixed']
    for name, mode in experiment.ARMS.items():
        expected = set() if mode=='none' else {'frozen_regularization_mode'}
        assert differences(configs[name],control) == expected
        assert validate_fixed_config(configs[name]) == 300000
        assert not configs[name]['med_guidance']['enabled']
    assert configs['W_physical']['max_iter'] == control['max_iter'] == 8000
    assert configs['W_physical']['stop_after_step'] == 5000
    assert configs['W_physical']['export_frozen_volume_prior']
    for override in ({'num_gaussian':50000},{'do_density_control':True},{'tv_weight':.1},
                     {'fixed_gaussian_count':3000000,'max_gaussians':3000000,'num_gaussian':3000000}):
        with pytest.raises(ValueError):
            validate_fixed_config(dict(control,**override))
    model = SimpleNamespace(**{k:torch.zeros(13,1) for k in ('_xyz','_intensity','_scaling','_rotation')})
    assert_fixed_count(model,13)
    model._xyz = torch.zeros(14,3)
    with pytest.raises(RuntimeError,match='violated'):
        assert_fixed_count(model,13)


def test_original_fbp_initializer_supplies_distinct_positive_rows(monkeypatch):
    from model_harness import load_model_class
    model_class = load_model_class(monkeypatch)
    # Exercise the real initializer on a small 3D lattice; only CUDA allocation
    # is redirected. No renderer or projection is emulated by this check.
    for name in ('zeros', 'ones', 'tensor'):
        original = getattr(torch,name)
        def cpu_allocation(*args, _original=original, **kwargs):
            if kwargs.get('device') == 'cuda':
                kwargs['device'] = 'cpu'
            return _original(*args,**kwargs)
        monkeypatch.setattr(torch,name,cpu_allocation)
    monkeypatch.setattr(torch.Tensor,'cuda',lambda value,*args,**kwargs:value)
    volume = torch.from_numpy(phantom())[None,...,None].clone()
    model = model_class()
    model.create_from_fbp(volume, num_samples=3000, ini_intensity=.25, ini_sigma=.15)
    assert_fixed_count(model,3000)
    assert len(torch.unique(model.get_xyz,dim=0)) == 3000
    assert (model.get_intensity > 0).all() and torch.isfinite(model.get_scaling).all()


def test_bundle_pinning_and_launch_integrity(tmp_path):
    _,_,_,checkpoint,path,bundle = build_bundle(tmp_path)
    directory = tmp_path/'warmup'
    ckptdir = directory/'checkpoints'
    ckptdir.mkdir(parents=True)
    (ckptdir/'last_model.pth').write_bytes(checkpoint.read_bytes())
    (ckptdir/'frozen_volume_prior.pt').write_bytes(path.read_bytes())
    manifest = dict(repeats=1,fork_step=5000,gaussian_count=300000,experiments=[
        dict(id='warmup',condition='W_physical',repeat=1,seed=2027),
        dict(id='branch',condition='N1_uniform_tv',repeat=1,seed=2027,config='config.yaml')])
    receipt = tmp_path/'runs/warmup_s2027/attempt_001/result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt,dict(status='complete',run_directory='warmup'))
    experiment.bind_priors(tmp_path,manifest)
    exp = manifest['experiments'][1]
    args = SimpleNamespace(original_root=None,wandb_project='test',wandb_entity='')
    _,command = arch.training_command(args,tmp_path,exp,tmp_path/'attempt','0')
    assert command[command.index('--frozen-volume-prior-sha256')+1] == file_digest(path)
    (ckptdir/'frozen_volume_prior.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='frozen volume prior changed'):
        arch.training_command(args,tmp_path,exp,tmp_path/'attempt','0')


def test_prepare_report_and_dry_run_do_not_generate_images_or_reports(tmp_path,monkeypatch,capsys):
    suite = tmp_path/'suite'
    monkeypatch.setattr(experiment.sys,'argv',['ablate_frozen_regularization.py','prepare','--suite',str(suite)])
    experiment.main()
    manifest = arch.read_manifest(suite)
    assert len(manifest['experiments']) == 12
    arch.verify_suite(suite,manifest)
    result = experiment.report(suite)
    assert len(result['runs']) == 12 and result['comparisons'] == []
    monkeypatch.setattr(experiment.sys,'argv',['ablate_frozen_regularization.py','run','--suite',str(suite),'--dry-run'])
    experiment.main()
    assert not list(suite.glob('*report*')) and not list(suite.rglob('*.png'))
    assert not (suite/'runs').exists()
