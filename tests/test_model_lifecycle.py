import math
import torch
from model_harness import load_model_class, make_model, populate_adam, training_config
from med_guidance.guidance_manager import GuidanceManager


def test_real_clone_split_prune_align_tracker_adam_and_cap(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    populate_adam(model)
    with torch.no_grad():
        model._scaling[3:] = math.log(.1)
    manager = GuidanceManager(model, training_config(phase=9), tmp_path)
    manager.iteration = 6000
    manager.tracker.data['confidence_initialized'].fill_(True)
    manager.tracker.data['confidence_score'].fill_(1.)
    manager.tracker.data['allocation_priority'][3:] = 1
    model._xyz.grad = torch.ones_like(model._xyz)
    with torch.no_grad():
        model.densify_and_prune(1e-5, .0001, 2)
    assert len(model.get_xyz) == 8
    assert len(manager.tracker) == 8
    assert manager.tracker.data['birth_iteration'].tolist().count(6000) == 4
    assert len(set(manager.tracker.data['gaussian_id'].tolist())) == 8
    for group in model.optimizer.param_groups:
        param = group['params'][0]
        assert model.optimizer.state[param]['exp_avg'].shape == param.shape


def test_split_never_temporarily_exceeds_cap_and_children_on_probation(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch), n=6)
    with torch.no_grad():
        model._scaling.fill_(math.log(.1))
    manager = GuidanceManager(model, training_config(phase=3), tmp_path)
    manager.iteration = 6000
    counts = []
    old_append = manager.on_append
    def append(positions):
        counts.append(len(model.get_xyz))
        old_append(positions)
    manager.on_append = append
    with torch.no_grad():
        model.densify_and_split(torch.ones(6, 1), 1e-5, 2)
    assert max(counts) <= 8
    assert len(model.get_xyz) == len(manager.tracker) == 8
    assert (manager.tracker.data['birth_iteration'] == 6000).sum() == 4
    allowed = manager.gate.filter(torch.ones(8, dtype=torch.bool), 6100)
    assert not allowed.any()  # no remaining budget, independently of probation
