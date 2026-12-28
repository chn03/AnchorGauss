import torch
from model_harness import load_model_class, make_model, populate_adam
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.gaussian_reallocator import GaussianReallocator


def low_utility(tracker):
    d = tracker.data
    d['confidence_initialized'].fill_(True)
    d['confidence_score'].fill_(.1)
    d['allocation_priority'].zero_()
    d['uncertain_since'].fill_(6000)
    d['uncertain_windows'].fill_(4)


def test_random_recycle_preserves_count_and_resets_only_selected_adam_rows(monkeypatch):
    model = make_model(load_model_class(monkeypatch), n=200)
    populate_adam(model)
    tracker = GaussianTracker(model.get_xyz)
    low_utility(tracker)
    reallocator = GaussianReallocator(GuidanceConfig(recycle_mode='random', phase=10))
    old_params = {g['name']: g['params'][0] for g in model.optimizer.param_groups}
    old_momenta = {g['name']: model.optimizer.state[g['params'][0]]['exp_avg'].clone() for g in model.optimizer.param_groups}
    old_step = model.optimizer.state[model._xyz]['step'].clone()
    event = reallocator.recycle(model, tracker, 6500, torch.ones(9, 9, 9))
    assert event['actual_recycled_count'] == 2
    assert len(model.get_xyz) == len(tracker) == 200
    assert tracker.data['birth_iteration'][:2].tolist() == [6500, 6500]
    for group in model.optimizer.param_groups:
        name, param = group['name'], group['params'][0]
        assert param is old_params[name]
        state = model.optimizer.state[param]
        assert not state['exp_avg'][:2].any() and not state['exp_avg_sq'][:2].any()
        assert torch.equal(state['exp_avg'][2:], old_momenta[name][2:])
        assert torch.equal(state['step'], old_step)
    assert torch.allclose(model.get_scaling[:2], torch.full((2, 3), .01))
    assert torch.equal(model._rotation[:2], torch.tensor([[1.,0,0,0]]*2))
    assert not torch.equal(model.get_xyz[:2], torch.full((2, 3), .5))


def test_patience_cooldown_age_count_and_stop():
    cfg = GuidanceConfig(phase=10, recycle_mode='random', recycle_ratio=.05)
    tracker = GaussianTracker(torch.zeros(100, 3))
    low_utility(tracker)
    reallocator = GaussianReallocator(cfg)
    assert not len(reallocator.select_slots(tracker, 6299)[0])
    tracker.data['last_recycle_iteration'].fill_(6400)
    assert not len(reallocator.select_slots(tracker, 6500)[0])
    tracker.data['last_recycle_iteration'].fill_(-1)
    tracker.data['birth_iteration'].fill_(6400)
    assert not len(reallocator.select_slots(tracker, 6500)[0])
    tracker.data['birth_iteration'].zero_()
    tracker.data['recycle_count'].fill_(cfg.max_recycle_count)
    assert not len(reallocator.select_slots(tracker, 6500)[0])
    assert reallocator.due(6500) and reallocator.due(7000)
    assert not reallocator.due(6600) and not reallocator.due(13500)
