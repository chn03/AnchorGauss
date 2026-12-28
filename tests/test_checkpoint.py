import torch
from model_harness import load_model_class, make_model, populate_adam, training_config
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.checkpoint import save_training_checkpoint, load_training_checkpoint, restore_rng


def test_full_checkpoint_and_legacy_initialization(monkeypatch, tmp_path):
    cls = load_model_class(monkeypatch)
    model = make_model(cls)
    populate_adam(model)
    config = training_config(phase=12)
    manager = GuidanceManager(model, config, tmp_path)
    manager.iteration = 6400
    manager.tracker.update(model.get_xyz, 6400)
    manager.semantic_volume = torch.rand(8, 8, 8)
    manager.last_semantic_update_iter = 6000
    manager.recycle_history = [dict(iteration=6000, actual_recycled_count=0)]
    path = tmp_path / 'checkpoint.pth'
    save_training_checkpoint(path, model, 6401, config, manager, dict(no_improve_count=3))
    expected_random = torch.rand(4)
    restored_model = make_model(cls)
    args = type('Args', (), dict(percent_dense=.01, position_lr_init=.002, intensity_lr=.05,
        scaling_lr=.005, rotation_lr=.001, position_lr_final=.000002, position_lr_delay_mult=.01,
        position_lr_max_steps=30000))()
    payload = load_training_checkpoint(path, restored_model, args)
    restored = GuidanceManager(restored_model, config, tmp_path / 'resume')
    restored.load_state_dict(payload['med_guidance'], payload['iteration'])
    restore_rng(payload['rng_state'])
    assert torch.equal(torch.rand(4), expected_random)
    assert torch.equal(restored.semantic_volume, manager.semantic_volume)
    assert restored.last_semantic_update_iter == 6000
    assert restored.recycle_history == manager.recycle_history
    assert torch.equal(restored.tracker.data['gaussian_id'], manager.tracker.data['gaussian_id'])
    assert torch.equal(restored_model.get_xyz, model.get_xyz)
    assert payload['training_state']['no_improve_count'] == 3
    restored.load_state_dict(None, resume_iteration=6401)
    assert (restored.tracker.data['birth_iteration'] == 6401).all()
