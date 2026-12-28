import torch
from med_guidance.gaussian_tracker import GaussianTracker


def test_append_prune_identity_and_stability():
    positions = torch.zeros(3, 3)
    tracker = GaussianTracker(positions, ema_decay=0.5)
    positions[1, 0] = 0.2
    tracker.update(positions, 100, torch.ones_like(positions))
    assert tracker.data["movement_ema"][1].item() > 0
    tracker.append(torch.ones(2, 3), 100)
    tracker.prune(torch.tensor([True, False, True, True, True]))
    assert tracker.data["gaussian_id"].tolist() == [0, 2, 3, 4]
    assert tracker.data["birth_iteration"].tolist() == [0, 0, 100, 100]
    tracker.update(tracker.data["last_position"], 400)
    assert tracker.data["age"].tolist() == [400, 400, 300, 300]
    assert not tracker.data["probation_state"].any()


def test_checkpoint_and_recycled_identity():
    tracker = GaussianTracker(torch.zeros(3, 3))
    tracker.reset_slots(torch.tensor([1]), torch.ones(1, 3), 6000)
    assert tracker.data["gaussian_id"].tolist() == [0, 3, 2]
    assert tracker.data["recycle_count"].tolist() == [0, 1, 0]
    restored = GaussianTracker(torch.zeros(3, 3))
    restored.load_state_dict(tracker.state_dict())
    assert restored.next_id == 4
    assert torch.equal(restored.data["birth_iteration"], tracker.data["birth_iteration"])
