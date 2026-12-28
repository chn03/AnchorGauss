import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.gaussian_confidence import evaluate_confidence, structural_volume


def test_confidence_uses_three_sources_and_priority_is_separate():
    cfg = GuidanceConfig(confidence_ema_decay=0.)
    pos = torch.full((2, 3), .5)
    tracker = GaussianTracker(pos)
    tracker.data['movement_ema'][1] = 1.
    semantic = torch.ones(3, 3, 3)
    evaluate_confidence(tracker, pos, torch.zeros_like(semantic), semantic, semantic*.1, cfg, 6000)
    assert torch.allclose(tracker.data['confidence_score'], torch.tensor([.65, .2]))
    assert torch.allclose(tracker.data['allocation_priority'], torch.tensor([.02, .02]))
    assert tracker.data['uncertain_since'].tolist() == [-1, 6000]
    evaluate_confidence(tracker, pos, torch.zeros_like(semantic), semantic, semantic, cfg, 6300)
    assert tracker.data['uncertain_windows'].tolist() == [0, 2]
    tracker.data['movement_ema'].zero_()
    evaluate_confidence(tracker, pos, semantic, semantic, semantic, cfg, 6400)
    assert tracker.data['uncertain_since'].tolist() == [-1, -1]


def test_structural_evidence_is_finite_and_zero_for_flat_volume():
    cfg = GuidanceConfig()
    assert not structural_volume(torch.ones(8, 8, 8), cfg).any()
    volume = torch.zeros(8, 8, 8)
    volume[:, :, 4:] = 1
    support = structural_volume(volume, cfg)
    assert support[:, :, 3:5].min() == 1
    assert torch.isfinite(support).all()
