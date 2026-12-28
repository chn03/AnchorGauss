import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_reallocator import GaussianReallocator
from med_guidance.coordinate_mapper import sample_volume


def test_structural_sampling_requires_evidence_and_stays_on_supported_voxels():
    cfg = GuidanceConfig(phase=11, recycle_mode='structural')
    reallocator = GaussianReallocator(cfg)
    support = torch.zeros(7, 9, 11)
    assert reallocator.sample_targets(20, support.shape, support) is None
    support[2:5, 3:6, 4:7] = 1
    positions = reallocator.sample_targets(20, support.shape, support)
    assert (sample_volume(support, positions) >= cfg.target_min_structure).all()
    assert ((positions >= 0) & (positions <= 1)).all()
