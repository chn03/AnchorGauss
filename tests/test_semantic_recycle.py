import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_reallocator import GaussianReallocator
from med_guidance.coordinate_mapper import sample_volume


def test_semantic_target_needs_both_sources_and_rng_resume():
    cfg = GuidanceConfig(recycle_mode='semantic_structural', target_jitter_voxels=0.)
    allocator = GaussianReallocator(cfg)
    structure, semantic = torch.zeros(8, 8, 8), torch.zeros(8, 8, 8)
    semantic[2:5, 2:5, 2:5] = .8
    assert allocator.sample_targets(10, structure.shape, structure, semantic) is None
    structure[3, 3, 3] = .9
    state = allocator.state_dict()
    points = allocator.sample_targets(10, structure.shape, structure, semantic)
    restored = GaussianReallocator(cfg)
    restored.load_state_dict(state)
    assert torch.equal(points, restored.sample_targets(10, structure.shape, structure, semantic))
    assert (sample_volume(structure, points) > .8).all()
    assert (sample_volume(semantic, points) > .7).all()
