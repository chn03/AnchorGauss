import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.semantic_volume import build_semantic_volume


def result(axis):
    return dict(status='ok', metadata=dict(axis=axis, slice_index=4, volume_shape=[9, 9, 9],
        original_slice_shape=[9, 9], model_input_shape=[9, 9],
        transform=dict(crop_box=[0, 0, 9, 9], resized_shape=[9, 9], padding=[0, 0, 0, 0])),
        rois=[dict(bbox_2d=[0, 0, 1000, 1000], confidence=1., importance=0.25)])


def test_soft_map_multiplane_support_and_importance_separation():
    cfg = GuidanceConfig(semantic_plane_radius=4)
    one, _ = build_semantic_volume([result('axial')], (9, 9, 9), cfg)
    two, _ = build_semantic_volume([result('axial'), result('coronal')], (9, 9, 9), cfg)
    three, importance = build_semantic_volume([result(a) for a in ('axial', 'coronal', 'sagittal')], (9, 9, 9), cfg)
    assert 0 < one[4, 4, 4] < two[4, 4, 4] < three[4, 4, 4] < 1
    assert one[4, 0, 0] < one[4, 4, 4]
    assert torch.allclose(importance, three * 0.25)
    repeated, _ = build_semantic_volume([result('axial')] * 10, (9, 9, 9), cfg)
    assert torch.equal(repeated, one)


def _axial_result(index, name='liver'):
    item = result('axial')
    item['metadata']['slice_index'] = index
    item['metadata']['volume_shape'] = [16,16,16]
    item['metadata']['original_slice_shape'] = [16,16]
    item['metadata']['model_input_shape'] = [16,16]
    item['metadata']['transform'] = dict(crop_box=[0,0,16,16], resized_shape=[16,16], padding=[0,0,0,0])
    item['rois'][0].update(structure_name=name, bbox_2d=[250,250,750,750])
    return item


def test_axial_consensus_rejects_isolated_roi_and_builds_boundary_only():
    cfg = GuidanceConfig(semantic_fusion='axial_consensus_boundary', semantic_axis_mode='axial_context',
        semantic_context_radius=2, semantic_min_adjacent_support=2, semantic_boundary_width=1)
    isolated, _ = build_semantic_volume([_axial_result(4), dict(_axial_result(8), rois=[])], (16,16,16), cfg)
    assert isolated.count_nonzero() == 0
    consensus, importance = build_semantic_volume([_axial_result(4), _axial_result(8)], (16,16,16), cfg)
    assert consensus.count_nonzero() > 0 and torch.equal(consensus, importance)
    assert consensus[6,4,8] > 0 and consensus[6,8,8] == 0
