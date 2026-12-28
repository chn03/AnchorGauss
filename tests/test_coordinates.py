import numpy as np
import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.slice_sampler import sample_slices
from med_guidance.coordinate_mapper import bbox_to_slice, slice_points_to_voxels, sample_volume


def test_three_plane_non_cubic_mapping_and_letterbox(tmp_path):
    volume = np.arange(8 * 12 * 16, dtype=np.float32).reshape(8, 12, 16)
    cfg = GuidanceConfig(slice_stride=4, model_input_size=(32, 32))
    records = sample_slices(volume, 'test', 10, cfg, tmp_path)
    for record in records:
        meta = record['metadata']
        h, w = meta['original_slice_shape']
        assert np.allclose(bbox_to_slice([0, 0, 1000, 1000], meta), [0, 0, h, w])
        mapped = slice_points_to_voxels(2., 3., meta).tolist()
        expected = {'axial': [meta['slice_index'], 2, 3], 'coronal': [2, meta['slice_index'], 3],
                    'sagittal': [2, 3, meta['slice_index']]}[meta['axis']]
        assert mapped == expected
        assert meta['view_num'] == 10


def test_crop_padding_inverse():
    meta = dict(model_input_shape=[40, 60], transform=dict(crop_box=[10, 20, 30, 60],
                resized_shape=[20, 40], padding=[10, 10, 10, 10]))
    box = [250, 1000/6, 750, 5000/6]
    assert np.allclose(bbox_to_slice(box, meta), [10, 20, 30, 60])


def test_gaussian_sampling_is_zyx_and_outside_zero():
    z, y, x = torch.meshgrid(torch.arange(3), torch.arange(4), torch.arange(5), indexing='ij')
    volume = (100*z + 10*y + x).float()
    positions = torch.tensor([[0.5, 2/3, 0.75], [1., 1., 1.], [-0.1, 0., 0.]])
    assert torch.allclose(sample_volume(volume, positions), torch.tensor([123., 234., 0.]))


def test_default_128_volume_samples_only_21_slices():
    records = sample_slices(np.zeros((128,128,128), dtype=np.float32), 'jaw', 6, GuidanceConfig())
    assert len(records) == 21
    for axis in ('axial','coronal','sagittal'):
        assert [r['metadata']['slice_index'] for r in records if r['metadata']['axis'] == axis] == [16,32,48,64,80,96,112]


def test_relative_multicontrast_axial_context_keeps_native_pixels(tmp_path):
    z, y, x = np.meshgrid(np.arange(32), np.arange(24), np.arange(20), indexing='ij')
    volume = (z + y*y + 4*x).astype(np.float32)
    cfg = GuidanceConfig(slice_stride=8, semantic_input_mode='relative_multicontrast',
        semantic_axis_mode='axial_context', semantic_context_radius=2)
    records = sample_slices(volume, 'abdomen', 6, cfg, tmp_path)
    assert len(records) == 3 and {r['metadata']['axis'] for r in records} == {'axial'}
    record = records[0]
    assert record['metadata']['context_indices'] == [6,7,8,9,10]
    assert len(record['context_images']) == 5 and record['metadata']['center_context_position'] == 2
    assert record['image'].size == (20,24) and record['metadata']['model_input_shape'] == [24,20]
    pixels = np.asarray(record['image'])
    assert not np.array_equal(pixels[...,0], pixels[...,1])
    assert all((tmp_path/name).is_file() for name in record['metadata']['context_image_files'])
