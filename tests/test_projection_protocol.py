import numpy as np
import torch

from projection_protocol import (configured_midpoint_angles, configured_start_angles,
                                 downsample_initial_volume,
                                 low_resolution_views, resolve_initialization_mode)


def test_configured_midpoint_angles_cover_requested_half_circle():
    angles = configured_midpoint_angles(6, start_deg=0, total_deg=180)
    np.testing.assert_allclose(np.rad2deg(angles), [15, 45, 75, 105, 135, 165],
                               atol=1e-5, rtol=0)


def test_configured_start_angles_begin_at_zero_for_all_supported_view_counts():
    expected = {
        6: [0, 30, 60, 90, 120, 150],
        8: [0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5],
        10: [0, 18, 36, 54, 72, 90, 108, 126, 144, 162],
    }
    for count, degrees in expected.items():
        angles = configured_start_angles(count, start_deg=0, total_deg=180)
        np.testing.assert_allclose(np.rad2deg(angles), degrees, atol=3e-5, rtol=0)


def test_interleaved_views_preserve_original_eight_phase_order():
    image = torch.arange(8 ** 3, dtype=torch.float32).reshape(1, 8, 8, 8, 1)
    grid = image.repeat(1, 1, 1, 1, 3)
    images, grids = low_resolution_views(image, grid, 'interleaved')
    assert len(images) == len(grids) == 8
    expected = [image[:, i::2, j::2, k::2, :]
                for i in range(2) for j in range(2) for k in range(2)]
    assert all(torch.equal(actual, reference)
               for actual, reference in zip(images, expected))


def test_average_pool_uses_one_antialiased_target_on_eight_schedule_slots():
    image = torch.arange(4 ** 3, dtype=torch.float32).reshape(1, 4, 4, 4, 1)
    axis = torch.linspace(0, 1, 4)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).unsqueeze(0)
    images, grids = low_resolution_views(image, grid, 'average_pool')
    assert len(images) == len(grids) == 8
    assert all(item.data_ptr() == images[0].data_ptr() for item in images)
    assert all(item.data_ptr() == grids[0].data_ptr() for item in grids)
    expected = torch.nn.functional.avg_pool3d(
        image.permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1)
    assert torch.equal(images[0], expected)
    torch.testing.assert_close(grids[0][0, :, 0, 0, 0], torch.tensor([1/6, 5/6]))
    assert torch.equal(downsample_initial_volume(image, 'average_pool'), expected)


def test_explicit_initialization_is_independent_of_supervision_and_legacy_is_preserved():
    volume = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4, 1)
    for init_mode in ('interleaved', 'average_pool'):
        initial_volumes = []
        for supervision in ('interleaved', 'average_pool'):
            cfg = dict(initialization_downsample_mode=init_mode,
                       low_reso_supervision_mode=supervision)
            initial_volumes.append(downsample_initial_volume(volume, resolve_initialization_mode(cfg)))
            assert resolve_initialization_mode({'low_reso_supervision_mode': supervision}) == supervision
            assert resolve_initialization_mode(dict(low_reso_supervision_mode=supervision,
                initialization_downsample_mode='follow_supervision')) == supervision
        assert torch.equal(*initial_volumes)
    assert not torch.equal(downsample_initial_volume(volume, 'interleaved'),
                           downsample_initial_volume(volume, 'average_pool'))
