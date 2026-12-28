import json
import numpy as np
import torch
from med_guidance.volume_snapshot import capture_volume, save_snapshot


def test_snapshot_uses_current_model_no_grad_and_saves_128_cube(tmp_path):
    class QuerySpy:
        def grid_sample(self, grid):
            assert not torch.is_grad_enabled()
            return grid[..., :1] + 0.25
    axes = [torch.linspace(0, 1, 128)] * 3
    grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)[None]
    volume = capture_volume(QuerySpy(), grid)
    save_snapshot(volume, tmp_path, 6000)
    assert volume.shape == (128, 128, 128)
    assert volume[0, 0, 0] == 0.25
    assert volume[-1, 0, 0] == 1.25
    assert np.load(tmp_path / 'intermediate_volume.npy').shape == (128, 128, 128)
    assert json.loads((tmp_path / 'snapshot.json').read_text())['source'] == 'current_gaussian_reconstruction'
