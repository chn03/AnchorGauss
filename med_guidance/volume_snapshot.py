"""Query the existing Gaussian renderer. Never accepts target images or FBP."""
import json
from pathlib import Path
import numpy as np
import torch


@torch.no_grad()
def capture_volume(model, full_grid, expected_shape=(128, 128, 128)):
    if tuple(full_grid.shape) != (1, *expected_shape, 3):
        raise ValueError(f"Expected full query grid [1,{expected_shape},3], got {tuple(full_grid.shape)}")
    rendered = model.grid_sample(full_grid)
    if tuple(rendered.shape) != (1, *expected_shape, 1):
        raise ValueError("Unexpected baseline renderer output shape")
    volume = rendered[0, ..., 0].detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(volume).all():
        raise ValueError("Intermediate reconstruction contains nonfinite values")
    return volume


def save_snapshot(volume, directory, iteration):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "intermediate_volume.npy", volume.cpu().numpy(), allow_pickle=False)
    metadata = dict(source="current_gaussian_reconstruction", iteration=int(iteration),
                    axis_order="zyx", shape=list(volume.shape))
    (directory / "snapshot.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
