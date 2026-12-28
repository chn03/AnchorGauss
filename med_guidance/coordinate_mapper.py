"""Voxel convention: volume[z,y,x]; bbox convention: half-open pixel edges."""
import numpy as np
import torch
import torch.nn.functional as F


def bbox_to_slice(bbox_2d, metadata):
    box = np.asarray(bbox_2d, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any() or (box > 1000).any():
        raise ValueError("bbox must contain four finite coordinates within [0,1000]")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("bbox must have positive area")
    h, w = metadata['model_input_shape']
    transform = metadata['transform']
    top, left, _, _ = transform['padding']
    resized_h, resized_w = transform['resized_shape']
    y0, x0, y1, x1 = transform['crop_box']
    pixels = box * np.array([h, w, h, w]) / 1000.0
    pixels -= np.array([top, left, top, left])
    pixels *= np.array([(y1-y0)/resized_h, (x1-x0)/resized_w] * 2)
    pixels += np.array([y0, x0, y0, x0])
    pixels[[0, 2]] = np.clip(pixels[[0, 2]], y0, y1)
    pixels[[1, 3]] = np.clip(pixels[[1, 3]], x0, x1)
    if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
        raise ValueError("bbox falls entirely inside padding")
    return pixels.tolist()


def slice_points_to_voxels(rows, columns, metadata):
    rows, columns = np.broadcast_arrays(rows, columns)
    fixed = np.full_like(rows, metadata['slice_index'], dtype=float)
    axis = metadata['axis']
    components = {"axial": (fixed, rows, columns), "coronal": (rows, fixed, columns),
                  "sagittal": (rows, columns, fixed)}[axis]
    return np.stack(components, axis=-1)


@torch.no_grad()
def sample_volume(volume, normalized_zyx):
    volume = volume.to(device=normalized_zyx.device, dtype=normalized_zyx.dtype)
    grid = normalized_zyx[:, [2, 1, 0]] * 2 - 1
    samples = F.grid_sample(volume[None, None], grid.reshape(1, 1, 1, -1, 3),
                            mode='bilinear', padding_mode='zeros', align_corners=True).reshape(-1)
    valid = torch.isfinite(normalized_zyx).all(-1) & (normalized_zyx >= 0).all(-1) & (normalized_zyx <= 1).all(-1)
    return torch.where(valid, samples, torch.zeros_like(samples))


def voxel_to_normalized(voxel_zyx, shape):
    denominator = torch.tensor(shape, device=voxel_zyx.device, dtype=voxel_zyx.dtype) - 1
    return voxel_zyx / denominator.clamp_min(1)
