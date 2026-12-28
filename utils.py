import os
import yaml
import math
import numpy as np
import cv2

import torch
from torch.utils.data import DataLoader
from PIL import Image

from data import ImageDataset, ImageDataset_2D, ImageDataset_3D


def get_config(config):
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)

def prepare_sub_folder(output_directory):
    image_directory = os.path.join(output_directory, 'images')
    if not os.path.exists(image_directory):
        print("Creating directory: {}".format(image_directory))
        os.makedirs(image_directory)
    checkpoint_directory = os.path.join(output_directory, 'checkpoints')
    if not os.path.exists(checkpoint_directory):
        print("Creating directory: {}".format(checkpoint_directory))
        os.makedirs(checkpoint_directory)
    return checkpoint_directory, image_directory



def get_data_loader(data, img_path, img_dim, img_slice,
                    train, batch_size, 
                    num_workers=1, 
                    return_data_idx=False):
    
    # Choose dataset based on data name or img_dim shape.
    # If user provided a 3D img_dim (Z,H,W) we prefer the 3D dataset even if '3d' not in data string.
    is_3d_dim = isinstance(img_dim, (list, tuple)) and len(img_dim) == 3
    if data == 'phantom':
        dataset = ImageDataset(img_path, img_dim)
    elif is_3d_dim or ('3d' in str(data).lower()):
        dataset = ImageDataset_3D(img_path, img_dim)
    else:
        dataset = ImageDataset_2D(img_path, img_dim, img_slice)

    loader = DataLoader(dataset=dataset, 
                        batch_size=batch_size, 
                        shuffle=train, 
                        drop_last=train, 
                        num_workers=num_workers)
    return loader


def _normalize_to_u8(x: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x, dtype=np.uint8)
    lo, hi = np.percentile(x[finite], [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(x[finite].min()), float(x[finite].max())
    return np.clip((x - lo) / max(float(hi - lo), eps) * 255.0, 0.0, 255.0).astype(np.uint8)


def _normalize_pair_to_u8(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pair = np.concatenate([np.ravel(gt), np.ravel(pred)]).astype(np.float32)
    finite = np.isfinite(pair)
    if not finite.any():
        return np.zeros_like(pred, dtype=np.uint8), np.zeros_like(gt, dtype=np.uint8)
    lo, hi = np.percentile(pair[finite], [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(pair[finite].min()), float(pair[finite].max())
    denom = max(float(hi - lo), 1.0e-8)
    pred_u8 = np.clip((pred - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
    gt_u8 = np.clip((gt - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
    return pred_u8, gt_u8


def _select_two_indices(depth: int) -> list[int]:
    center = int(depth) // 2
    offset = max(1, int(depth) // 6)
    return [max(0, center - offset), min(int(depth) - 1, center + offset)]


def _write_square_panel(tiles: list[np.ndarray], file_name: str, output_size: int = 512) -> None:
    tile_size = output_size // 2
    prepared = []
    for tile in tiles[:4]:
        tile_u8 = _normalize_to_u8(tile)
        prepared.append(cv2.resize(tile_u8, (tile_size, tile_size), interpolation=cv2.INTER_CUBIC))
    while len(prepared) < 4:
        prepared.append(np.zeros((tile_size, tile_size), dtype=np.uint8))
    panel = np.concatenate(
        [
            np.concatenate(prepared[:2], axis=1),
            np.concatenate(prepared[2:4], axis=1),
        ],
        axis=0,
    )
    Image.fromarray(panel).save(file_name)


def _resize_sharp_u8(img: np.ndarray, target_size: int = 512, sharpen: bool = True) -> np.ndarray:
    img = np.squeeze(np.asarray(img))
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image tile, got shape {img.shape}")
    interp = cv2.INTER_AREA if (img.shape[0] > target_size or img.shape[1] > target_size) else cv2.INTER_LANCZOS4
    out = cv2.resize(img.astype(np.uint8), (target_size, target_size), interpolation=interp)
    if sharpen:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=0.8)
        out = cv2.addWeighted(out, 1.35, blur, -0.35, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _crop_projection_foreground_pair(
    pred_tile: np.ndarray,
    gt_tile: np.ndarray,
    pad_ratio: float = 0.08,
    threshold: int = 4,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    pred_tile = np.squeeze(np.asarray(pred_tile))
    gt_tile = np.squeeze(np.asarray(gt_tile))
    if pred_tile.shape != gt_tile.shape or pred_tile.ndim != 2:
        raise ValueError(f"Expected same-shape 2D projection tiles, got {pred_tile.shape} and {gt_tile.shape}")
    # Use GT to define the visual field-of-view. This keeps all methods on the
    # same physical ROI and prevents prediction artifacts from expanding the crop.
    gt_max = float(np.max(gt_tile)) if gt_tile.size else 0.0
    adaptive_threshold = max(int(threshold), int(round(gt_max * 0.03)))
    mask = gt_tile > adaptive_threshold
    if not np.any(mask):
        pred_max = float(np.max(pred_tile)) if pred_tile.size else 0.0
        mask = pred_tile > max(int(threshold), int(round(pred_max * 0.03)))
    if not np.any(mask):
        h, w = gt_tile.shape
        return pred_tile, gt_tile, (0, h, 0, w)
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = gt_tile.shape
    pad_y = max(2, int(round((y1 - y0) * float(pad_ratio))))
    pad_x = max(2, int(round((x1 - x0) * float(pad_ratio))))
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)
    return pred_tile[y0:y1, x0:x1], gt_tile[y0:y1, x0:x1], (y0, y1, x0, x1)


def _normalize01_np(x: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x_min = float(np.nanmin(x)) if x.size else 0.0
    x_max = float(np.nanmax(x)) if x.size else 0.0
    if not np.isfinite(x_min) or not np.isfinite(x_max) or (x_max - x_min) < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x_min) / (x_max - x_min + eps)).astype(np.float32)


def _select_axis_indices(length: int, count: int) -> list[int]:
    length = int(length)
    count = max(1, int(count))
    if length <= 1:
        return [0] * count
    if count == 1:
        return [length // 2]
    return [int(round(v)) for v in np.linspace(0.18 * (length - 1), 0.82 * (length - 1), num=count)]


def _volume_axis_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        return volume[index, :, :]
    if axis == 1:
        return volume[:, index, :]
    if axis == 2:
        return volume[:, :, index]
    raise ValueError(f"Unsupported axis: {axis}")


def make_reconstruction_xyz_gt_pred_panel(pred_volume, gt_volume, count: int, tile_size: int = 512) -> np.ndarray:
    pred = pred_volume.detach().cpu().numpy() if torch.is_tensor(pred_volume) else np.asarray(pred_volume)
    gt = gt_volume.detach().cpu().numpy() if torch.is_tensor(gt_volume) else np.asarray(gt_volume)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 5 and pred.shape[-1] == 1:
        pred = pred[0, ..., 0]
    if gt.ndim == 5 and gt.shape[-1] == 1:
        gt = gt[0, ..., 0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected same-shape 3D volumes, got {pred.shape} and {gt.shape}")
    pred_u8, gt_u8 = _normalize_pair_to_u8(pred, gt)
    rows = []
    for axis in range(3):
        indices = _select_axis_indices(pred.shape[axis], count)
        rows.append(np.concatenate([_resize_sharp_u8(_volume_axis_slice(gt_u8, axis, idx), tile_size) for idx in indices], axis=1))
        rows.append(np.concatenate([_resize_sharp_u8(_volume_axis_slice(pred_u8, axis, idx), tile_size) for idx in indices], axis=1))
    return np.concatenate(rows, axis=0)


def make_reconstruction_xyz_error_panel(pred_volume, gt_volume, count: int, tile_size: int = 512) -> np.ndarray:
    pred = pred_volume.detach().cpu().numpy() if torch.is_tensor(pred_volume) else np.asarray(pred_volume)
    gt = gt_volume.detach().cpu().numpy() if torch.is_tensor(gt_volume) else np.asarray(gt_volume)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 5 and pred.shape[-1] == 1:
        pred = pred[0, ..., 0]
    if gt.ndim == 5 and gt.shape[-1] == 1:
        gt = gt[0, ..., 0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected same-shape 3D volumes, got {pred.shape} and {gt.shape}")
    err = np.abs(pred - gt)
    rows = []
    for axis in range(3):
        tiles = []
        for idx in _select_axis_indices(err.shape[axis], count):
            heat = cv2.applyColorMap(
                _resize_sharp_u8(_normalize01_np(_volume_axis_slice(err, axis, idx)) * 255.0, tile_size, sharpen=False),
                cv2.COLORMAP_INFERNO,
            )
            tiles.append(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))
        rows.append(np.concatenate(tiles, axis=1))
    return np.concatenate(rows, axis=0)


def make_novel_view_gt_pred_panel(pred_projs, gt_projs, tile_size: int = 512, invert: bool = False) -> np.ndarray:
    pred = pred_projs.detach().cpu().numpy() if torch.is_tensor(pred_projs) else np.asarray(pred_projs)
    gt = gt_projs.detach().cpu().numpy() if torch.is_tensor(gt_projs) else np.asarray(gt_projs)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]
    if gt.ndim == 4 and gt.shape[0] == 1:
        gt = gt[0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected same-shape projection stacks [V,H,W], got {pred.shape} and {gt.shape}")
    pred_u8, gt_u8 = _normalize_pair_to_u8(pred, gt)
    if invert:
        pred_u8 = 255 - pred_u8
        gt_u8 = 255 - gt_u8
    gt_tiles = []
    pred_tiles = []
    for i in range(gt_u8.shape[0]):
        pred_crop, gt_crop, _ = _crop_projection_foreground_pair(pred_u8[i], gt_u8[i])
        gt_tiles.append(_resize_sharp_u8(gt_crop, tile_size))
        pred_tiles.append(_resize_sharp_u8(pred_crop, tile_size))
    return np.concatenate([np.concatenate(gt_tiles, axis=1), np.concatenate(pred_tiles, axis=1)], axis=0)


def make_novel_view_error_panel(pred_projs, gt_projs, tile_size: int = 512) -> np.ndarray:
    pred = pred_projs.detach().cpu().numpy() if torch.is_tensor(pred_projs) else np.asarray(pred_projs)
    gt = gt_projs.detach().cpu().numpy() if torch.is_tensor(gt_projs) else np.asarray(gt_projs)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]
    if gt.ndim == 4 and gt.shape[0] == 1:
        gt = gt[0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected same-shape projection stacks [V,H,W], got {pred.shape} and {gt.shape}")
    pred_u8, gt_u8 = _normalize_pair_to_u8(pred, gt)
    tiles = []
    for i in range(pred.shape[0]):
        _, _, (y0, y1, x0, x1) = _crop_projection_foreground_pair(pred_u8[i], gt_u8[i])
        heat = cv2.applyColorMap(
            _resize_sharp_u8(_normalize01_np(np.abs(pred[i, y0:y1, x0:x1] - gt[i, y0:y1, x0:x1])) * 255.0, tile_size, sharpen=False),
            cv2.COLORMAP_INFERNO,
        )
        tiles.append(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))
    return np.concatenate(tiles, axis=1)


def save_image_3d(tensor, slice_idx, file_name):
    '''
    tensor: [bs, c, h, w, 1]
    '''
    arr = tensor[0, slice_idx, ..., 0].detach().cpu().numpy().astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    _write_square_panel([arr[i] for i in range(min(4, arr.shape[0]))], file_name)


def save_image_3d_comparison(pred_tensor, gt_tensor, slice_idx, file_name):
    '''
    Save SAGA-style comparison panel: row1 GT, row2 prediction.
    pred_tensor/gt_tensor: [bs, z, x, y, 1]
    slice_idx is accepted for legacy callers; SAGA's slice_show panel uses 5
    uniformly spaced slices on the final volume axis.
    '''
    pred = pred_tensor.transpose(1, 4).squeeze().detach().cpu().numpy().astype(np.float32)
    gt = gt_tensor.transpose(1, 4).squeeze().detach().cpu().numpy().astype(np.float32)
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected same-shape 3D pred/gt volumes, got {pred.shape} and {gt.shape}")

    panel = make_reconstruction_xyz_gt_pred_panel(pred, gt, count=max(1, len(slice_idx)))
    Image.fromarray(panel).save(file_name)



def map_coordinates(input, coordinates):
    ''' PyTorch version of scipy.ndimage.interpolation.map_coordinates
    input: (B, H, W, C)
    coordinates: (2, ...)
    '''
    bs, h, w, c = input.size()

    def _coordinates_pad_wrap(h, w, coordinates):
        coordinates[0] = coordinates[0] % h
        coordinates[1] = coordinates[1] % w
        return coordinates

    co_floor = torch.floor(coordinates).long()
    co_ceil = torch.ceil(coordinates).long()
    d1 = (coordinates[1] - co_floor[1].float())
    d2 = (coordinates[0] - co_floor[0].float())
    co_floor = _coordinates_pad_wrap(h, w, co_floor)
    co_ceil = _coordinates_pad_wrap(h, w, co_ceil)

    f00 = input[:, co_floor[0], co_floor[1], :]
    f10 = input[:, co_floor[0], co_ceil[1], :]
    f01 = input[:, co_ceil[0], co_floor[1], :]
    f11 = input[:, co_ceil[0], co_ceil[1], :]
    d1 = d1[None, :, :, None].expand(bs, -1, -1, c)
    d2 = d2[None, :, :, None].expand(bs, -1, -1, c)

    fx1 = f00 + d1 * (f10 - f00)
    fx2 = f01 + d1 * (f11 - f01)
    
    return fx1 + d2 * (fx2 - fx1)


def ct_parallel_project_2d(img, theta):
	bs, h, w, c = img.size()

	# (y, x)=(i, j): [0, w] -> [-0.5, 0.5]
	y, x = torch.meshgrid([torch.arange(h, dtype=torch.float32) / h - 0.5,
							torch.arange(w, dtype=torch.float32) / w - 0.5])

	# Rotation transform matrix: simulate parallel projection rays
	x_rot = x * torch.cos(theta) - y * torch.sin(theta)
	y_rot = x * torch.sin(theta) + y * torch.cos(theta)

	# Reverse back to index [0, w]
	x_rot = (x_rot + 0.5) * w
	y_rot = (y_rot + 0.5) * h

	# Resample (x, y) index of the pixel on the projection ray-theta
	sample_coords = torch.stack([y_rot, x_rot], dim=0).cuda()  # [2, h, w]
	img_resampled = map_coordinates(img, sample_coords) # [b, h, w, c]

	# Compute integral projections along rays
	proj = torch.mean(img_resampled, dim=1, keepdim=True) # [b, 1, w, c]

	return proj


def ct_parallel_project_2d_batch(img, thetas):
    '''
    img: input tensor [B, H, W, C]
    thetas: list of projection angles
    '''
    projs = []
    for theta in thetas:
        proj = ct_parallel_project_2d(img, theta)
        projs.append(proj)
    projs = torch.cat(projs, dim=1)  # [b, num, w, c]
    
    return projs
