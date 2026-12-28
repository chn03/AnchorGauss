"""Baseline-compatible CT arrays, panels and metric files (no model imports).

The panel operations match utils.py, SAGA's saga_eval_common.py and SAX test.py.
Public volume inputs and image_*.npy are XYZ; volume_*.npz are explicitly ZYX.
Windowing, sharpening and cropping affect PNGs only, never arrays or metrics.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np

from . import PROTOCOL_ID, protocol_record
from .metrics import METRIC_POLICY


PANEL_FILES = (
    "reconstruction_xyz_gt_pred.png", "reconstruction_xyz_abs_error.png",
    "novel_view_synthesis_gt_pred.png", "novel_view_synthesis_abs_error.png",
    "slice_show_row1_gt_row2_pred.png",
)
VISUALIZATION_POLICY = {
    "renderer": "3dgr_saga_sax_panels_v1",
    "volume_layout": "XYZ; axis 0=X, axis 1=Y, axis 2=Z",
    "reconstruction_rows": "X GT/pred, Y GT/pred, Z GT/pred",
    "slices": "N evenly spaced indices over 18%-82% of each axis; N=held-out views",
    "window": "shared GT+prediction 0.5/99.5 percentiles; PNG only",
    "projection_crop": "GT foreground at max(4, round(3% max)), 8% padding",
    "error": "absolute error; per-tile min-max; INFERNO RGB",
    "resize": "OpenCV AREA/LANCZOS4; GT/pred unsharp mask 1.35/-0.35, sigma=0.8",
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN result; use null with an explicit unavailable-metric reason")
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _array_pair(pred, gt, name):
    pred, gt = np.asarray(pred, dtype=np.float32), np.asarray(gt, dtype=np.float32)
    if (pred.ndim != 3 or pred.shape != gt.shape or min(pred.shape) < 1
            or not np.isfinite(pred).all() or not np.isfinite(gt).all()):
        raise ValueError(f"Invalid {name} pair: {pred.shape}, {gt.shape}")
    return pred, gt


def save_result_bundle(directory, prediction_xyz, gt_xyz, pred_projections, gt_projections,
                       *, angles_rad, metrics, metadata, save_visuals=True, tile_size=512,
                       visual_source=None):
    """Save one evaluated checkpoint; callers supply metrics from original arrays.

    visual_source reuses PNGs when last and best refer to the same evaluation.
    The caller must pass the same arrays in that case. No checkpoint is selected here.
    """
    pred, gt = _array_pair(prediction_xyz, gt_xyz, "XYZ volume")
    projs, targets = _array_pair(pred_projections, gt_projections, "held-out projection")
    angles = np.asarray(angles_rad, dtype=np.float32)
    if angles.shape != (projs.shape[0],) or not np.isfinite(angles).all():
        raise ValueError("Held-out angles must match saved projection views")
    if pred.min() < 0 or pred.max() > 1:
        raise ValueError("Result volume must be the evaluated prediction clamped to [0,1]")
    if tile_size < 1 or int(tile_size) != tile_size:
        raise ValueError("tile_size must be a positive integer")
    # Validate metrics before writing any output, including unavailable values.
    _json_safe(metrics)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "image_pred.npy", pred, allow_pickle=False)
    np.save(directory / "image_gt.npy", gt, allow_pickle=False)
    for name, volume in (("pred", pred), ("gt", gt)):
        np.savez_compressed(directory / f"volume_{name}_zyx.npz",
                            data=np.ascontiguousarray(volume.transpose(2, 1, 0)),
                            layout=np.asarray("ZYX"))
    np.save(directory / "proj_pred.npy", projs, allow_pickle=False)
    np.save(directory / "proj_gt.npy", targets, allow_pickle=False)
    np.savez_compressed(directory / "projections.npz", prediction=projs, ground_truth=targets,
                        angles_rad=angles, layout=np.asarray("view_h_w"))
    files = ["image_pred.npy", "image_gt.npy", "volume_pred_zyx.npz", "volume_gt_zyx.npz",
             "proj_pred.npy", "proj_gt.npy", "projections.npz"]
    if save_visuals:
        require_visualization_dependencies()
        from PIL import Image
        if visual_source is not None:
            for name in PANEL_FILES:
                shutil.copyfile(Path(visual_source) / name, directory / name)
        else:
            count = len(angles)
            renderers = (
                (PANEL_FILES[0], lambda: make_reconstruction_xyz_gt_pred_panel(pred, gt, count, tile_size)),
                (PANEL_FILES[1], lambda: make_reconstruction_xyz_error_panel(pred, gt, count, tile_size)),
                (PANEL_FILES[2], lambda: make_novel_view_gt_pred_panel(projs, targets, tile_size)),
                (PANEL_FILES[3], lambda: make_novel_view_error_panel(projs, targets, tile_size)),
            )
            for name, render in renderers:
                Image.fromarray(render()).save(directory / name)
            shutil.copyfile(directory / PANEL_FILES[0], directory / PANEL_FILES[4])
        files.extend(PANEL_FILES)
    keys = ("vol_mse", "psnr_3d", "ssim_3d", "proj_mse", "proj_psnr", "proj_ssim",
            "proj_lpips", "reconstruction_time_sec", "peak_memory_mb")
    payload = {"status": "complete", "metric_schema_version": "unified_ct_results_v1",
               "method": metadata.get("method", "ILV"), "category": metadata.get("scene"),
               "acquisition_protocol": protocol_record(), "projection_eval_protocol": PROTOCOL_ID,
               "val_proj_views": len(angles), "val_angles_rad": angles.tolist(),
               "canonical_volume_range": [0., 1.], "volume_postprocess": "clamp_0_1",
               "image_npy_layout": "XYZ", "volume_npz_layout": "ZYX",
               "projection_layout": "view_h_w", "metrics": metrics, **metrics,
               **{f"test/{key}": metrics.get(key) for key in keys},
               "selection_metric": metadata.get("selection_metric"),
               "checkpoint": metadata.get("checkpoint"), "step": metadata.get("step"),
               "checkpoint_role": metadata.get("checkpoint_role"),
               "context": metadata, "metric_policy": METRIC_POLICY,
               "visualization_policy": {**VISUALIZATION_POLICY, "tile_size": tile_size,
                                         "enabled": save_visuals},
               "files": files}
    for name in ("metrics.json", "test_metrics.json"):
        _write_json(directory / name, payload)
    row = {"scene": metadata.get("scene"), "nview": len(angles),
           "step": metadata.get("step"), "checkpoint_role": metadata.get("checkpoint_role"),
           "selection_metric": metadata.get("selection_metric"), **_json_safe(metrics)}
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (directory / "stats.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in row.items()) + "\n", encoding="utf-8")
    return {"directory": str(directory), "metrics_json": str(directory / "metrics.json"),
            "step": metadata.get("step"), "checkpoint_role": metadata.get("checkpoint_role")}


def require_visualization_dependencies():
    global cv2
    import cv2
    return cv2


def _normalize_pair_to_u8(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pair = np.concatenate([np.ravel(gt), np.ravel(pred)]).astype(np.float32)
    finite = np.isfinite(pair)
    if not finite.any():
        return (np.zeros_like(pred, dtype=np.uint8), np.zeros_like(gt, dtype=np.uint8))
    lo, hi = np.percentile(pair[finite], [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = (float(pair[finite].min()), float(pair[finite].max()))
    denom = max(float(hi - lo), 1e-08)
    pred_u8 = np.clip((pred - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
    gt_u8 = np.clip((gt - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
    return (pred_u8, gt_u8)


def _resize_sharp_u8(img: np.ndarray, target_size: int=512, sharpen: bool=True) -> np.ndarray:
    img = np.squeeze(np.asarray(img))
    if img.ndim != 2:
        raise ValueError(f'Expected 2D image tile, got shape {img.shape}')
    interp = cv2.INTER_AREA if img.shape[0] > target_size or img.shape[1] > target_size else cv2.INTER_LANCZOS4
    out = cv2.resize(img.astype(np.uint8), (target_size, target_size), interpolation=interp)
    if sharpen:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=0.8)
        out = cv2.addWeighted(out, 1.35, blur, -0.35, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _crop_projection_foreground_pair(pred_tile: np.ndarray, gt_tile: np.ndarray, pad_ratio: float=0.08, threshold: int=4) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    pred_tile = np.squeeze(np.asarray(pred_tile))
    gt_tile = np.squeeze(np.asarray(gt_tile))
    if pred_tile.shape != gt_tile.shape or pred_tile.ndim != 2:
        raise ValueError(f'Expected same-shape 2D projection tiles, got {pred_tile.shape} and {gt_tile.shape}')
    gt_max = float(np.max(gt_tile)) if gt_tile.size else 0.0
    adaptive_threshold = max(int(threshold), int(round(gt_max * 0.03)))
    mask = gt_tile > adaptive_threshold
    if not np.any(mask):
        pred_max = float(np.max(pred_tile)) if pred_tile.size else 0.0
        mask = pred_tile > max(int(threshold), int(round(pred_max * 0.03)))
    if not np.any(mask):
        h, w = gt_tile.shape
        return (pred_tile, gt_tile, (0, h, 0, w))
    ys, xs = np.where(mask)
    y0, y1 = (int(ys.min()), int(ys.max()) + 1)
    x0, x1 = (int(xs.min()), int(xs.max()) + 1)
    h, w = gt_tile.shape
    pad_y = max(2, int(round((y1 - y0) * float(pad_ratio))))
    pad_x = max(2, int(round((x1 - x0) * float(pad_ratio))))
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)
    return (pred_tile[y0:y1, x0:x1], gt_tile[y0:y1, x0:x1], (y0, y1, x0, x1))


def _normalize01_np(x: np.ndarray, eps: float=1e-08) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x_min = float(np.nanmin(x)) if x.size else 0.0
    x_max = float(np.nanmax(x)) if x.size else 0.0
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max - x_min < eps:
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
    raise ValueError(f'Unsupported axis: {axis}')


def make_reconstruction_xyz_gt_pred_panel(pred_volume, gt_volume, count: int, tile_size: int=512) -> np.ndarray:
    pred = np.asarray(pred_volume)
    gt = np.asarray(gt_volume)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 5 and pred.shape[-1] == 1:
        pred = pred[0, ..., 0]
    if gt.ndim == 5 and gt.shape[-1] == 1:
        gt = gt[0, ..., 0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f'Expected same-shape 3D volumes, got {pred.shape} and {gt.shape}')
    pred_u8, gt_u8 = _normalize_pair_to_u8(pred, gt)
    rows = []
    for axis in range(3):
        indices = _select_axis_indices(pred.shape[axis], count)
        rows.append(np.concatenate([_resize_sharp_u8(_volume_axis_slice(gt_u8, axis, idx), tile_size) for idx in indices], axis=1))
        rows.append(np.concatenate([_resize_sharp_u8(_volume_axis_slice(pred_u8, axis, idx), tile_size) for idx in indices], axis=1))
    return np.concatenate(rows, axis=0)


def make_reconstruction_xyz_error_panel(pred_volume, gt_volume, count: int, tile_size: int=512) -> np.ndarray:
    pred = np.asarray(pred_volume)
    gt = np.asarray(gt_volume)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 5 and pred.shape[-1] == 1:
        pred = pred[0, ..., 0]
    if gt.ndim == 5 and gt.shape[-1] == 1:
        gt = gt[0, ..., 0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f'Expected same-shape 3D volumes, got {pred.shape} and {gt.shape}')
    err = np.abs(pred - gt)
    rows = []
    for axis in range(3):
        tiles = []
        for idx in _select_axis_indices(err.shape[axis], count):
            heat = cv2.applyColorMap(_resize_sharp_u8(_normalize01_np(_volume_axis_slice(err, axis, idx)) * 255.0, tile_size, sharpen=False), cv2.COLORMAP_INFERNO)
            tiles.append(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))
        rows.append(np.concatenate(tiles, axis=1))
    return np.concatenate(rows, axis=0)


def make_novel_view_gt_pred_panel(pred_projs, gt_projs, tile_size: int=512, invert: bool=False) -> np.ndarray:
    pred = np.asarray(pred_projs)
    gt = np.asarray(gt_projs)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]
    if gt.ndim == 4 and gt.shape[0] == 1:
        gt = gt[0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f'Expected same-shape projection stacks [V,H,W], got {pred.shape} and {gt.shape}')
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


def make_novel_view_error_panel(pred_projs, gt_projs, tile_size: int=512) -> np.ndarray:
    pred = np.asarray(pred_projs)
    gt = np.asarray(gt_projs)
    pred = np.squeeze(pred).astype(np.float32)
    gt = np.squeeze(gt).astype(np.float32)
    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]
    if gt.ndim == 4 and gt.shape[0] == 1:
        gt = gt[0]
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f'Expected same-shape projection stacks [V,H,W], got {pred.shape} and {gt.shape}')
    pred_u8, gt_u8 = _normalize_pair_to_u8(pred, gt)
    tiles = []
    for i in range(pred.shape[0]):
        _, _, (y0, y1, x0, x1) = _crop_projection_foreground_pair(pred_u8[i], gt_u8[i])
        heat = cv2.applyColorMap(_resize_sharp_u8(_normalize01_np(np.abs(pred[i, y0:y1, x0:x1] - gt[i, y0:y1, x0:x1])) * 255.0, tile_size, sharpen=False), cv2.COLORMAP_INFERNO)
        tiles.append(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))
    return np.concatenate(tiles, axis=1)
