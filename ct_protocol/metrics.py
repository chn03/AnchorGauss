"""NumPy implementations of the existing 3DGR/SAGA/SAX evaluation formulas.

Volumes: global MSE and PSNR, and skimage full-volume SSIM averaged over the
three axis permutations used by the existing entry points. Projections: raw
metre-unit MSE, independently min-max-normalized stack PSNR, and the existing
uint8 / 11x11 Gaussian / valid-window SSIM averaged over held-out views.

This module has no PyTorch/CUDA imports, so exported volumes can be evaluated
in the ODL/ASTRA environment separately from ILV inference.
"""
from __future__ import annotations

import math

import numpy as np

METRIC_POLICY = {
    "volume_postprocess": "clamp_0_1; no prediction renormalization",
    "vol_mse": "global voxel MSE in normalized attenuation units",
    "psnr_3d": "global MSE, data_range=1; exact match=100 (existing SAX convention)",
    "ssim_3d": "skimage full 3D, data_range=1, default 7-voxel uniform window; mean of 3 permutations",
    "proj_mse": "global raw held-out line-integral MSE, normalized_attenuation_times_metre squared",
    "proj_psnr": "separate min-max normalization over each entire projection stack, matching 3DGR/SAX",
    "proj_psnr_raw": "additional PSNR of raw metre-unit projections with data_range=1",
    "proj_ssim": "existing shared-range guard, uint8, 11x11 Gaussian sigma=1.5, valid crop, mean over views",
    "degenerate_proj_psnr": "0 if either stack is all zero; null for a nonzero constant stack; Infinity for exact normalized match",
}


def _pair(pred, gt, ndim):
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.ndim != ndim or pred.shape != gt.shape or not pred.size:
        raise ValueError(f"Expected matching nonempty {ndim}D arrays: {pred.shape}, {gt.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("Metrics reject nonfinite predictions/targets")
    return pred, gt


def volume_metrics(pred_xyz, gt_xyz):
    from skimage.metrics import structural_similarity

    pred, gt = _pair(pred_xyz, gt_xyz, 3)
    if min(pred.shape) < 7:
        raise ValueError("Existing 3D SSIM requires at least 7 voxels on each axis")
    pred, gt = pred.astype(np.float64), gt.astype(np.float64)
    mse = float(np.mean((pred - gt) ** 2))
    ssims = [structural_similarity(pred.transpose(axes), gt.transpose(axes), data_range=1.0)
             for axes in ((1, 2, 0), (0, 2, 1), (0, 1, 2))]
    return {"vol_mse": mse,
            "psnr_3d": 100.0 if mse == 0 else float(-10 * np.log10(mse)),
            "ssim_3d": float(np.mean(ssims))}


def _projection_ssim(pred, gt):
    from scipy.ndimage import correlate1d
    from skimage import img_as_ubyte

    if min(pred.shape[-2:]) < 11:
        raise ValueError("Existing projection SSIM requires at least 11 pixels on each axis")
    # Match _prepare_ssim_inputs_sax / SAGA's shared-range guard.
    pred, gt = pred.astype(np.float32), gt.astype(np.float32)
    lo, hi = min(float(pred.min()), float(gt.min())), max(float(pred.max()), float(gt.max()))
    if lo < 0 or hi > 1:
        denominator = max(hi - lo, 1e-12)
        pred, gt = (pred - lo) / denominator, (gt - lo) / denominator
    pred = img_as_ubyte(np.clip(pred, 0, 1)).astype(np.float64)
    gt = img_as_ubyte(np.clip(gt, 0, 1)).astype(np.float64)
    kernel = np.exp(-np.arange(-5, 6, dtype=np.float64) ** 2 / (2 * 1.5 ** 2))
    kernel /= kernel.sum()

    def valid_filter(array):
        # The valid interior equals cv2.filter2D with the outer-product kernel.
        array = correlate1d(array, kernel, axis=-1)
        return correlate1d(array, kernel, axis=-2)[..., 5:-5, 5:-5]

    mu_p, mu_g = valid_filter(pred), valid_filter(gt)
    p2, g2, pg = mu_p ** 2, mu_g ** 2, mu_p * mu_g
    var_p = valid_filter(pred ** 2) - p2
    var_g = valid_filter(gt ** 2) - g2
    covariance = valid_filter(pred * gt) - pg
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * pg + c1) * (2 * covariance + c2)
             / ((p2 + g2 + c1) * (var_p + var_g + c2)))
    return float(score.mean(axis=(-2, -1)).mean())


def projection_metrics(pred_vhw, gt_vhw):
    pred, gt = _pair(pred_vhw, gt_vhw, 3)
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    pred, gt = pred.astype(np.float32), gt.astype(np.float32)
    if pred.max() == 0 or gt.max() == 0:
        psnr = 0.0
    elif np.ptp(pred) == 0 or np.ptp(gt) == 0:
        # The historical formula divides by zero here. Keep the undefined score
        # explicit instead of silently inventing a high value or excluding a case.
        psnr = None
    else:
        p = (pred - pred.min()) / np.ptp(pred)
        g = (gt - gt.min()) / np.ptp(gt)
        normalized_mse = float(np.mean((p - g) ** 2))
        psnr = math.inf if normalized_mse == 0 else float(-10 * np.log10(normalized_mse))
    return {"proj_mse": mse, "proj_psnr": psnr,
            "proj_psnr_raw": math.inf if mse == 0 else float(-10 * np.log10(mse)),
            "proj_ssim": _projection_ssim(pred, gt)}
