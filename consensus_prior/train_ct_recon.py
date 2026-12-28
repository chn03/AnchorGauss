import os
import argparse
import sys
import json
from datetime import datetime
from pathlib import Path


# Support an independent ~/3dgr_medgemma_reallocation checkout with the shared
# protocol package installed beside it as ~/ct_protocol.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_PROJECT_ROOT.parent) not in sys.path:
    sys.path.append(str(_PROJECT_ROOT.parent))

# ===== 閲嶈锛氬繀椤诲湪瀵煎叆PyTorch涔嬪墠璁剧疆CUDA_VISIBLE_DEVICES =====
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='', help='Path to the config file.')
parser.add_argument('--growth-full', action='store_true',
                    help='Compare full-resolution FBP/SART-TV on the 50k-to-300k G backbone; consensus must be off.')
gr_action = parser.add_mutually_exclusive_group()
gr_action.add_argument('--gr-pair', action='store_true', help='Run abdomen/6 FBP and SART-TV G+R from zero with one locked R.')
gr_action.add_argument('--gr-report', action='store_true', help='Audit and report the prepared G+R pair without training.')
parser.add_argument('--r-source-suite', help='Existing completed best-R awtv_refinement_v1 or formal full-method suite.')
parser.add_argument('--gr-suite', help='Prepared G+R suite for an internal single-arm worker.')
parser.add_argument('--dry-run', action='store_true', help='With --gr-pair: prepare/audit and print commands without training.')
parser.add_argument('--retry-failed', action='store_true', help='With --gr-pair: retry finished failed attempts; preserve completed runs.')
parser.add_argument('--resume', type=str, default='', help='Resume a trusted baseline or guidance checkpoint.')
parser.add_argument('--fork-step', type=int, default=None, help='Require a common checkpoint at this completed step; reset branch metric selection only.')
parser.add_argument('--resume-sha256', default='', help='Require this checkpoint digest for a controlled fork.')
parser.add_argument('--frozen-volume-prior', default='', help='Pinned floating-point 3D regularization bundle.')
parser.add_argument('--frozen-volume-prior-sha256', default='', help='Required digest of the frozen volume bundle.')
parser.add_argument('--output_path', type=str, default='.', help="outputs path")
parser.add_argument('--gpu_ids', type=str, default=None, help='Override GPU IDs from config, e.g., "0,1,2,3"')
parser.add_argument('--wandb_run_name', type=str, default='', help='wandb run name (default: config file name + timestamp)')
parser.add_argument('--wandb_project', type=str, default='medgemma-3dgr', help='wandb project name')
parser.add_argument('--wandb_entity', type=str, default='', help='wandb entity/team name (default: account default)')
parser.add_argument('--compare-runs', nargs=2, metavar=('SART_RUN', 'FBP_RUN'), help='Report two completed initialization runs without loading CUDA or W&B.')
parser.add_argument('--factorial-runs', nargs=4, metavar='RUN_DIR', help='Report the four initialization x consensus conditions without CUDA or W&B.')
parser.add_argument('--comparison-output', default='consensus_prior/results/initialization_comparison.json')
opts = parser.parse_args()
if opts.gr_pair or opts.gr_report:
    if opts.config or opts.resume or opts.growth_full or opts.gr_suite or opts.compare_runs or opts.factorial_runs:
        parser.error('--gr-pair/--gr-report are separate from manual training and historical comparison commands')
    if opts.output_path == '.':
        opts.output_path = str(_PROJECT_ROOT/'consensus_prior/results/gr_initialization_abdomen6_20261124')
    from comparison import run_gr_pair
    run_gr_pair(opts)
    raise SystemExit(0)
if opts.r_source_suite or opts.dry_run or opts.retry_failed:
    parser.error('--r-source-suite/--dry-run/--retry-failed require --gr-pair')
if opts.compare_runs or opts.factorial_runs:
    if opts.compare_runs and opts.factorial_runs:
        parser.error('Choose either --compare-runs or --factorial-runs')
    from comparison import write_report, write_factorial_report
    reporter = write_factorial_report if opts.factorial_runs else write_report
    print(json.dumps(reporter(opts.factorial_runs or opts.compare_runs, opts.comparison_output), ensure_ascii=False, indent=2))
    raise SystemExit(0)
if not opts.config:
    parser.error('Choose --gr-pair --r-source-suite DIR to run the G+R pair, '
                 '--gr-report to summarize it, or --config FILE for a single training run.')

# 绗簩姝ワ細鍔犺浇閰嶇疆鏂囦欢
import yaml
with open(opts.config, 'r') as f:
    config = yaml.safe_load(f)

gpu_ids_str = opts.gpu_ids if opts.gpu_ids is not None else config.get('gpu_ids', '0')
use_multi_gpu = config.get('use_multi_gpu', False)

if gpu_ids_str:
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids_str
    gpu_ids = [int(i) for i in gpu_ids_str.split(',')]
    num_gpus = len(gpu_ids)
    print(f"Setting CUDA_VISIBLE_DEVICES={gpu_ids_str}")
    print(f"Using {num_gpus} GPU(s): {gpu_ids_str}")
else:
    num_gpus = 1
    gpu_ids = [0]
    print("Using single GPU (default)")

print(f"Multi-GPU mode: {'Enabled' if (use_multi_gpu and num_gpus > 1) else 'Disabled'}")

# ===== 鐜板湪鎵嶅鍏yTorch鍜屽叾浠栨ā鍧?=====
import shutil
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import time
import cv2
from PIL import Image

from utils import (
    get_config,
    get_data_loader,
    make_novel_view_error_panel,
    make_novel_view_gt_pred_panel,
    make_reconstruction_xyz_error_panel,
    make_reconstruction_xyz_gt_pred_panel,
    prepare_sub_folder,
    save_image_3d,
    save_image_3d_comparison,
)
from ct_geometry_projector import ConeBeam3DProjector
from projection_protocol import (configured_midpoint_angles, configured_start_angles,
                                 downsample_initial_volume, low_resolution_views,
                                 make_conebeam_projector, resolve_initialization_mode)
from ct_protocol import (PROTOCOL_ID, angle_arrays, protocol_record,
                         val_views_for)
from ct_protocol.odl_projector import ConeBeam3DProjector as UnifiedConeBeam3DProjector
from ct_protocol.training_loss import ProjectionMSELoss
from med_guidance.checkpoint import save_training_checkpoint, training_state, capture_rng
from prior import ConsensusSettings, DualRegularizationConsensus, sart_tv
from comparison import DESIGN, array_digest, initialize_volume, file_digest
from skimage.metrics import structural_similarity as compare_ssim
from skimage import img_as_ubyte

import wandb
try:
    import lpips as _lpips_lib
except Exception:
    _lpips_lib = None

_LPIPS_MODEL = None
def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)

def append_jsonl(path: str, payload: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_json_safe(payload), ensure_ascii=False) + "\n")

def write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)


config = get_config(opts.config)
if opts.gr_suite:
    if opts.growth_full:
        parser.error('Prepared G+R worker already includes G; do not add --growth-full')
    from comparison import gr_worker_config
    gr_worker_config(config, opts.config, opts.gr_suite)
    opts.growth_full = True
elif config.get('shared_regularizer'):
    raise ValueError('Shared R requires a verified --gr-suite worker; use --gr-pair')
elif opts.growth_full:
    from comparison import growth_initialization_config
    config = growth_initialization_config(config)
initialization_method = config.setdefault('initialization_method', 'sart_tv')
if initialization_method not in ('sart_tv', 'fbp'):
    raise ValueError('initialization_method must be sart_tv or fbp')
if config.setdefault('comparison_design', DESIGN) != DESIGN:
    raise ValueError('Unsupported factorial design')
if config.setdefault('consensus_reference', 'initialization') != 'initialization':
    raise ValueError('Enabled consensus must use its own initialization volume')
consensus_enabled = config.setdefault('consensus_enabled', True)
if not isinstance(consensus_enabled, bool):
    raise ValueError('consensus_enabled must be a YAML boolean')
seed = int(config.setdefault('ablation_seed', 2027))
import random
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
prior_config = config.get('consensus_prior')
if not isinstance(prior_config, dict):
    raise ValueError('This entry requires a consensus_prior configuration')
if config.get('acquisition_protocol') != PROTOCOL_ID:
    raise ValueError('SART-TV requires unified_ct_v2 projection geometry')
if ((config.get('growth_comparison_initialization') and not opts.growth_full)
        or config.get('fixed_gaussian_count') or config.get('med_guidance', {}).get('enabled')):
    raise ValueError('The isolated consensus entry cannot combine other guidance methods')
if opts.growth_full and (opts.resume or opts.frozen_volume_prior or opts.fork_step is not None):
    raise ValueError('--growth-full starts a new 0..15000 initialization comparison; no historical fork or R prior')
consensus_settings = ConsensusSettings.from_dict(prior_config['consensus']) if consensus_enabled else None
hard_gaussian_budget = config.get('gaussian_budget_policy') == 'hard_cap'
if hard_gaussian_budget:
    cap = int(config['max_gaussians'])
    if not 0 < cap <= 300000 or int(config['num_gaussian']) > cap:
        raise ValueError('Current 3DGR requires initial count <= hard cap <= 300000')
max_iter = config['max_iter']

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Main device: {device}")
print(f"PyTorch sees {torch.cuda.device_count()} GPU(s)")

cudnn.benchmark = False
cudnn.deterministic = True
if torch.cuda.is_available():
    # Enable TF32 math on Ampere+ GPUs for faster float32 matmul/conv with minimal accuracy impact.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

# Eval-speed knobs (keep defaults aligned with original behavior when not provided in config)
eval_low_res_metrics = config.get('eval_low_res_metrics', True)
ssim_iter = config.get('ssim_iter', config['val_iter'])

# Stability knobs for sparse-view training
low_reso_stage = int(config.get('low_reso_stage', 0))
transition_iters = int(config.get('transition_iters', 1000))
clip_grad_norm = float(config.get('clip_grad_norm', 1.0))
freeze_densify_after_low_res = bool(config.get('freeze_densify_after_low_res', True))
default_acquisition_protocol = PROTOCOL_ID if int(config.get('num_proj', 0)) in (6, 8, 10) else 'legacy'
acquisition_protocol = str(config.get('acquisition_protocol', default_acquisition_protocol))
use_unified_protocol = acquisition_protocol == PROTOCOL_ID
config.setdefault(
    'projection_loss_normalization',
    'voxel' if use_unified_protocol else 'none',
)
train_angle_protocol = str(config.get('train_angle_protocol', 'legacy'))
low_reso_geometry_mode = str(config.get('low_reso_geometry_mode', 'legacy'))
if use_unified_protocol:
    train_angle_protocol = PROTOCOL_ID
    low_reso_geometry_mode = PROTOCOL_ID
    config['acquisition_protocol'] = PROTOCOL_ID
    config['acquisition_protocol_record'] = protocol_record()
    config['train_angle_protocol'] = PROTOCOL_ID
    config['low_reso_geometry_mode'] = PROTOCOL_ID
low_reso_supervision_mode = str(config.get('low_reso_supervision_mode', 'interleaved'))
initialization_downsample_mode = resolve_initialization_mode(config)
if train_angle_protocol not in ('legacy', 'configured_start', 'configured_midpoint', PROTOCOL_ID):
    raise ValueError(f'Unknown train_angle_protocol: {train_angle_protocol}')
if low_reso_geometry_mode not in ('legacy', 'full_reference', PROTOCOL_ID):
    raise ValueError(f'Unknown low_reso_geometry_mode: {low_reso_geometry_mode}')
if low_reso_supervision_mode not in ('interleaved', 'average_pool'):
    raise ValueError(f'Unknown low_reso_supervision_mode: {low_reso_supervision_mode}')

# Decay non-xyz parameter learning rates after low-res stage to reduce late oscillation
non_xyz_lr_decay_start = int(config.get('non_xyz_lr_decay_start', low_reso_stage))
non_xyz_lr_decay_end = int(config.get('non_xyz_lr_decay_end', max_iter))
non_xyz_lr_decay_factor = float(config.get('non_xyz_lr_decay_factor', 0.2))

# Early-stop on validation PSNR to avoid post-peak overfitting
early_stop_patience = int(config.get('early_stop_patience', 20))
early_stop_min_delta = float(config.get('early_stop_min_delta', 0.001))
early_stop_start_iter = int(config.get('early_stop_start_iter', 0))
from med_guidance.early_stopping import EarlyStopMonitor
early_stop_monitor = EarlyStopMonitor(early_stop_patience, early_stop_min_delta, early_stop_start_iter)

# Image artifacts are useful for interactive inspection but create substantial
# disk I/O during high-concurrency ablations. Keep the historical behavior by
# default and allow generated PNG files to be disabled independently of
# metrics, checkpoints, and W&B scalar logging.
save_result_images = bool(config.get('save_result_images', True))

# Setup output folder
output_folder = os.path.splitext(os.path.basename(opts.config))[0]
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_folder_name = f"{output_folder}_{initialization_method}_R{int(consensus_enabled)}_{run_timestamp}"
if opts.growth_full:
    run_folder_name = ('GR_' if opts.gr_suite else 'G_')+run_folder_name
default_wandb_run_name = run_folder_name


output_directory = os.path.join(opts.output_path, "outputs", run_folder_name)
checkpoint_directory, image_directory = prepare_sub_folder(output_directory)
if opts.growth_full:
    shutil.copy(opts.config, os.path.join(output_directory, 'input_config.yaml'))
    with open(os.path.join(output_directory, 'config.yaml'), 'w', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
else:
    shutil.copy(opts.config, os.path.join(output_directory, 'config.yaml'))
train_log_path = os.path.join(output_directory, "train_log.jsonl")
best_metrics_path = os.path.join(output_directory, "best_metrics.json")
summary_path = os.path.join(output_directory, "train_summary.json")
append_jsonl(
    train_log_path,
    {
        "event": "run_start",
        "timestamp": run_timestamp,
        "config_path": opts.config,
        "output_directory": output_directory,
        "config": config,
    },
)

wandb_run = wandb.init(
    mode="offline",
    dir=output_directory,
    project=opts.wandb_project,
    entity=(opts.wandb_entity if opts.wandb_entity else None),
    name=(opts.wandb_run_name if opts.wandb_run_name else default_wandb_run_name),
    config=config,
    tags=[
        "track:regular",
        "flow:3dgr",
        f"initialization:{initialization_method}",
        f"consensus:{'on' if consensus_enabled else 'off'}",
        f"anatomy:{config.get('data', 'unknown')}",
        f"train_view:{int(config.get('num_proj', 0))}",
    ],
    group=f"{'GR_initialization' if opts.gr_suite else 'G_initialization' if opts.growth_full else 'factorial_init_consensus'}_{config.get('data', 'unknown')}_{int(config.get('num_proj', 0))}view_seed{seed}",
    job_type="regular",
    save_code=False,
)
try:
    wandb.define_metric("global_step")
    for _pattern in ("train/*", "test/*", "data/*", "run/*", "initialization/*"):
        wandb.define_metric(_pattern, step_metric="global_step")
except Exception:
    pass
wandb.config.update(
    {
        "data.image_source": str(config.get("img_path", "")),
        "data.proj_size": list(config.get("proj_size", [])) if isinstance(config.get("proj_size"), (list, tuple)) else config.get("proj_size"),
        "data.img_size": list(config.get("img_size", [])) if isinstance(config.get("img_size"), (list, tuple)) else config.get("img_size"),
    },
    allow_val_change=True,
)
wandb.run.summary["data/image_source"] = str(config.get("img_path", ""))
wandb.run.summary["data/proj_size"] = list(config.get("proj_size", [])) if isinstance(config.get("proj_size"), (list, tuple)) else config.get("proj_size")
wandb.run.summary["run/output_dir"] = str(output_directory)

# Setup data loader
print('Load image: {}'.format(config['img_path']))
data_loader = get_data_loader(config['data'], config['img_path'], config['img_size'], img_slice=None, train=True, batch_size=config['batch_size'])

config['img_size'] = (config['img_size'], config['img_size'], config['img_size']) if type(config['img_size']) == int else tuple(config['img_size'])
slice_idx = list(range(0, config['img_size'][0], int(config['img_size'][0]/config['display_image_num'])))
if config['num_proj'] > config['display_image_num']:
    proj_idx = list(range(0, config['num_proj'], int(config['num_proj']/config['display_image_num'])))
else:
    proj_idx = list(range(0, config['num_proj']))

val_proj_num = int(config.get('val_proj_num',
                              val_views_for(config['num_proj']) if use_unified_protocol else config['num_proj']))
split_seed = int(config.get('split_seed', 2026))
start_angle_deg = float(config.get('startAngle', config.get('start_angle_deg', 0.0)))
total_angle_deg = float(config.get('totalAngle', config.get('total_angle_deg', 180.0)))
if total_angle_deg <= 0.0:
    raise ValueError(f"total_angle_deg must be positive, got {total_angle_deg}")


def build_independent_val_angles(
    val_views: int,
    seed: int,
    start_deg: float,
    total_deg: float,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    start_rad = float(np.deg2rad(float(start_deg)))
    total_rad = float(np.deg2rad(float(total_deg)))
    angles = np.sort(rng.random(max(1, int(val_views))) * total_rad + start_rad)
    return angles.astype(np.float32)


if use_unified_protocol:
    train_view_angles, val_view_angles = angle_arrays(
        config['num_proj'], val_proj_num, split_seed, start_angle_deg,
        total_angle_deg, config.get('randomAngle', False))
else:
    val_view_angles = build_independent_val_angles(
        val_views=val_proj_num,
        seed=split_seed,
        start_deg=start_angle_deg,
        total_deg=total_angle_deg,
    )
    train_view_angles = None
    if train_angle_protocol == 'configured_start':
        train_view_angles = configured_start_angles(
            config['num_proj'], start_deg=start_angle_deg, total_deg=total_angle_deg)
    elif train_angle_protocol == 'configured_midpoint':
        train_view_angles = configured_midpoint_angles(
            config['num_proj'], start_deg=start_angle_deg, total_deg=total_angle_deg)
projection_eval_protocol = {
    "projection_eval_protocol": (PROTOCOL_ID if use_unified_protocol else "independent_heldout_random"),
    "acquisition_protocol": (protocol_record() if use_unified_protocol else None),
    "train_proj_views": int(config['num_proj']),
    "val_proj_views": int(val_proj_num),
    "split_seed": int(split_seed),
    "start_angle_deg": float(start_angle_deg),
    "total_angle_deg": float(total_angle_deg),
    "val_angles_rad": [float(v) for v in val_view_angles.tolist()],
    "train_angle_protocol": train_angle_protocol,
    "train_angles_rad": ([] if train_view_angles is None
                         else [float(v) for v in train_view_angles.tolist()]),
    "low_reso_geometry_mode": low_reso_geometry_mode,
    "low_reso_supervision_mode": low_reso_supervision_mode,
    "initialization_downsample_mode": initialization_downsample_mode,
    "canonical_volume_range": [0.0, 1.0],
    "volume_postprocess": "clamp_0_1",
}
print(
    "[Protocol] train_proj_views={} | val_proj_views={} | split_seed={} | "
    "heldout_eval={} | start_angle_deg={} | total_angle_deg={}".format(
        int(config['num_proj']),
        int(val_proj_num),
        int(split_seed),
        (PROTOCOL_ID if use_unified_protocol else "independent_random"),
        float(start_angle_deg),
        float(total_angle_deg),
    )
)
wandb.config.update({"eval_protocol": projection_eval_protocol}, allow_val_change=True)
wandb.run.summary["eval/projection_eval_protocol"] = projection_eval_protocol["projection_eval_protocol"]
wandb.run.summary["eval/val_proj_views"] = int(val_proj_num)



class OptimizationParams():
    def __init__(self):
        self.position_lr_init = 0.002
        self.position_lr_final = 0.000002
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.intensity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01

def tv_regularization(image):
    return torch.mean(torch.abs(image[:, 1:, :, :, :] - image[:, :-1, :, :, :])) + torch.mean(torch.abs(image[:, :, 1:, :, :] - image[:, :, :-1, :, :])) + torch.mean(torch.abs(image[:, :, :, 1:, :] - image[:, :, :, :-1, :]))



def get_psnr_sax(x: torch.Tensor, y: torch.Tensor) -> float:
    if torch.max(x) == 0 or torch.max(y) == 0:
        return 0.0
    x_norm = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
    y_norm = (y - torch.min(y)) / (torch.max(y) - torch.min(y))
    mse = torch.mean((x_norm - y_norm) ** 2)
    psnr = -10.0 * torch.log(mse) / torch.log(torch.Tensor([10.0]).to(x.device))
    return float(psnr.item())


def get_psnr_3d_sax(arr1, arr2, pixel_max: float = 1.0) -> float:
    if torch.is_tensor(arr1):
        arr1 = arr1.detach().cpu().numpy()
    if torch.is_tensor(arr2):
        arr2 = arr2.detach().cpu().numpy()
    arr1 = arr1[np.newaxis, ...].astype(np.float64)
    arr2 = arr2[np.newaxis, ...].astype(np.float64)
    eps = 1.0e-10
    mse = np.power(arr1 - arr2, 2).mean(axis=1).mean(axis=1).mean(axis=1)
    zero_mse = np.where(mse == 0)
    mse[zero_mse] = eps
    psnr = 20 * np.log10(pixel_max / np.sqrt(mse))
    psnr[zero_mse] = 100
    return float(psnr.mean())


def get_ssim_3d_sax(arr1, arr2) -> float:
    if torch.is_tensor(arr1):
        arr1 = arr1.detach().cpu().numpy()
    if torch.is_tensor(arr2):
        arr2 = arr2.detach().cpu().numpy()
    arr1 = arr1[np.newaxis, ...].astype(np.float64)
    arr2 = arr2[np.newaxis, ...].astype(np.float64)
    assert (arr1.ndim == 4) and (arr2.ndim == 4)
    n = arr1.shape[0]
    arr1_d = np.transpose(arr1, (0, 2, 3, 1))
    arr2_d = np.transpose(arr2, (0, 2, 3, 1))
    ssim_d = np.asarray([compare_ssim(arr1_d[i], arr2_d[i], data_range=1.0) for i in range(n)], dtype=np.float64)
    arr1_h = np.transpose(arr1, (0, 1, 3, 2))
    arr2_h = np.transpose(arr2, (0, 1, 3, 2))
    ssim_h = np.asarray([compare_ssim(arr1_h[i], arr2_h[i], data_range=1.0) for i in range(n)], dtype=np.float64)
    ssim_w = np.asarray([compare_ssim(arr1[i], arr2[i], data_range=1.0) for i in range(n)], dtype=np.float64)
    return float(((ssim_d + ssim_h + ssim_w) / 3.0).mean())


def _prepare_ssim_inputs_sax(img1, img2):
    img1 = np.asarray(img1, dtype=np.float32)
    img2 = np.asarray(img2, dtype=np.float32)
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")

    finite = np.isfinite(img1) & np.isfinite(img2)
    if not finite.all():
        if finite.any():
            valid_min = min(float(img1[finite].min()), float(img2[finite].min()))
            valid_max = max(float(img1[finite].max()), float(img2[finite].max()))
        else:
            valid_min, valid_max = 0.0, 1.0
        img1 = np.nan_to_num(img1, nan=valid_min, neginf=valid_min, posinf=valid_max)
        img2 = np.nan_to_num(img2, nan=valid_min, neginf=valid_min, posinf=valid_max)

    min_val = min(float(img1.min()), float(img2.min()))
    max_val = max(float(img1.max()), float(img2.max()))
    if min_val < 0.0 or max_val > 1.0:
        denom = max(max_val - min_val, 1.0e-12)
        img1 = (img1 - min_val) / denom
        img2 = (img2 - min_val) / denom

    return np.clip(img1, 0.0, 1.0), np.clip(img2, 0.0, 1.0)


def _ssim_sax(img1: np.ndarray, img2: np.ndarray) -> float:
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean())


def get_ssim_sax(img1, img2, border: int = 0) -> float:
    if torch.is_tensor(img1):
        img1 = img1.cpu().detach().numpy()
    if torch.is_tensor(img2):
        img2 = img2.cpu().detach().numpy()

    img1, img2 = _prepare_ssim_inputs_sax(img1, img2)
    img1 = img_as_ubyte(img1)
    img2 = img_as_ubyte(img2)
    b, h, w = img1.shape
    img1 = img1[:, border:h - border, border:w - border]
    img2 = img2[:, border:h - border, border:w - border]

    if img1.ndim == 2:
        return _ssim_sax(img1, img2)
    if img1.ndim == 3:
        if b > 1:
            return float(np.array([_ssim_sax(img1[i, :, :], img2[i, :, :]) for i in range(b)]).mean())
        if b == 1:
            return float(_ssim_sax(np.squeeze(img1), np.squeeze(img2)))
    raise ValueError("Wrong input image dimensions.")


def projection_ssim_mean(pred_projs: torch.Tensor, gt_projs: torch.Tensor, data_range: float = 1.0) -> float:
    pred_np = pred_projs.detach().cpu().numpy()
    gt_np = gt_projs.detach().cpu().numpy()
    if pred_np.shape != gt_np.shape:
        raise ValueError("projection_ssim_mean expects pred/gt to have the same shape.")
    return get_ssim_sax(
        pred_np.reshape(-1, pred_np.shape[-2], pred_np.shape[-1]),
        gt_np.reshape(-1, gt_np.shape[-2], gt_np.shape[-1]),
    )


def _get_lpips_model(device: torch.device):
    global _LPIPS_MODEL
    if _lpips_lib is None:
        return None
    if _LPIPS_MODEL is None:
        try:
            _LPIPS_MODEL = _lpips_lib.LPIPS(net="alex").to(device).eval()
            for p in _LPIPS_MODEL.parameters():
                p.requires_grad_(False)
        except Exception:
            _LPIPS_MODEL = None
    return _LPIPS_MODEL


def projection_lpips_mean(pred_projs: torch.Tensor, gt_projs: torch.Tensor) -> float:
    if pred_projs.shape != gt_projs.shape:
        raise ValueError("projection_lpips_mean expects same-shape pred/gt.")
    model = _get_lpips_model(pred_projs.device)
    if model is None:
        return float("nan")
    pred = pred_projs.float().reshape(-1, pred_projs.shape[-2], pred_projs.shape[-1]).unsqueeze(1)
    gt = gt_projs.float().reshape(-1, gt_projs.shape[-2], gt_projs.shape[-1]).unsqueeze(1)
    pred = pred.clamp(0.0, 1.0).mul(2.0).sub(1.0).repeat(1, 3, 1, 1)
    gt = gt.clamp(0.0, 1.0).mul(2.0).sub(1.0).repeat(1, 3, 1, 1)
    vals = []
    with torch.no_grad():
        bs = 8
        for i in range(0, pred.shape[0], bs):
            vals.append(model(pred[i:i+bs], gt[i:i+bs]).reshape(-1))
    if not vals:
        return float("nan")
    return float(torch.cat(vals).mean().item())


low_reso_shape = tuple(size // 2 for size in config['img_size'])
projection_loss_low = ProjectionMSELoss(
    low_reso_shape, config['projection_loss_normalization'])
projection_loss_full = ProjectionMSELoss(
    config['img_size'], config['projection_loss_normalization'])
print(
    f"[Projection loss] normalization={config['projection_loss_normalization']} | "
    f"low-res scale={projection_loss_low.projection_scale:g} | "
    f"full-res scale={projection_loss_full.projection_scale:g}"
)
wandb.config.update({
    'projection_loss_scale_low': projection_loss_low.projection_scale,
    'projection_loss_scale_full': projection_loss_full.projection_scale,
}, allow_val_change=True)

if use_unified_protocol:
    ct_projector_low_reso = UnifiedConeBeam3DProjector(
        low_reso_shape,
        config['proj_size'], config['num_proj'], view_angles=train_view_angles)
    import warnings
    with warnings.catch_warnings(record=True) as projector_warnings:
        warnings.simplefilter('always')
        ct_projector = UnifiedConeBeam3DProjector(
            config['img_size'], config['proj_size'], config['num_proj'],
            view_angles=train_view_angles)
    for projector_warning in projector_warnings:
        if 'FBP unavailable' in str(projector_warning.message):
            raise RuntimeError('FBP initialization comparison requires a real FBP operator; '
                               'the projector fell back to adjoint backprojection')
        warnings.warn(projector_warning.message, projector_warning.category)
    ct_projector_val = UnifiedConeBeam3DProjector(
        config['img_size'], config['proj_size'], val_proj_num,
        view_angles=val_view_angles)
else:
    ct_projector_low_reso = make_conebeam_projector(
        (config['img_size'][0]//2, config['img_size'][1]//2, config['img_size'][2]//2),
        config['proj_size'], config['num_proj'], view_angles=train_view_angles,
        geometry_mode=low_reso_geometry_mode, reference_image_size=config['img_size'])
    ct_projector = make_conebeam_projector(
        config['img_size'], config['proj_size'], config['num_proj'],
        view_angles=train_view_angles, geometry_mode='legacy')
    ct_projector_val = ConeBeam3DProjector(
        config['img_size'], config['proj_size'], val_proj_num,
        view_angles=val_view_angles)

if use_multi_gpu and num_gpus > 1:
    print(f"Wrapping CT projectors with DataParallel on {num_gpus} GPUs")
    ct_projector_low_reso.forward_projector = torch.nn.DataParallel(ct_projector_low_reso.forward_projector, device_ids=list(range(num_gpus)))
    if ct_projector_low_reso.fbp is not None:
        ct_projector_low_reso.fbp = torch.nn.DataParallel(ct_projector_low_reso.fbp, device_ids=list(range(num_gpus)))
    ct_projector.forward_projector = torch.nn.DataParallel(ct_projector.forward_projector, device_ids=list(range(num_gpus)))
    if ct_projector.fbp is not None:
        ct_projector.fbp = torch.nn.DataParallel(ct_projector.fbp, device_ids=list(range(num_gpus)))
    ct_projector_val.forward_projector = torch.nn.DataParallel(ct_projector_val.forward_projector, device_ids=list(range(num_gpus)))
    if ct_projector_val.fbp is not None:
        ct_projector_val.fbp = torch.nn.DataParallel(ct_projector_val.fbp, device_ids=list(range(num_gpus)))

for it, (grid, image) in enumerate(data_loader):
    grid = grid.to(device)
    image = image.to(device)  
    
    with torch.no_grad():
        projs = ct_projector.forward_project(image.transpose(1, 4).squeeze(1))
        val_projs = ct_projector_val.forward_project(image.transpose(1, 4).squeeze(1))

        image_low_resos, grid_low_resos = low_resolution_views(
            image, grid, low_reso_supervision_mode)
        projs_low_resos = []
        for image_low_reso in image_low_resos:
            projs_low_resos.append(ct_projector_low_reso.forward_project(
                image_low_reso.transpose(1, 4).squeeze(1)))
        # FBP is common input to both initialization methods.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fbp_started = time.perf_counter()
        fbp_recon = ct_projector.backward_project(projs)  # [bs, n, h, w] -> [bs, x, y, z]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fbp_seconds = time.perf_counter() - fbp_started

    # Data loading
    test_data = (grid, image)  # [bs, z, x, y, 1]
    train_data = (grid, projs)  # [bs, n, h, w]
    val_data = (grid, val_projs)  # [bs, val_n, h, w], held-out projection views

    if save_result_images:
        save_image_3d(test_data[1], slice_idx, os.path.join(image_directory, "test.png"))
        save_image_3d(train_data[1].transpose(2, 3).unsqueeze(-1), proj_idx, os.path.join(image_directory, "train.png"))
    
    with torch.no_grad():
        fbp_recon_ssim = compare_ssim(fbp_recon.squeeze().cpu().numpy(), test_data[1].transpose(1,4).squeeze().cpu().numpy(), channel_axis=-1, data_range=1.0)
        fbp_recon = fbp_recon.unsqueeze(1).transpose(1, 4)
        fbp_recon_psnr = - 10 * torch.log10(torch.mean((fbp_recon-test_data[1])**2))
    if save_result_images:
        save_image_3d(fbp_recon, slice_idx, os.path.join(image_directory, "fbp_recon_{:.4g}dB_ssim{:.4g}.png".format(fbp_recon_psnr.item(), fbp_recon_ssim)))

    # FBP preserves the original volume; SART-TV alone performs iterative refinement.
    sart_settings = prior_config['sart_tv']
    fbp_input = fbp_recon.detach()
    scientific_sources = {
        name: file_digest(path) for name, path in {
            'training': Path(__file__), 'prior': Path(__file__).with_name('prior.py'),
            'comparison': Path(__file__).with_name('comparison.py'),
            'model': _PROJECT_ROOT/'models/gaussian_model.py',
            'budget': _PROJECT_ROOT/'models/gaussian_budget.py',
            'data': _PROJECT_ROOT/'data.py', 'utils': _PROJECT_ROOT/'utils.py',
            'intensity': _PROJECT_ROOT/'gs_utils/Compute_intensity.py',
            'projection_protocol': _PROJECT_ROOT/'projection_protocol.py',
            'projector': Path(sys.modules['ct_protocol.odl_projector'].__file__),
            'geometry': Path(sys.modules['ct_protocol.geometry'].__file__),
            'projection_loss': Path(sys.modules['ct_protocol.training_loss'].__file__),
        }.items()}
    observed_digest = array_digest(projs.detach().cpu().numpy())
    reference_identity = dict(version=2, method='sart_tv', settings=sart_settings,
        protocol=protocol_record(), observed_sha256=observed_digest,
        fbp_sha256=array_digest(fbp_input[..., 0].cpu().numpy()),
        sources={name: scientific_sources[name] for name in ('prior', 'projector', 'geometry')})

    def build_sart_reference():
        reference = sart_tv(
            ct_projector, projs, fbp_input.transpose(1, 4).squeeze(1),
            sweeps=int(sart_settings['sweeps']),
            relaxation=float(sart_settings['relaxation']),
            tv_strength=float(sart_settings['tv_strength']),
            tv_steps=int(sart_settings['tv_steps']),
        )
        return reference.unsqueeze(1).transpose(1, 4)[..., 0].cpu().numpy()

    initial_array, initial_meta = initialize_volume(
        initialization_method, fbp_input[..., 0].cpu().numpy(),
        config.get('reference_cache', 'consensus_prior/results/reference_cache'),
        reference_identity, build_sart_reference)
    if tuple(initial_array.shape) != tuple(fbp_input.shape[:-1]):
        raise ValueError('Initializer does not match the reconstruction lattice')
    initial_recon = torch.from_numpy(initial_array).to(device).unsqueeze(-1).clone()
    np.save(os.path.join(output_directory, 'initial_volume.npy'),
            initial_array)
    if initialization_method == 'sart_tv':
        np.save(os.path.join(output_directory, 'sart_tv_initial.npy'), initial_array)
    consensus_prior = None
    consensus_preparation_seconds = 0.
    if consensus_enabled:
        preparation_started = time.perf_counter()
        own_reference = initial_recon[..., 0]
        if low_reso_supervision_mode == 'interleaved':
            initial_low_phases = [own_reference[:, i::2, j::2, k::2]
                                  for i in range(2) for j in range(2) for k in range(2)]
        else:
            initial_low_phases = [downsample_initial_volume(
                initial_recon, 'average_pool')[..., 0]] * 8
        consensus_prior = DualRegularizationConsensus(
            own_reference, initial_low_phases, consensus_settings)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        consensus_preparation_seconds = time.perf_counter()-preparation_started
        np.save(os.path.join(output_directory, 'consensus_reference.npy'), initial_array)

    def consensus_term(volume, step, resolution):
        if consensus_prior is None:
            return volume.new_zeros(())
        return consensus_prior.loss(volume, step, resolution)

    def consensus_state():
        return consensus_prior.state_dict() if consensus_prior is not None else None

    def reconstruction_state(namespace):
        state = dict(training_state(namespace), consensus_cache=consensus_state(),
                     initialization=initialization_info)
        if config.get('shared_regularizer'):
            state['shared_regularizer'] = config['shared_regularizer']
        growth = namespace.get('growth_comparison')
        if growth is not None:
            state['growth_comparison'] = growth.state_dict()
        return state

    with torch.no_grad():
        initial_eval = initial_recon.clamp(0, 1)
        initial_ray_mse = float((ct_projector.forward_project(
            initial_recon.transpose(1, 4).squeeze(1))-projs).square().mean())
        initialization_info = dict(design=DESIGN, method=initialization_method, seed=seed,
            consensus_enabled=consensus_enabled,
            reference_method=initialization_method if consensus_enabled else 'none',
            reference_sha256=initial_meta['sha256'] if consensus_enabled else None,
            initializer_cache_hit=initial_meta['cache_hit'],
            sart_tv_solver_seconds=initial_meta['calculation_seconds'],
            consensus_preparation_seconds=consensus_preparation_seconds,
            method_seconds=fbp_seconds + initial_meta['calculation_seconds'],
            observed_sha256=observed_digest, data_sha256=array_digest(image.cpu().numpy()),
            scientific_sources=scientific_sources,
            initial_sha256=initial_meta['sha256'],
            axis_order='B,Z,Y,X', evaluation_clamp=[0, 1],
            raw_min=float(initial_recon.min()), raw_max=float(initial_recon.max()),
            psnr_3d=get_psnr_3d_sax(initial_eval.squeeze(), image.squeeze()),
            ssim_3d=get_ssim_3d_sax(initial_eval.squeeze(), image.squeeze()),
            vol_mse=float((initial_eval-image).square().mean()), ray_mse=initial_ray_mse)
    write_json(os.path.join(output_directory, 'initialization.json'), initialization_info)
    append_jsonl(train_log_path, dict(event='initialization', **initialization_info))
    initialization_log = {f'initialization/{key}': initialization_info[key] for key in (
        'psnr_3d', 'ssim_3d', 'vol_mse', 'ray_mse', 'method_seconds',
        'sart_tv_solver_seconds', 'consensus_preparation_seconds')}
    wandb.log(dict(initialization_log, global_step=0), step=0)
    if save_result_images:
        save_image_3d(initial_eval, slice_idx, os.path.join(image_directory, 'initialization.png'))
    append_jsonl(train_log_path, dict(event='dual_regularization_consensus',
        enabled=consensus_enabled, settings=prior_config['consensus'] if consensus_enabled else None,
        reference_method=initialization_info['reference_method'],
        reference_sha256=initialization_info['reference_sha256']))

    # Setup Gaussian Model
    from models.gaussian_model import GaussianModel
    if config.get('ablation_diagnostics', False) or config.get('med_guidance', {}).get('enabled', False):
        import inspect
        loaded_model_path = os.path.realpath(inspect.getfile(GaussianModel))
        expected_model_path = os.path.realpath(os.path.join(_PROJECT_ROOT, 'models', 'gaussian_model.py'))
        if loaded_model_path != expected_model_path or getattr(GaussianModel, 'GUIDANCE_API_VERSION', None) != 1:
            raise RuntimeError('Training/model files are out of sync. Loaded GaussianModel from '
                f'{loaded_model_path}; expected the guidance-compatible model at {expected_model_path}. '
                'Upload models/gaussian_model.py from the copied project, then prepare a NEW ablation suite.')

    op = OptimizationParams()
    gaussians = GaussianModel(max_gaussians=config['max_gaussians'] if hard_gaussian_budget else None)

    fixed_count = int(config.get('fixed_gaussian_count', 0))
    # BEGIN GROWTH_COMPARISON_HOOK
    growth_comparison = None
    if config.get('growth_comparison_initialization'):
        from med_guidance.growth_comparison import GrowthComparison, validate_config, load_shared_regularizer
        from med_guidance.checkpoint import save_training_checkpoint, training_state
        validate_config(config)
    # END GROWTH_COMPARISON_HOOK
    if fixed_count:
        from med_guidance.frozen_volume_regularizer import validate_fixed_config, assert_fixed_count
        validate_fixed_config(config)
        from med_guidance.checkpoint import save_training_checkpoint, training_state, capture_rng

    fbp_recon_low_reso = downsample_initial_volume(
        initial_recon, initialization_downsample_mode)
    if fixed_count:
        # A 64^3 initialization lattice cannot contain 300000 distinct centers.
        # Preserve the selected initializer when choosing the full lattice.
        fbp_recon_low_reso = initial_recon.clone()
    # BEGIN GROWTH_COMPARISON_HOOK
    if config.get('growth_comparison_initialization') == 'full':
        fbp_recon_low_reso = initial_recon.clone()
    # END GROWTH_COMPARISON_HOOK
    

    # Re-seed after optional cache preparation so both treatments share the RNG stream.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gaussians.create_from_fbp(fbp_recon_low_reso.clone(), air_threshold=config['air_threshold'], ini_intensity=config['ini_intensity'],
                                ini_sigma=config['ini_sigma'], spatial_lr_scale=config['spatial_lr_scale'], num_samples=config['num_gaussian'],
                                start=config['start'])

    gaussians.training_setup(op)
    initialization_info['gaussian_parameter_sha256'] = array_digest(np.concatenate([
        getattr(gaussians, name).detach().cpu().numpy().reshape(-1)
        for name in ('_xyz', '_intensity', '_scaling', '_rotation')]))
    write_json(os.path.join(output_directory, 'initialization.json'), initialization_info)
    append_jsonl(train_log_path, dict(event='gaussian_initial_state',
        parameter_sha256=initialization_info['gaussian_parameter_sha256'],
        gaussian_count=len(gaussians.get_xyz), seed=seed))
    if fixed_count:
        assert_fixed_count(gaussians, fixed_count)

    # Diagnostics are opt-in; the original path keeps all three operations.
    gaussians.density_operations = config.get('density_operations', {})
    if config.get('ablation_diagnostics', False):
        import hashlib
        initial_hash = hashlib.sha256()
        for name in ('_xyz', '_intensity', '_scaling', '_rotation'):
            initial_hash.update(getattr(gaussians, name).detach().cpu().numpy().tobytes())
        append_jsonl(train_log_path, dict(event='initial_state', gaussian_count=len(gaussians.get_xyz),
                     parameter_sha256=initial_hash.hexdigest(), ablation_seed=config.get('ablation_seed')))

    base_non_xyz_lrs = {}
    for param_group in gaussians.optimizer.param_groups:
        if param_group.get("name") != "xyz":
            base_non_xyz_lrs[param_group["name"]] = float(param_group["lr"])

    resume_payload = None
    start_iteration = 0
    if opts.resume:
        if opts.resume_sha256:
            import hashlib
            checkpoint_hash = hashlib.sha256()
            with open(opts.resume, 'rb') as checkpoint_stream:
                for block in iter(lambda: checkpoint_stream.read(1024*1024), b''):
                    checkpoint_hash.update(block)
            if checkpoint_hash.hexdigest() != opts.resume_sha256:
                raise ValueError('Fork checkpoint digest mismatch')
            config['fork_checkpoint_sha256'] = opts.resume_sha256
        from med_guidance.checkpoint import load_training_checkpoint
        resume_payload = load_training_checkpoint(opts.resume, gaussians, op)
        previous_prior = resume_payload.get('config', {}).get('consensus_prior')
        if previous_prior != prior_config:
            raise ValueError('Resume consensus prior configuration mismatch')
        for key in ('initialization_method', 'consensus_reference', 'consensus_enabled',
                    'comparison_design', 'ablation_seed'):
            if resume_payload.get('config', {}).get(key) != config[key]:
                raise ValueError(f'Resume comparison mismatch: {key}')
        saved_initialization = resume_payload.get('training_state', {}).get('initialization', {})
        for key in ('reference_sha256', 'initial_sha256', 'gaussian_parameter_sha256',
                    'observed_sha256', 'data_sha256', 'scientific_sources'):
            if saved_initialization.get(key) != initialization_info[key]:
                raise ValueError(f'Resume comparison provenance mismatch: {key}')
        saved_consensus = resume_payload.get('training_state', {}).get('consensus_cache')
        if consensus_prior is not None:
            consensus_prior.load_state_dict(saved_consensus)
        elif saved_consensus is not None:
            raise ValueError('Consensus-disabled checkpoint cannot contain consensus state')
        if (use_unified_protocol
                and resume_payload.get('acquisition_protocol') != protocol_record()):
            raise ValueError(
                'Checkpoint uses a different CT acquisition; retrain with unified_ct_v2'
            )
        previous_initialization_mode = resolve_initialization_mode(resume_payload.get('config', {}))
        if previous_initialization_mode != initialization_downsample_mode:
            raise ValueError('Resume protocol mismatch for initialization_downsample_mode: '
                             f'{previous_initialization_mode} != {initialization_downsample_mode}')
        start_iteration = int(resume_payload.get('iteration', 0))
        if opts.fork_step is not None:
            if not opts.resume_sha256 or start_iteration != opts.fork_step or not resume_payload.get('rng_state'):
                raise ValueError('Fork needs matching checkpoint step, SHA256, optimizer and RNG state')
            append_jsonl(train_log_path, dict(event='fork_state', global_step=start_iteration,
                checkpoint_sha256=opts.resume_sha256, gaussian_count=len(gaussians.get_xyz)))
        for key in ('data', 'num_proj', 'img_size', 'proj_size', 'split_seed', 'val_proj_num',
                    'train_angle_protocol', 'low_reso_geometry_mode',
                    'low_reso_supervision_mode'):
            previous = resume_payload.get('config', {}).get(key, config.get(key))
            current = config.get(key)
            if isinstance(previous, (list, tuple)):
                previous, current = tuple(previous), tuple(current)
            if previous != current:
                raise ValueError(f'Resume protocol mismatch for {key}: {previous} != {current}')

    frozen_regularizer = None
    if fixed_count:
        assert_fixed_count(gaussians, fixed_count)
        if resume_payload is not None:
            for key in ('fixed_gaussian_count', 'fixed_budget_initialization', 'num_gaussian',
                        'max_gaussians', 'low_reso_stage', 'transition_iters', 'non_xyz_lr_decay_end',
                        'max_iter', 'frozen_gradient_fraction'):
                if resume_payload.get('config', {}).get(key) != config.get(key):
                    raise ValueError(f'Fixed-budget fork protocol mismatch: {key}')
        if opts.frozen_volume_prior:
            from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
            if opts.fork_step is None or not opts.resume_sha256:
                raise ValueError('Frozen volume regularization requires a verified common fork')
            frozen_regularizer = FrozenVolumeRegularizer(opts.frozen_volume_prior,
                opts.frozen_volume_prior_sha256, opts.resume_sha256, fixed_count,
                config.get('frozen_regularization_mode', 'none'), opts.fork_step,
                int(config.get('frozen_regularization_ramp', 200)))
            append_jsonl(train_log_path, dict(frozen_regularizer.evidence, global_step=start_iteration))
        elif opts.resume or config.get('frozen_regularization_mode', 'none') != 'none':
            raise ValueError('Every fixed-budget branch must load the shared frozen volume bundle')

    # BEGIN GROWTH_COMPARISON_HOOK
    if config.get('growth_comparison_initialization'):
        growth_comparison = GrowthComparison(gaussians, config,
            lambda event: append_jsonl(train_log_path, event), resume_payload)
        frozen_regularizer = load_shared_regularizer(config, opts, resume_payload, start_iteration)
        if frozen_regularizer is not None:
            append_jsonl(train_log_path, dict(frozen_regularizer.evidence, global_step=start_iteration))
    # END GROWTH_COMPARISON_HOOK
    if opts.gr_suite:
        from prior import LockedExternalAwTV
        frozen_regularizer = LockedExternalAwTV(Path(opts.gr_suite)/'shared_r.pt',
            config['shared_regularizer'], lambda event: append_jsonl(train_log_path, event))
        append_jsonl(train_log_path, dict(event='gr_locked_setup', global_step=0,
                                         binding=config['shared_regularizer']))
    guidance_manager = None
    if config.get('med_guidance', {}).get('enabled', False):
        from med_guidance.guidance_manager import GuidanceManager
        from med_guidance.checkpoint import checkpoint_extras, save_training_checkpoint, training_state
        guidance_manager = GuidanceManager(gaussians, config, output_directory, start_iteration)
        guidance_manager.bind_query_observations(grid, ct_projector, projs)
        if resume_payload is not None:
            guidance_manager.load_state_dict(resume_payload.get('med_guidance'), start_iteration)

    best_test_psnr = -float("inf")
    best_monitor_score = -float("inf")
    best_test_proj_psnr = -float("inf")
    best_test_proj_ssim = -float("inf")
    best_test_loss = float("inf")
    best_test_ssim = -float("inf")
    best_test_voxel_mse = float('inf')
    best_iteration = 0
    best_ckpt_path = os.path.join(checkpoint_directory, "best_model.pth")
    no_improve_count = 0
    last_test_ssim = float("nan")
    last_test_proj_ssim = float("nan")
    last_test_ssim_low_reso = float("nan")

    if resume_payload is not None and opts.fork_step is None:
        state = dict(resume_payload)
        state.update(resume_payload.get('training_state', {}))
        best_test_psnr = state.get('best_test_psnr', best_test_psnr)
        best_monitor_score = state.get('best_monitor_score', best_monitor_score)
        best_test_proj_psnr = state.get('best_test_proj_psnr', best_test_proj_psnr)
        best_test_proj_ssim = state.get('best_test_proj_ssim', best_test_proj_ssim)
        best_test_loss = state.get('best_test_loss', best_test_loss)
        best_test_ssim = state.get('best_test_ssim', best_test_ssim)
        best_test_voxel_mse = state.get('best_test_voxel_mse', best_test_voxel_mse)
        best_iteration = state.get('best_iteration', start_iteration)
        no_improve_count = state.get('no_improve_count', 0)
        early_stop_monitor.load_state_dict(state.get('early_stop_state', dict(
            best_score=best_monitor_score, bad_count=no_improve_count)))
        last_test_ssim = state.get('last_test_ssim', last_test_ssim)
        last_test_proj_ssim = state.get('last_test_proj_ssim', last_test_proj_ssim)
        last_test_ssim_low_reso = state.get('last_test_ssim_low_reso', last_test_ssim_low_reso)
        previous_best = state.get('best_ckpt_path', opts.resume)
        if os.path.isfile(previous_best) and os.path.abspath(previous_best) != os.path.abspath(best_ckpt_path):
            shutil.copy2(previous_best, best_ckpt_path)
            previous_directory = Path(previous_best).parent.parent
            for relative in ('best_volume.npy', 'images/best.png'):
                if (previous_directory/relative).is_file():
                    shutil.copy2(previous_directory/relative, Path(output_directory)/relative)
    if resume_payload is not None:
        from med_guidance.checkpoint import restore_rng
        restore_rng(resume_payload.get('rng_state'))

    densify_until_iter = int(config['densify_until_iter'])
    if freeze_densify_after_low_res:
        densify_until_iter = min(densify_until_iter, low_reso_stage)

    if guidance_manager is not None:
        densify_until_iter = guidance_manager.densify_until(densify_until_iter)

    # Train model
    stop_reason = 'max_iter'
    run_until = min(max_iter, int(config.get('stop_after_step', max_iter)))
    if not start_iteration < run_until or (opts.fork_step is not None and not opts.resume):
        raise ValueError('Invalid fork/run interval')
    for iteration in range(start_iteration, run_until):

        low_reso_index = iteration % len(grid_low_resos)

        if guidance_manager is not None:
            if guidance_manager.needs_snapshot(iteration):
                # Release previous-step graph/output references before optional VLM inference.
                train_output = train_projs = loss = train_output_low = train_projs_low = None
                low_loss = full_loss = test_output = test_output_low_reso = test_proj_output = None
                train_proj_mse = train_voxel_mse = None
            guidance_manager.on_iteration_begin(iteration, grid)

        gaussians.update_learning_rate(iteration)

        # Keep intensity/scaling/rotation steps smaller in late training.
        if non_xyz_lr_decay_end > non_xyz_lr_decay_start and iteration >= non_xyz_lr_decay_start:
            t = min(1.0, (iteration - non_xyz_lr_decay_start) / (non_xyz_lr_decay_end - non_xyz_lr_decay_start))
            decay_mult = non_xyz_lr_decay_factor ** t
            for param_group in gaussians.optimizer.param_groups:
                name = param_group.get("name")
                if name in base_non_xyz_lrs:
                    param_group["lr"] = base_non_xyz_lrs[name] * decay_mult

        if iteration < low_reso_stage:
            train_output = gaussians.grid_sample(grid_low_resos[low_reso_index])
            train_projs = ct_projector_low_reso.forward_project(train_output.transpose(1, 4).squeeze(1))
            train_proj_target = projs_low_resos[low_reso_index]
            train_voxel_target = image_low_resos[low_reso_index]
            loss = projection_loss_low(train_projs, train_proj_target) + config['tv_weight'] * tv_regularization(train_output)
            consensus_loss = consensus_term(train_output[..., 0], iteration, low_reso_index)
            loss = loss + consensus_loss
        elif transition_iters > 0 and iteration < (low_reso_stage + transition_iters):
            # Smoothly blend low-res objective into full-res objective around the stage switch.
            alpha = (iteration - low_reso_stage + 1) / transition_iters
            alpha = float(min(max(alpha, 0.0), 1.0))

            train_output_low = gaussians.grid_sample(grid_low_resos[low_reso_index])
            train_projs_low = ct_projector_low_reso.forward_project(train_output_low.transpose(1, 4).squeeze(1))
            low_loss = projection_loss_low(train_projs_low, projs_low_resos[iteration%8]) + config['tv_weight'] * tv_regularization(train_output_low)
            low_consensus_loss = consensus_term(train_output_low[..., 0], iteration, low_reso_index)
            low_loss = low_loss + low_consensus_loss

            train_output = gaussians.grid_sample(grid)
            train_projs = ct_projector.forward_project(train_output.transpose(1, 4).squeeze(1))
            full_loss = projection_loss_full(train_projs, projs) + config['tv_weight'] * tv_regularization(train_output)
            full_consensus_loss = consensus_term(train_output[..., 0], iteration, 'full')
            full_loss = full_loss + full_consensus_loss

            train_proj_target = projs
            train_voxel_target = image
            loss = (1.0 - alpha) * low_loss + alpha * full_loss
            consensus_loss = (1.0 - alpha) * low_consensus_loss + alpha * full_consensus_loss
        else:
            train_output = gaussians.grid_sample(grid)
            train_projs = ct_projector.forward_project(train_output.transpose(1, 4).squeeze(1))
            train_proj_target = projs
            train_voxel_target = image
            loss = projection_loss_full(train_projs, train_proj_target) + config['tv_weight'] * tv_regularization(train_output)
            consensus_loss = consensus_term(train_output[..., 0], iteration, 'full')
            loss = loss + consensus_loss

        regularization_contribution = float(consensus_loss.detach())
        if (guidance_manager is not None and iteration >= low_reso_stage
                and guidance_manager.config.regularization_mode != 'none'):
            regularization_loss = guidance_manager.regularization_loss(train_output[0,...,0], ct_projector, projs)
            full_fraction = alpha if transition_iters > 0 and iteration < low_reso_stage+transition_iters else 1.0
            loss = loss + full_fraction*regularization_loss
            regularization_contribution = float((full_fraction*regularization_loss).detach())

        if frozen_regularizer is not None and iteration >= low_reso_stage:
            regularization_loss = frozen_regularizer.loss(train_output[0,...,0], iteration)
            full_fraction = alpha if transition_iters > 0 and iteration < low_reso_stage+transition_iters else 1.0
            loss = loss + full_fraction*regularization_loss
            regularization_contribution = float((full_fraction*regularization_loss).detach())

        # 妫€鏌oss鏄惁涓篘aN鎴朓nf
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f'Nonfinite consensus objective at step {iteration+1}')

        loss.backward()

        if clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [gaussians._xyz, gaussians._intensity, gaussians._scaling, gaussians._rotation],
                max_norm=clip_grad_norm,
            )

        gaussians.optimizer.step()

        if guidance_manager is not None:
            guidance_manager.update_tracker()

        if config['do_density_control']:
            with torch.no_grad():
                # Densification
                regional_due = guidance_manager is not None and guidance_manager.regional_birth_due(iteration)
                full_budget_active = guidance_manager is not None and guidance_manager.full_budget_active(iteration)
                if (gaussians.get_xyz.shape[-2] < config['max_gaussians'] or regional_due or full_budget_active) and iteration < densify_until_iter:
                        if iteration > config['densify_from_iter'] and iteration % config['densification_interval'] == 0:
                            gaussians.densify_and_prune(config['max_grad'], config['min_intensity'], sigma_extent=config['sigma_extent'])
                            if config.get('ablation_diagnostics', False):
                                append_jsonl(train_log_path, dict(event='density_operation', iteration=iteration,
                                             global_step=iteration+1, **gaussians.last_density_stats))
                            if regional_due:
                                guidance_manager.regional_admission(grid, ct_projector, projs)
            
        gaussians.optimizer.zero_grad(set_to_none = True)    
        # BEGIN GROWTH_COMPARISON_HOOK
        if growth_comparison is not None:
            growth_comparison.observe(iteration+1)
        # END GROWTH_COMPARISON_HOOK

        if guidance_manager is not None:
            guidance_manager.on_iteration_end()

        if hard_gaussian_budget and len(gaussians.get_xyz) > config['max_gaussians']:
            raise RuntimeError('Gaussian hard limit exceeded')

        if fixed_count:
            assert_fixed_count(gaussians, fixed_count)

        # Compute training metrics (projection + 3D voxel domains)
        if (iteration + 1) % config['log_iter'] == 0:
            train_proj_mse = torch.mean((train_projs - train_proj_target) ** 2)
            train_proj_psnr = get_psnr_sax(train_projs, train_proj_target)
            train_voxel_mse = torch.mean((train_output - train_voxel_target) ** 2)
            train_voxel_psnr = get_psnr_3d_sax(
                train_output.squeeze(),
                train_voxel_target.squeeze(),
            )
            train_objective_loss = loss.item()

            print(
                "[Iteration: {}/{}] Train objective: {:.4g} | Train proj-psnr: {:.4g} | Train voxel-psnr: {:.4g}".format(
                    iteration + 1, max_iter, train_objective_loss, train_proj_psnr, train_voxel_psnr
                )
            )
            # Log training metrics to wandb
            train_log_payload = {
                "event": "train",
                "train/loss": float(train_objective_loss),
                "train/regularization_loss": regularization_contribution,
                "train/lr": float(gaussians.optimizer.param_groups[0]["lr"]),
                "train/proj_mse": float(train_proj_mse.item()),
                "train/proj_psnr": float(train_proj_psnr),
                "train/vol_mse": float(train_voxel_mse.item()),
                "train/psnr_3d": float(train_voxel_psnr),
                "train/gaussian_count": int(gaussians.get_xyz.shape[-2]),
                "global_step": int(iteration + 1),
            }
            if guidance_manager is not None and guidance_manager.config.phase >= 3:
                train_log_payload['train/gaussian_budget_cap'] = guidance_manager.gate.budget_cap(iteration)
                growth_event = guidance_manager.last_growth_event
                if growth_event is not None:
                    train_log_payload['train/last_density_net_added'] = growth_event['net_added']
                    train_log_payload['train/last_density_growth_allowance'] = growth_event['allowed_net_add']
                    train_log_payload['train/last_density_iteration'] = growth_event['iteration']
                regional_event = guidance_manager.last_regional_event
                if regional_event is not None:
                    for key in ('iteration', 'added', 'allowed', 'semantic_changed',
                                'projection_mse_before', 'predicted_projection_mse_after', 'intensity'):
                        if key in regional_event:
                            train_log_payload[f'train/last_regional_{key}'] = regional_event[key]
                full_budget_event = guidance_manager.last_full_budget_event
                if full_budget_event is not None:
                    for key in ('added', 'qualified_copies', 'fallback_copies', 'iteration'):
                        train_log_payload[f'train/last_full_budget_{key}'] = full_budget_event[key]
            wandb.log({k: v for k, v in train_log_payload.items() if k != "event"}, step=int(iteration + 1))
            append_jsonl(train_log_path, train_log_payload)
        # Compute validation metrics (projection + 3D voxel domains)
        if iteration == 0 or (iteration + 1) % config['val_iter'] == 0 or iteration + 1 == run_until:

            with torch.no_grad():
                if torch.cuda.is_available():
                    try:
                        torch.cuda.reset_peak_memory_stats()
                    except Exception:
                        pass
                recon_t0 = time.perf_counter()
                test_output_pre_clamp = gaussians.grid_sample(test_data[0])  # [bs, z, x, y, 3]
                test_output = torch.clamp(test_output_pre_clamp, 0.0, 1.0)
                test_voxel_mse = torch.mean((test_output - test_data[1])**2)
                test_loss = 0.5 * test_voxel_mse
                test_psnr = get_psnr_3d_sax(
                    test_output.squeeze(),
                    test_data[1].squeeze(),
                )
                test_loss = test_loss.item()

                test_proj_output = ct_projector_val.forward_project(test_output.transpose(1, 4).squeeze(1))
                test_proj_mse = torch.mean((test_proj_output - val_projs) ** 2)
                test_proj_psnr = get_psnr_sax(test_proj_output, val_projs)
                if ((iteration + 1) % ssim_iter == 0 or iteration == 0
                        or iteration + 1 == run_until or test_psnr > best_test_psnr):
                    test_ssim = get_ssim_3d_sax(
                        test_output.squeeze(),
                        test_data[1].squeeze(),
                    )
                    test_proj_ssim = projection_ssim_mean(test_proj_output, val_projs, data_range=1.0)
                    test_proj_lpips = projection_lpips_mean(test_proj_output, val_projs)
                    last_test_ssim = float(test_ssim)
                    last_test_proj_ssim = float(test_proj_ssim)
                else:
                    test_ssim = last_test_ssim
                    test_proj_ssim = last_test_proj_ssim
                    test_proj_lpips = float("nan")
                recon_t1 = time.perf_counter()
                test_reconstruction_time_sec = float(max(0.0, recon_t1 - recon_t0))
                test_peak_memory_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else float("nan")

                if eval_low_res_metrics:
                    test_output_low_reso = torch.clamp(
                        gaussians.grid_sample(grid_low_resos[low_reso_index]), 0.0, 1.0
                    )  # [bs, z, x, y, 3]
                    test_voxel_mse_low_reso = torch.mean((test_output_low_reso - image_low_resos[low_reso_index])**2)
                    test_loss_low_reso = 0.5 * test_voxel_mse_low_reso
                    test_psnr_low_reso = get_psnr_3d_sax(
                        test_output_low_reso.squeeze(),
                        image_low_resos[low_reso_index].squeeze(),
                    )
                    test_loss_low_reso = test_loss_low_reso.item()
                    if (iteration + 1) % ssim_iter == 0 or iteration == 0:
                        test_ssim_low_reso = get_ssim_3d_sax(
                            test_output_low_reso.squeeze(),
                            image_low_resos[low_reso_index].squeeze(),
                        )
                        last_test_ssim_low_reso = float(test_ssim_low_reso)
                    else:
                        test_ssim_low_reso = last_test_ssim_low_reso
                else:
                    test_loss_low_reso = float('nan')
                    test_psnr_low_reso = float('nan')
                    test_ssim_low_reso = float('nan')

            if save_result_images and (iteration == 0 or (iteration + 1) % config['image_save_iter'] == 0):
                save_image_3d_comparison(
                    test_output,
                    test_data[1],
                    slice_idx,
                    os.path.join(
                        image_directory,
                        "slice_show_row1_gt_row2_pred_iter_{}_{:.4g}dB_ssim{:.4g}.png".format(
                            iteration + 1,
                            test_psnr,
                            test_ssim,
                        ),
                    ),
                )
                save_image_3d_comparison(
                    test_output,
                    test_data[1],
                    slice_idx,
                    os.path.join(image_directory, "slice_show_row1_gt_row2_pred.png"),
                )
                panel_count = int(val_proj_num)
                Image.fromarray(
                    make_reconstruction_xyz_gt_pred_panel(test_output, test_data[1], count=panel_count)
                ).save(os.path.join(image_directory, "reconstruction_xyz_gt_pred.png"))
                Image.fromarray(
                    make_reconstruction_xyz_error_panel(test_output, test_data[1], count=panel_count)
                ).save(os.path.join(image_directory, "reconstruction_xyz_abs_error.png"))
                Image.fromarray(
                    make_novel_view_gt_pred_panel(test_proj_output, val_projs)
                ).save(os.path.join(image_directory, "novel_view_synthesis_gt_pred.png"))
                Image.fromarray(
                    make_novel_view_error_panel(test_proj_output, val_projs)
                ).save(os.path.join(image_directory, "novel_view_synthesis_abs_error.png"))

            print(
                "[Iteration: {}/{}] Val voxel-psnr: {:.4g} | Val proj-psnr: {:.4g}".format(
                    iteration + 1, max_iter, test_psnr, test_proj_psnr
                )
            )

            test_log_payload = {
                "event": "test",
                "test/loss": float(test_loss),
                "test/proj_mse": float(test_proj_mse.item()),
                "test/proj_psnr": float(test_proj_psnr),
                "test/proj_ssim": float(test_proj_ssim),
                "test/proj_lpips": float(test_proj_lpips),
                "test/vol_mse": float(test_voxel_mse.item()),
                "test/psnr_3d": float(test_psnr),
                "test/ssim_3d": float(test_ssim),
                "test/reconstruction_time_sec": float(test_reconstruction_time_sec),
                "test/peak_memory_mb": float(test_peak_memory_mb),
                "test/gaussian_count": int(gaussians.get_xyz.shape[-2]),
                "train/no_improve_count": int(no_improve_count),
                "data/image_size_z": int(config["img_size"][0]),
                "data/image_size_y": int(config["img_size"][1]),
                "data/image_size_x": int(config["img_size"][2]),
                "data/nview": int(config["num_proj"]),
                "data/val_nview": int(val_proj_num),
                "eval/projection_eval_protocol": projection_eval_protocol["projection_eval_protocol"],
                "global_step": int(iteration + 1),
            }
            wandb.log({k: v for k, v in test_log_payload.items() if k != "event"}, step=int(iteration + 1))
            append_jsonl(train_log_path, test_log_payload)

            monitor_score = float(test_psnr)
            should_stop = early_stop_monitor.update(monitor_score, iteration + 1)
            early_stop_state = early_stop_monitor.state_dict()
            no_improve_count = early_stop_monitor.bad_count
            monitor_log_payload = {
                    "event": "monitor",
                    "train/monitor_score": float(monitor_score),
                    "global_step": int(iteration + 1),
            }
            wandb.log({k: v for k, v in monitor_log_payload.items() if k != "event"}, step=int(iteration + 1))
            append_jsonl(train_log_path, monitor_log_payload)
            # Save the true best evaluated checkpoint even when its gain is
            # smaller than the minimum delta used to reset stopping patience.
            improved = monitor_score > best_test_psnr
            if improved:
                best_monitor_score = float(monitor_score)
                best_test_psnr = float(test_psnr)
                best_test_proj_psnr = float(test_proj_psnr)
                best_test_proj_ssim = float(test_proj_ssim)
                best_test_loss = float(test_loss)
                best_test_voxel_mse = float(test_voxel_mse.item())
                if np.isfinite(test_ssim):
                    best_test_ssim = float(test_ssim)
                best_iteration = iteration + 1
                np.save(os.path.join(output_directory, 'best_volume.npy'),
                        test_output[..., 0].detach().cpu().numpy())
                if save_result_images:
                    save_image_3d(test_output, slice_idx, os.path.join(image_directory, 'best.png'))

                torch.save(
                    {
                        "acquisition_protocol": (protocol_record() if use_unified_protocol else None),
                        "iteration": best_iteration,
                        "best_monitor_score": best_monitor_score,
                        "best_test_proj_psnr": best_test_proj_psnr,
                        "best_test_proj_ssim": best_test_proj_ssim,
                        "best_test_psnr": best_test_psnr,
                        "best_test_loss": best_test_loss,
                        "best_test_ssim": best_test_ssim,
                        "best_test_voxel_mse": best_test_voxel_mse,
                        "early_stop_state": early_stop_state,
                        "eval_protocol": projection_eval_protocol,
                        "model_args": gaussians.capture(),
                        "config": config,
                        **(checkpoint_extras(guidance_manager, locals()) if guidance_manager is not None else {}),
                        'training_state': reconstruction_state(locals()),
                        'rng_state': capture_rng(),
                    },
                    best_ckpt_path,
                )
                best_metrics_payload = {
                    "status": "running",
                    "selection_metric": "test/psnr_3d",
                    "best_iteration": int(best_iteration),
                    "best_checkpoint": str(best_ckpt_path),
                    "test/best_monitor_score": float(best_monitor_score),
                    "test/best_proj_psnr": float(best_test_proj_psnr),
                    "test/best_proj_ssim": float(best_test_proj_ssim),
                    "test/best_psnr_3d": float(best_test_psnr),
                    "test/best_loss": float(best_test_loss),
                    "test/best_ssim_3d": float(best_test_ssim),
                    "test/best_vol_mse": float(best_test_voxel_mse),
                    "proj_psnr": float(best_test_proj_psnr),
                    "proj_ssim": float(best_test_proj_ssim),
                    "psnr_3d": float(best_test_psnr),
                    "ssim_3d": float(best_test_ssim),
                    "best_psnr_3d": float(best_test_psnr),
                    "projection_eval_protocol": projection_eval_protocol["projection_eval_protocol"],
                    "acquisition_protocol": (protocol_record() if use_unified_protocol else None),
                    "val_proj_views": int(val_proj_num),
                    "split_seed": int(split_seed),
                    "output_directory": str(output_directory),
                    "config_path": str(opts.config),
                }
                write_json(best_metrics_path, best_metrics_payload)
                append_jsonl(train_log_path, {"event": "best_update", **best_metrics_payload, "global_step": int(iteration + 1)})

            best_log_payload = {
                    "event": "best_state",
                    "train/best_monitor_score": float(best_monitor_score),
                    "train/best_proj_psnr": float(best_test_proj_psnr),
                    "train/best_proj_ssim": float(best_test_proj_ssim),
                    "train/best_psnr_3d": float(best_test_psnr),
                    "train/best_loss": float(best_test_loss),
                    "train/best_ssim_3d": float(best_test_ssim),
                    "train/best_iteration": int(best_iteration),
                    "train/no_improve_count": int(no_improve_count),
                    "global_step": int(iteration + 1),
            }
            wandb.log({k: v for k, v in best_log_payload.items() if k != "event"}, step=int(iteration + 1))
            append_jsonl(train_log_path, best_log_payload)

            if should_stop:
                stop_reason = 'early_stop'
                append_jsonl(train_log_path, dict(event='early_stop', global_step=iteration + 1,
                    patience=early_stop_patience, min_delta=early_stop_min_delta,
                    start_step=early_stop_start_iter, no_improve_count=no_improve_count))
                save_training_checkpoint(os.path.join(checkpoint_directory, 'last_model.pth'),
                    gaussians, iteration + 1, config, guidance_manager,
                    reconstruction_state(locals()))
                print(
                    f"Early stop at iter {iteration + 1}: no voxel-PSNR improvement for "
                    f"{no_improve_count} validations (patience={early_stop_patience})."
                )
                break

        checkpoint_interval = guidance_manager.config.checkpoint_interval if guidance_manager is not None else int(config.get('checkpoint_interval', 1000))
        if (iteration + 1) % checkpoint_interval == 0 or iteration + 1 == run_until:
            save_training_checkpoint(os.path.join(checkpoint_directory, 'last_model.pth'),
                gaussians, iteration + 1, config, guidance_manager,
                reconstruction_state(locals()))

    # BEGIN GROWTH_COMPARISON_HOOK
    if growth_comparison is not None:
        append_jsonl(train_log_path, dict(growth_comparison.evidence(), global_step=iteration+1))
    # END GROWTH_COMPARISON_HOOK
    if fixed_count:
        append_jsonl(train_log_path, dict(event='fixed_budget_verified', global_step=iteration+1,
            gaussian_count=fixed_count, checks=run_until-start_iteration,
            initial_full_resolution_fbp=True, density_control=False))
        if config.get('export_frozen_volume_prior', False):
            from med_guidance.frozen_volume_regularizer import prepare_bundle, save_bundle
            if opts.resume or iteration+1 != config.get('frozen_fork_step'):
                raise ValueError('Frozen features must be exported at the designated warmup checkpoint')
            with torch.no_grad():
                frozen_volume = gaussians.grid_sample(grid)[0,...,0].detach()
            frozen_bundle = prepare_bundle(frozen_volume, ct_projector, projs,
                os.path.join(checkpoint_directory, 'last_model.pth'), iteration+1, fixed_count,
                float(config.get('frozen_gradient_fraction', .1)))
            save_bundle(os.path.join(checkpoint_directory, 'frozen_volume_prior.pt'), frozen_bundle)
            append_jsonl(train_log_path, dict(event='frozen_features_exported',
                global_step=iteration+1, **frozen_bundle['metadata']))
            del frozen_bundle, frozen_volume

    # Flush the last partial logging window on an early stop (e.g. step 7500
    # with log_iter=200), so execution evidence includes every density event.
    if guidance_manager is not None and (iteration + 1) % config['log_iter']:
        guidance_manager.logger.metrics(guidance_manager.tracker, guidance_manager.config, iteration,
            guidance_manager.gate.pop_counters(), guidance_manager.recycle_counts)

    np.save(os.path.join(output_directory, 'final_volume.npy'),
            test_output[..., 0].detach().cpu().numpy())
    if save_result_images:
        save_image_3d(test_output, slice_idx, os.path.join(image_directory, 'final.png'))
    final_metrics = dict(step=int(iteration+1), psnr_3d=float(test_psnr),
        ssim_3d=float(test_ssim), vol_mse=float(test_voxel_mse))
    final_best_payload = {
        "status": "completed",
        "stop_reason": stop_reason,
        "stopped_iteration": int(iteration + 1),
        "max_iter": int(max_iter),
        "selection_scope": "same_volume_gt_oracle",
        "selection_metric": "test/psnr_3d",
        "best_iteration": int(best_iteration),
        "best_checkpoint": str(best_ckpt_path),
        "test/best_monitor_score": float(best_monitor_score),
        "test/best_proj_psnr": float(best_test_proj_psnr),
        "test/best_proj_ssim": float(best_test_proj_ssim),
        "test/best_psnr_3d": float(best_test_psnr),
        "test/best_loss": float(best_test_loss),
        "test/best_ssim_3d": float(best_test_ssim),
        "test/best_vol_mse": float(best_test_voxel_mse),
        "test_proj_psnr": float(best_test_proj_psnr),
        "test_proj_ssim": float(best_test_proj_ssim),
        "test_psnr_3d": float(best_test_psnr),
        "test_ssim_3d": float(best_test_ssim),
        "proj_psnr": float(best_test_proj_psnr),
        "proj_ssim": float(best_test_proj_ssim),
        "psnr_3d": float(best_test_psnr),
        "ssim_3d": float(best_test_ssim),
        "best_psnr_3d": float(best_test_psnr),
        "projection_eval_protocol": projection_eval_protocol["projection_eval_protocol"],
        "acquisition_protocol": (protocol_record() if use_unified_protocol else None),
        "val_proj_views": int(val_proj_num),
        "split_seed": int(split_seed),
        "eval_protocol": projection_eval_protocol,
        "output_directory": str(output_directory),
        "config_path": str(opts.config),
        "initialization": initialization_info,
        "shared_regularizer": config.get('shared_regularizer'),
        "final_metrics": final_metrics,
    }
    train_summary_payload = {
        **final_best_payload,
        "run_name": str(run_folder_name),
        "config": config,
        "files": {
            "best_metrics": str(best_metrics_path),
            "train_log": str(train_log_path),
            "summary": str(summary_path),
            "best_checkpoint": str(best_ckpt_path),
            "config_copy": str(os.path.join(output_directory, "config.yaml")),
        },
    }
    write_json(best_metrics_path, final_best_payload)
    write_json(summary_path, train_summary_payload)
    append_jsonl(train_log_path, {"event": "run_end", **final_best_payload})
    wandb.run.summary.update(
        {
            "test/best_monitor_score": float(best_monitor_score),
            "test/best_proj_psnr": float(best_test_proj_psnr),
            "test/best_proj_ssim": float(best_test_proj_ssim),
            "test/best_psnr_3d": float(best_test_psnr),
            "test/best_loss": float(best_test_loss),
            "test/best_ssim_3d": float(best_test_ssim),
            "train/best_iteration": int(best_iteration),
            "train/best_ckpt_path": str(best_ckpt_path),
            "run/best_metrics_path": str(best_metrics_path),
            "run/train_log_path": str(train_log_path),
            "run/summary_path": str(summary_path),
        }
    )

wandb.finish()
