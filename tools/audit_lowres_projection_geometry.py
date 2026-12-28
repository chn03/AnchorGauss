"""Audit the current low-resolution supervision and projection geometry.

This tool is read-only: it reproduces target construction but never trains or
changes a checkpoint. Run it in the same CUDA/ODL/ASTRA environment as 3DGR.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tensor_metrics(pred, ref, epsilon=1.0e-12):
    import torch
    pred, ref = pred.detach().float(), ref.detach().float()
    diff = pred - ref
    mse = float(diff.square().mean().item())
    ref_range = float((ref.max() - ref.min()).item())
    relative_l2 = float(torch.linalg.vector_norm(diff).item()
                        / max(torch.linalg.vector_norm(ref).item(), epsilon))
    pred_flat, ref_flat = pred.reshape(-1), ref.reshape(-1)
    pred_centered = pred_flat - pred_flat.mean()
    ref_centered = ref_flat - ref_flat.mean()
    correlation = float((pred_centered * ref_centered).sum().item() /
        max(torch.linalg.vector_norm(pred_centered).item()
            * torch.linalg.vector_norm(ref_centered).item(), epsilon))
    psnr = float('inf') if mse == 0 else float(-10.0 * torch.log10(
        torch.tensor(mse / max(ref_range * ref_range, epsilon))).item())
    return dict(mse=mse, relative_l2=relative_l2, correlation=correlation,
                psnr_db=psnr, pred_mean=float(pred.mean().item()),
                ref_mean=float(ref.mean().item()))


def phase_coordinate_audit(grid):
    import torch
    rows = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                phase = grid[i::2, j::2, k::2]
                axes = [torch.linspace(0, 1, steps=size, device=phase.device, dtype=phase.dtype)
                        for size in phase.shape[:3]]
                ideal = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1)
                rows.append(dict(
                    phase=[i, j, k],
                    coordinate_min=[float(v) for v in phase.amin((0, 1, 2)).tolist()],
                    coordinate_max=[float(v) for v in phase.amax((0, 1, 2)).tolist()],
                    coordinate_mean=[float(v) for v in phase.mean((0, 1, 2)).tolist()],
                    max_abs_delta_from_full_extent_grid=float((phase - ideal).abs().max().item()),
                    rms_delta_from_full_extent_grid=float(torch.sqrt((phase - ideal).square().mean()).item()),
                ))
    return rows


def geometry_record(projector):
    import numpy as np
    param = projector.forward_projector.param.param
    geometry = projector.forward_projector.ray_trafo.geometry
    try:
        angles = np.asarray(geometry.angles, dtype=np.float64).reshape(-1)
    except Exception:
        angles = np.asarray(geometry.motion_partition.grid.coord_vectors[0], dtype=np.float64).reshape(-1)
    keys = ('nx', 'ny', 'nz', 'sx', 'sy', 'sz', 'nh', 'nw', 'sh', 'sw', 'dso', 'dde')
    return dict(
        parameters={key: float(param[key]) for key in keys},
        resolution=float(projector.forward_projector.reso),
        start_boundary_rad=float(param['start_angle']),
        end_boundary_rad=float(param['end_angle']),
        sampled_angles_rad=[float(value) for value in angles.tolist()],
        sampled_angles_deg=[float(value) for value in np.rad2deg(angles).tolist()],
    )


def json_safe(value):
    import math
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/abdomen_6.yaml'))
    parser.add_argument('--output', type=Path,
                        default=Path('results/projection_geometry_audit_s2027'))
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    import numpy as np
    import torch
    import torch.nn.functional as F
    import yaml
    root = ROOT
    config_path = args.config if args.config.is_absolute() else root / args.config
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    data_path = Path(config['img_path'])
    if not data_path.is_absolute():
        data_path = root / data_path
    with np.load(data_path) as archive:
        archive_keys = list(archive.files)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required by the current ODL/ASTRA projector')
    from data import ImageDataset_3D
    from projection_protocol import (configured_midpoint_angles, configured_start_angles,
                                     make_conebeam_projector)
    dataset = ImageDataset_3D(str(data_path), config['img_size'])
    grid, image = dataset[0]
    grid_batched = grid.unsqueeze(0).cuda()
    image = image.unsqueeze(0).cuda()
    image_size = tuple(int(value) for value in config['img_size'])
    low_size = tuple(value // 2 for value in image_size)

    train_angle_protocol = str(config.get('train_angle_protocol', 'legacy'))
    low_geometry_mode = str(config.get('low_reso_geometry_mode', 'legacy'))
    low_supervision_mode = str(config.get('low_reso_supervision_mode', 'interleaved'))
    configured_start_deg = float(config.get('startAngle', config.get('start_angle_deg', 0.0)))
    configured_total_deg = float(config.get('totalAngle', config.get('total_angle_deg', 180.0)))
    train_angles = None
    if train_angle_protocol == 'configured_start':
        train_angles = configured_start_angles(
            config['num_proj'], configured_start_deg, configured_total_deg)
    elif train_angle_protocol == 'configured_midpoint':
        train_angles = configured_midpoint_angles(
            config['num_proj'], configured_start_deg, configured_total_deg)
    elif train_angle_protocol != 'legacy':
        raise ValueError(f'Unknown train_angle_protocol: {train_angle_protocol}')

    full_projector = make_conebeam_projector(
        image_size, config['proj_size'], config['num_proj'], view_angles=train_angles,
        geometry_mode='legacy')
    low_projector = make_conebeam_projector(
        low_size, config['proj_size'], config['num_proj'], view_angles=train_angles,
        geometry_mode=low_geometry_mode, reference_image_size=image_size)
    with torch.no_grad():
        full_projection = full_projector.forward_project(image.transpose(1, 4).squeeze(1))
        canonical = F.avg_pool3d(image.permute(0, 4, 1, 2, 3), kernel_size=2, stride=2)
        canonical = canonical.permute(0, 2, 3, 4, 1)
        canonical_projection = low_projector.forward_project(canonical.transpose(1, 4).squeeze(1))
        phase_rows, phase_projections = [], []
        phase_number = 0
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    phase_volume = image[:, i::2, j::2, k::2, :]
                    phase_projection = low_projector.forward_project(
                        phase_volume.transpose(1, 4).squeeze(1))
                    phase_projections.append(phase_projection)
                    phase_rows.append(dict(
                        phase=[i, j, k],
                        iteration_mod_8=phase_number,
                        volume_vs_average_pool=tensor_metrics(phase_volume, canonical),
                        projection_vs_full=tensor_metrics(phase_projection, full_projection),
                        projection_vs_average_pool=tensor_metrics(phase_projection, canonical_projection),
                    ))
                    phase_number += 1
        phase_stack = torch.stack(phase_projections)
        phase_mean = phase_stack.mean(0)
        phase_projection_dispersion = dict(
            mean_pointwise_std=float(phase_stack.std(0).mean().item()),
            max_pointwise_std=float(phase_stack.std(0).max().item()),
            mean_projection_vs_full=tensor_metrics(phase_mean, full_projection),
        )

    full_geometry = geometry_record(full_projector)
    low_geometry = geometry_record(low_projector)
    geometry_keys = ('sx', 'sy', 'sz', 'sh', 'sw', 'dso', 'dde')
    extent_match = all(abs(full_geometry['parameters'][key] - low_geometry['parameters'][key]) < 1e-5
                       for key in geometry_keys)
    if train_angle_protocol == 'configured_midpoint':
        expected_train_angles = configured_midpoint_angles(
            config['num_proj'], configured_start_deg, configured_total_deg)
    else:
        expected_train_angles = configured_start_angles(
            config['num_proj'], configured_start_deg, configured_total_deg)
    actual_train_angles = np.asarray(full_geometry['sampled_angles_rad'], dtype=np.float32)
    angle_config_applied = (actual_train_angles.shape == expected_train_angles.shape
                            and np.allclose(actual_train_angles, expected_train_angles,
                                            atol=1e-6, rtol=0.0))
    coordinate_rows = phase_coordinate_audit(grid)
    report = dict(
        status='complete',
        config=str(config_path),
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        data=str(data_path),
        data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        archive_keys=archive_keys,
        projection_targets=dict(
            source='generated_online_from_normalized_reference_volume',
            stored_projection_arrays=[key for key in archive_keys if key != 'data'],
        ),
        shapes=dict(full_volume=list(image.shape), full_projection=list(full_projection.shape),
                    low_volume=list(canonical.shape), low_projection=list(canonical_projection.shape)),
        configured_angles=dict(start_deg=configured_start_deg, total_deg=configured_total_deg),
        selected_protocol=dict(train_angle_protocol=train_angle_protocol,
                               low_reso_geometry_mode=low_geometry_mode,
                               low_reso_supervision_mode=low_supervision_mode),
        train_angle_config_applied=bool(angle_config_applied),
        full_geometry=full_geometry,
        low_geometry=low_geometry,
        low_full_physical_extent_match=bool(extent_match),
        phase_coordinates=coordinate_rows,
        max_phase_coordinate_deviation=max(row['max_abs_delta_from_full_extent_grid']
                                           for row in coordinate_rows),
        average_pool_projection_vs_full=tensor_metrics(canonical_projection, full_projection),
        phase_projection_dispersion=phase_projection_dispersion,
        phases=phase_rows,
    )
    report = json_safe(report)
    (output / 'geometry_audit.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

    lines = [
        '# Low-resolution supervision and projection geometry audit', '',
        f'- Projection targets: `{report["projection_targets"]["source"]}`',
        f'- Arrays stored in NPZ: `{", ".join(archive_keys)}`',
        f'- Selected protocol: `{report["selected_protocol"]}`',
        f'- Configured angle range: start={configured_start_deg:g}°, total={configured_total_deg:g}°',
        f'- Actual train sampled angles: `{full_geometry["sampled_angles_deg"]}`',
        f'- Configured train angle protocol applied: `{angle_config_applied}`',
        f'- Full/low physical extent matched: `{extent_match}`',
        f'- Maximum phase-coordinate deviation: `{report["max_phase_coordinate_deviation"]:.9f}`',
        '', '## Projection comparison', '',
        '| Target | Relative L2 vs full | Correlation | PSNR (dB) |',
        '|---|---:|---:|---:|',
    ]
    canonical_metrics = report['average_pool_projection_vs_full']
    lines.append('| Average-pool low-resolution | {:.6f} | {:.6f} | {:.4f} |'.format(
        canonical_metrics['relative_l2'], canonical_metrics['correlation'], canonical_metrics['psnr_db']))
    for row in report['phases']:
        item = row['projection_vs_full']
        lines.append('| Phase {} | {:.6f} | {:.6f} | {:.4f} |'.format(
            ''.join(str(value) for value in row['phase']), item['relative_l2'],
            item['correlation'], item['psnr_db']))
    lines += ['', '## Interpretation guardrails', '',
        '- The audit checks internal numerical consistency; synthetic projections do not validate real scanner geometry.',
        '- Eight decimated phases are different shifted lattices. A common low-resolution projector does not encode those shifts.',
        '- Do not change the training protocol until this report and the reconstructed slices have been reviewed.', '']
    (output / 'geometry_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Report: {output / "geometry_audit.md"}')
    print(f'JSON: {output / "geometry_audit.json"}')


if __name__ == '__main__':
    main()
