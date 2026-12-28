"""Fresh MedGemma module ablations anchored to the current sibling 3DGR configs.

prepare/report need NumPy and PyYAML only. No historical checkpoints are reused.
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT.parent
sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(ROOT))
import ct_protocol
from ct_protocol import PROTOCOL_ID, angle_arrays, protocol_record
from med_guidance.guidance_config import GuidanceConfig
from tools import ablate_architecture as arch

PROTOCOL_ROOT = Path(ct_protocol.__file__).resolve().parent
SCENES = ('abdomen', 'chest', 'foot', 'head', 'jaw', 'pelvis')
ARMS = {
    'V0_3dgr': (None, 'Current v2 3DGR, native gradient-ranked hard cap'),
    'V1_capacity': ('V0_3dgr', 'Stable clone admissions, zero split quota; same cap and schedule'),
    'V2_temporal': ('V1_capacity', 'Temporal gradient EMA allocation priority'),
    'V3_structure': ('V2_temporal', 'Add reconstructed-volume structure priority'),
    'V4_observe': ('V3_structure', 'MedGemma inference only, preserve training RNG'),
    'V5_full': ('V4_observe', 'Add semantic allocation priority only'),
    'V6_no_temporal': ('V5_full', 'Remove temporal priority from full method'),
    'V7_no_structure': ('V5_full', 'Remove structure priority from full method'),
}


def source_path(path):
    """Record paths relative to the training project, including sibling data."""
    path = Path(path).resolve()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:  # Windows baseline on another drive.
        return path.as_posix()


def resolve_baseline_root(explicit=None, project_root=None, scenes=('abdomen',), views=(6,)):
    """Support both nested local workspaces and independent sibling checkouts."""
    project = Path(project_root or ROOT).resolve()
    required = ['train_ct_recon.py', 'models/gaussian_model.py',
                'models/gaussian_budget.py', 'data.py', 'utils.py']
    required += [f'configs/{scene}_{view}.yaml' for scene in scenes for view in views]
    explicit = explicit or os.environ.get('BASELINE_ROOT')
    candidates = ([Path(explicit).expanduser().resolve()] if explicit else
                  [project.parent, project.parent/'3DGR-CT'])
    matches, diagnostics = [], []
    for candidate in candidates:
        if candidate == project or (candidate/'med_guidance').is_dir():
            diagnostics.append(f'{candidate}: this is the MedGemma copy, not the native 3DGR baseline')
            continue
        missing = [name for name in required if not (candidate/name).is_file()]
        if missing:
            diagnostics.append(f'{candidate}: missing {", ".join(missing)}')
        else:
            matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError('Multiple native 3DGR baselines found: ' + ', '.join(map(str, matches))
            + '; select one with --baseline-root or BASELINE_ROOT')
    raise FileNotFoundError('Native v2 3DGR baseline not found. Set --baseline-root or BASELINE_ROOT '
        'to the directory containing its train_ct_recon.py, models and configs.\n'
        + '\n'.join(diagnostics))


def make_configs(base, seed=2027, model_path=GuidanceConfig.model_path,
                 model_python='', inference_slots=1, save_images=False):
    if base.get('acquisition_protocol') != 'unified_ct_v2' or PROTOCOL_ID != 'unified_ct_v2':
        raise ValueError('This design requires the current unified_ct_v2 baseline')
    cfg = copy.deepcopy(base)
    angle_arrays(cfg['num_proj'], cfg.get('val_proj_num'), cfg.get('split_seed', 2026),
                 cfg.get('startAngle', 0), cfg.get('totalAngle', 180), cfg.get('randomAngle', False))
    if not 0 < int(cfg['num_gaussian']) <= int(cfg['max_gaussians']) <= 300000:
        raise ValueError('Expected initial count <= hard budget <= 300000')
    # Materialize the CURRENT native trainer defaults, not old ablation defaults.
    for key, value in dict(early_stop_patience=20, early_stop_min_delta=.001,
            early_stop_start_iter=0, freeze_densify_after_low_res=True,
            transition_iters=1000, projection_loss_normalization='voxel',
            non_xyz_lr_decay_start=cfg['low_reso_stage'],
            non_xyz_lr_decay_end=cfg['max_iter'], non_xyz_lr_decay_factor=.2,
            clip_grad_norm=1.).items():
        cfg.setdefault(key, value)
    cfg.update(gaussian_budget_policy='hard_cap', acquisition_protocol_record=protocol_record(),
        train_angle_protocol=PROTOCOL_ID, low_reso_geometry_mode=PROTOCOL_ID,
        low_reso_supervision_mode='interleaved', initialization_downsample_mode='interleaved',
        ablation_seed=seed, ablation_diagnostics=True, save_result_images=save_images,
        ssim_iter=cfg['val_iter'], density_operations=dict(clone=True, split=True, prune=True))
    stop = min(cfg['densify_until_iter'], cfg['max_iter'])
    if cfg['freeze_densify_after_low_res']:
        stop = min(stop, cfg['low_reso_stage'])
    interval = int(cfg['densification_interval'])
    # Prefer the old 5100 snapshot; for an earlier native density freeze, query
    # the last eligible event instead. Never extend a baseline's density window.
    first = min((cfg['low_reso_stage'] // interval + 1) * interval,
                ((stop - 1) // interval) * interval)
    if first <= cfg['densify_from_iter'] or first < 3000:
        raise ValueError('No eligible semantic allocation event under the native schedule')
    med = GuidanceConfig(enabled=False, seed=seed, probation_enabled=False,
        confidence_enabled=False, use_confidence_gate=False, semantic_enabled=False,
        semantic_in_confidence=False, semantic_in_priority=False, recycle_enabled=False,
        budget_priority_enabled=False, clone_budget_priority_enabled=False,
        split_budget_priority_enabled=False, temporal_priority_enabled=False,
        structural_priority_enabled=False, preserve_semantic_rng=True,
        structural_start_iter=3000, semantic_update_iters=(first,),
        semantic_allow_lowres_snapshot=first <= cfg['low_reso_stage'],
        densify_stop_iter=stop, save_debug=save_images, model_path=model_path,
        model_python=model_python, inference_slots_per_gpu=inference_slots).to_dict()
    cfg['med_guidance'] = med
    configs = {'V0_3dgr': copy.deepcopy(cfg)}
    med.update(enabled=True, density_budget_mode='operation_quota', split_quota_scale=0.)
    configs['V1_capacity'] = copy.deepcopy(cfg)
    med.update(confidence_enabled=True, budget_priority_enabled=True,
               clone_budget_priority_enabled=True, temporal_priority_enabled=True)
    configs['V2_temporal'] = copy.deepcopy(cfg)
    med['structural_priority_enabled'] = True
    configs['V3_structure'] = copy.deepcopy(cfg)
    med['semantic_enabled'] = True
    configs['V4_observe'] = copy.deepcopy(cfg)
    med['semantic_in_priority'] = True
    configs['V5_full'] = copy.deepcopy(cfg)
    configs['V6_no_temporal'] = copy.deepcopy(cfg)
    configs['V6_no_temporal']['med_guidance']['temporal_priority_enabled'] = False
    configs['V7_no_structure'] = copy.deepcopy(cfg)
    configs['V7_no_structure']['med_guidance']['structural_priority_enabled'] = False
    for item in configs.values():
        GuidanceConfig.from_dict(item['med_guidance'])
    return configs


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite directory: {suite}')
    if args.repeats < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Use positive repeats and unique seeds')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        raise ValueError('Seeds must fit uint32')
    if len(set(args.scenes)) != len(args.scenes) or len(set(args.views)) != len(args.views):
        raise ValueError('Scenes/views must be unique')
    baseline = resolve_baseline_root(getattr(args, 'baseline_root', None),
        scenes=args.scenes, views=args.views)
    print(f'Native 3DGR baseline: {baseline}')
    print(f'Training CT protocol: {PROTOCOL_ROOT}')
    pins = arch.source_hashes()
    def pin(path):
        pins[source_path(path)] = arch.digest(path)
    for path in [Path(__file__), ROOT/'models/gaussian_budget.py',
                 *sorted(PROTOCOL_ROOT.glob('*.py')),
                 PROTOCOL_ROOT/'unified_v2.json', baseline/'train_ct_recon.py',
                 baseline/'models/gaussian_model.py', baseline/'models/gaussian_budget.py',
                 baseline/'data.py', baseline/'utils.py']:
        pin(path)
    native_protocol = baseline/'ct_protocol/unified_v2.json'
    if native_protocol.is_file():
        pin(native_protocol)
        if arch.digest(native_protocol) != arch.digest(PROTOCOL_ROOT/'unified_v2.json'):
            raise ValueError(f'Native and training v2 protocols differ: {native_protocol} vs '
                f'{PROTOCOL_ROOT / "unified_v2.json"}; synchronize the current ct_protocol first')
    if arch.digest(ROOT/'models/gaussian_budget.py') != arch.digest(baseline/'models/gaussian_budget.py'):
        raise ValueError('Copied hard-budget selection differs from current 3DGR')
    datasets, pending, baselines = {}, [], []
    for scene in args.scenes:
        for views in args.views:
            path = baseline/'configs'/f'{scene}_{views}.yaml'
            pin(path)
            base = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
            dataset = (baseline/base['img_path']).resolve()
            relative = source_path(dataset)
            datasets[relative] = arch.digest(dataset)
            base['img_path'] = relative
            baselines.append(dict(scene=scene, views=views, config=source_path(path),
                sha256=arch.digest(path), early_stop_patience=base.get('early_stop_patience', 20),
                freeze_densify_after_low_res=base.get('freeze_densify_after_low_res', True)))
            for seed in args.seeds:
                configs = make_configs(base, seed, args.model_path, args.model_python,
                                       args.inference_slots_per_gpu, args.save_images)
                for repeat in range(1, args.repeats + 1):
                    for name, cfg in configs.items():
                        ident = f'{scene}_v{views}_{name}_s{seed}_r{repeat:02d}'
                        pending.append((dict(id=ident, condition=name, scene=scene, views=views,
                            seed=seed, repeat=repeat, parent=ARMS[name][0], label=ARMS[name][1],
                            expected_steps=cfg['max_iter'], config=f'configs/{ident}.yaml'), cfg))
    pending.sort(key=lambda pair: (pair[0]['repeat'], pair[0]['seed'], pair[0]['views'],
                                   pair[0]['condition'], pair[0]['scene']))
    manifest = dict(version=1, kind='medgemma_unified_v2', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        acquisition_protocol=protocol_record(), seeds=args.seeds, repeats=args.repeats,
        scenes=args.scenes, views=args.views, baselines=baselines,
        baseline_root=source_path(baseline), protocol_root=source_path(PROTOCOL_ROOT),
        steps=max(cfg['max_iter'] for _, cfg in pending), source_sha256=pins,
        selection_scope='same_volume_gt_oracle',
        datasets=[dict(path=p, sha256=h) for p, h in datasets.items()], experiments=[])
    (suite/'configs').mkdir(parents=True)
    for exp, cfg in pending:
        path = suite/exp['config']
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp['config_sha256'] = arch.digest(path)
        manifest['experiments'].append(exp)
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {len(pending)} fresh jobs in {suite}; training NOT started.')


def verify(suite):
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'medgemma_unified_v2' or manifest.get('acquisition_protocol') != protocol_record():
        raise ValueError('Missing/mismatched v2 suite protocol; prepare a new suite')
    if manifest.get('protocol_root') is not None and (ROOT/manifest['protocol_root']).resolve() != PROTOCOL_ROOT:
        raise ValueError('Loaded CT protocol package changed since prepare; prepare a new suite')
    arch.verify_suite(suite, manifest)
    return manifest


def verify_gpu(suite):
    verify(suite)
    # -m imports from cwd first: verify the exact package used by this trainer,
    # even when both ~/ct_protocol and ~/3dgr_medgemma_reallocation/ct_protocol exist.
    subprocess.run([sys.executable, '-m', 'ct_protocol.verify_gpu'],
                   cwd=PROTOCOL_ROOT.parent, check=True)


def preflight(suite, experiments=None):
    manifest = verify(suite)
    selected = manifest['experiments'] if experiments is None else experiments
    probe = 'import torch,odl,astra,wandb; assert torch.cuda.is_available(), "CUDA PyTorch required"; assert astra.use_cuda(), "CUDA ASTRA required"'
    subprocess.run([sys.executable, '-c', probe], check=True)
    semantic = next((e for e in selected if yaml.safe_load((suite/e['config']).read_text(
        encoding='utf-8'))['med_guidance']['semantic_enabled']), None)
    if semantic:
        med = yaml.safe_load((suite/semantic['config']).read_text(encoding='utf-8'))['med_guidance']
        model = Path(med['model_path'])
        if not (model/'config.json').is_file() or not list(model.glob('*.safetensors')):
            raise FileNotFoundError(f'Local MedGemma config/weights missing: {model}')
        subprocess.run([med['model_python'] or sys.executable, '-c',
            'import torch,transformers; assert torch.cuda.is_available(), "MedGemma CUDA required"'], check=True)
    print('Runtime dependencies and local model files found; run ct_protocol.verify_gpu before training.')


def audit_run(directory, cfg, expected_protocol, expected_steps):
    records = arch.read_jsonl(directory/'train_log.jsonl')
    end = next((r for r in reversed(records) if r.get('event') == 'run_end'), {})
    evaluation = end.get('eval_protocol', {})
    problems = []
    if end.get('acquisition_protocol') != expected_protocol:
        problems.append('runtime_protocol_mismatch')
    train, val = angle_arrays(cfg['num_proj'])
    for key, expected in (('train_angles_rad', train), ('val_angles_rad', val)):
        actual = np.asarray(evaluation.get(key, []))
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-7):
            problems.append(f'{key}_mismatch')
    tests = [r for r in records if r.get('event') == 'test']
    if not tests or any(not arch.finite(r.get('test/gaussian_count')) or
                        not 0 < r['test/gaussian_count'] <= cfg['max_gaussians'] for r in tests):
        problems.append('missing_or_invalid_gaussian_count')
    if cfg['early_stop_patience'] == 0 and end.get('stopped_iteration') != expected_steps:
        problems.append('fixed_step_run_incomplete')
    events = arch.read_jsonl(directory/'med_guidance/guidance.jsonl')
    semantics = [r for r in events if r.get('event') == 'semantic_update']
    failures = len(list((directory/'med_guidance').glob('iter_*/semantic_error.json')))
    med = cfg['med_guidance']
    reached = min(med['semantic_update_iters']) < end.get('stopped_iteration', 0)
    if med['semantic_enabled'] and reached and (failures or not semantics):
        problems.append('semantic_inference_failed_or_missing')
    valid_tests = [r for r in tests if arch.finite(r.get(arch.METRICS[0]))]
    best_step = max(valid_tests, key=lambda r: r[arch.METRICS[0]])['global_step'] if valid_tests else 0
    return dict(audit_errors=problems, semantic_failures=failures,
        semantic_opportunity_reached=bool(med['semantic_enabled'] and reached),
        best_after_semantic_opportunity=bool(med['semantic_enabled'] and best_step > min(med['semantic_update_iters'])),
        semantic_updates=len(semantics), nonzero_semantic_updates=sum(
            r.get('semantic_nonzero_fraction', 0) > 0 for r in semantics),
        semantic_changed_before_best=sum(r.get('semantic_priority_changed_selection', 0)
            for r in events if r.get('event') == 'allocation_metrics'
            and r.get('completed_steps', r.get('iteration', float('inf')) + 1) <= best_step),
        semantic_changed_selections=sum(r.get('semantic_priority_changed_selection', 0)
            for r in events if r.get('event') == 'allocation_metrics'))


def report(suite, stdout_only=False):
    suite = Path(suite).resolve()
    manifest = verify(suite)
    rows = []
    for exp in manifest['experiments']:
        row = dict(exp, status='not_run')
        receipt = arch.latest_receipt(suite, exp)
        if receipt:
            row['status'] = receipt['status']
            if receipt.get('run_directory'):
                directory = suite/receipt['run_directory']
                cfg = yaml.safe_load((suite/exp['config']).read_text(encoding='utf-8'))
                row.update(arch.collect_run(directory, exp['expected_steps']))
                row.update(audit_run(directory, cfg, manifest['acquisition_protocol'], exp['expected_steps']))
                if receipt.get('exit_code') != 0:
                    row['status'] = 'failed'
                elif row['audit_errors']:
                    row['status'] = 'invalid'
        rows.append(row)
    index = {(r['scene'], r['views'], r['seed'], r['repeat'], r['condition']): r for r in rows}
    comparisons = []
    for row in rows:
        if row['status'] != 'complete':
            continue
        for control in dict.fromkeys([row['parent'], 'V0_3dgr']):
            if not control or control == row['condition']:
                continue
            parent = index[(*[row[k] for k in ('scene', 'views', 'seed', 'repeat')], control)]
            if parent['status'] != 'complete':
                continue
            a, b = row.get('initial_parameter_sha256'), parent.get('initial_parameter_sha256')
            comparisons.append(dict(scene=row['scene'], views=row['views'], seed=row['seed'],
                repeat=row['repeat'], child=row['condition'], parent=control,
                initialization='matched' if a and a == b else 'mismatch' if a and b else 'unavailable',
                delta_best={k: row['best'][k]-parent['best'][k] for k in arch.METRICS},
                delta_at_step={step: {k: row['evaluations'][step][k]-parent['evaluations'][step][k]
                    for k in arch.METRICS} for step in row['evaluations'].keys() & parent['evaluations'].keys()}))
    flat = []
    for row in rows:
        item = {k: row[k] for k in ('scene', 'views', 'condition', 'seed', 'repeat', 'status')}
        best = row.get('best', {})
        final = row.get('evaluations', {}).get(str(row['expected_steps']), {})
        item.update(best_step=best.get('step'), stopped_iteration=row.get('stopped_iteration'),
            gaussian_count=row.get('best_resources', {}).get('test/gaussian_count'),
            semantic_updates=row.get('semantic_updates'),
            semantic_changed_selections=row.get('semantic_changed_selections'),
            semantic_changed_before_best=row.get('semantic_changed_before_best'),
            best_after_semantic_opportunity=row.get('best_after_semantic_opportunity'),
            audit_errors=';'.join(row.get('audit_errors', [])))
        for prefix, values in (('best', best), ('final', final)):
            for key, metric in zip(('psnr', 'ssim', 'mse'), arch.METRICS):
                item[f'{prefix}_{key}'] = values.get(metric)
        flat.append(item)
    payload = dict(acquisition_protocol=manifest['acquisition_protocol'], runs=rows, comparisons=comparisons)
    lines = ['# MedGemma / current 3DGR v2 ablation', '',
        'Every arm inherits its scene/view native baseline schedule, initialization and voxel-scaled loss.',
        'Best PSNR, SSIM and MSE come from the same checkpoint; best selection uses same-volume GT.',
        'Final metrics are present only at the specified final step. No missing results are imputed.',
        'V1 changes admission ordering and split quota, not the already-hard 300000 cap.',
        'Repeated executions with one seed are not independent random seeds.', '',
        '| Scene | Views | Arm | Seed/repeat | Status | Best step | PSNR | SSIM | MSE |',
        '|---|---:|---|---|---|---:|---:|---:|---:|']
    for item in flat:
        scores = ' | '.join('-' if item[f'best_{k}'] is None else f'{item[f"best_{k}"]:.6f}' for k in ('psnr','ssim','mse'))
        lines.append(f'| {item["scene"]} | {item["views"]} | {item["condition"]} | '
            f'{item["seed"]}/{item["repeat"]} | {item["status"]} | {item["best_step"] or "-"} | {scores} |')
    if not stdout_only:
        arch.dump_json(suite/'v2_report.json', payload)
        (suite/'v2_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        with (suite/'v2_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    counts = {s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})}
    print(json.dumps(counts, ensure_ascii=False))
    if stdout_only:
        print('\n'.join(lines))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--baseline-root', type=Path,
        help='Native 3DGR directory; also accepts BASELINE_ROOT; auto-detect parent or sibling 3DGR-CT')
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=['abdomen'])
    p.add_argument('--views', nargs='+', type=int, choices=[6, 8, 10], default=[6])
    p.add_argument('--seeds', nargs='+', type=int, default=[2027])
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--model-path', default=GuidanceConfig.model_path)
    p.add_argument('--model-python', default='')
    p.add_argument('--inference-slots-per-gpu', type=int, default=1)
    p.add_argument('--save-images', action='store_true')
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--conditions', nargs='+', choices=ARMS)
    r.add_argument('--scenes', nargs='+', choices=SCENES)
    r.add_argument('--views', nargs='+', type=int, choices=[6, 8, 10])
    r.add_argument('--gpus', nargs='+', default=['0'])
    r.add_argument('--workers-per-gpu', type=int, default=1)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='offline')
    r.add_argument('--wandb-project', default='3dgr-medgemma-v2-ablation')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--retry', action='store_true')
    r.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('--suite', type=Path, required=True)
    q.add_argument('--stdout-only', action='store_true')
    q = sub.add_parser('preflight')
    q.add_argument('--suite', type=Path, required=True)
    q = sub.add_parser('verify-gpu')
    q.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'report':
        report(args.suite, args.stdout_only)
    elif args.command == 'preflight':
        preflight(args.suite.resolve())
    elif args.command == 'verify-gpu':
        verify_gpu(args.suite.resolve())
    else:
        suite = args.suite.resolve()
        manifest = verify(suite)
        selected = [e for e in manifest['experiments']
            if (not args.conditions or e['condition'] in args.conditions)
            and (not args.scenes or e['scene'] in args.scenes)
            and (not args.views or e['views'] in args.views)]
        if not selected:
            raise ValueError('No prepared experiments match the requested filters')
        args.ids = [e['id'] for e in selected]
        args.original_root, args.defer_report = None, True
        if not args.dry_run:
            preflight(suite, selected)
        try:
            arch.run(args)
        finally:
            if not args.dry_run:
                report(suite)


if __name__ == '__main__':
    main()
