"""Prepare, run and summarize selected 6-view v2 transfer scenes once each.

The scene list is explicit so a completed scene can be excluded. Each scene
uses the pinned single-scene transfer suite and runs sequentially across scenes.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as capacity
from tools import ablate_v2_transfer as transfer

EXCLUDED_SCENES = frozenset({'pelvis'})  # User scope from 2026-10-17 onward.
SCENES = tuple(scene for scene in transfer.SCENES if scene not in EXCLUDED_SCENES)

CROSS_METHODS = ('3dgr', 'r2-gaussian', 'ilv')
CROSS_DEFAULT = ROOT/'results/ilv_example_baselines_20261209'
CROSS_DATA = ROOT/'data/ilv_example_128x128x128'
CROSS_PROJECTIONS = ROOT/'data/ilv_example_unified_ct_v2'
CROSS_STEPS = 15000


def _cross_paths():
    native = ROOT.parent if (ROOT.parent/'train_ct_recon.py').is_file() else ROOT.parent/'3DGR-CT'
    return {'3dgr': native, 'r2-gaussian': ROOT.parent/'r2_gaussian', 'ilv': ROOT.parent/'ILV'}


def _cross_acquisition(path, source, source_sha):
    """Only accept our verified, exact canonical source and ASTRA acquisitions."""
    import numpy as np
    from ct_protocol import validate_sax_data
    receipt = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if receipt.get('pickle_sha256') != arch.digest(path) or receipt.get('source_volume_sha256') != source_sha:
        raise ValueError('Cross-dataset acquisition receipt changed: '+str(path))
    with path.open('rb') as stream:
        data = pickle.load(stream)
    validate_sax_data(data, required_backend='astra')
    views = int(path.stem.rsplit('_', 1)[1])
    if (data['numTrain'] != views or data['numVal'] != views or receipt.get('views') != views
            or receipt.get('acquisition_protocol') != v2.protocol_record()):
        raise ValueError('Cross-dataset acquisition view/protocol mismatch: '+str(path))
    with np.load(source, allow_pickle=False) as archive:
        volume = np.asarray(archive['data'], dtype=np.float32)
    if data.get('source_volume_sha256') != source_sha or not np.array_equal(data['image'], volume.transpose(2, 1, 0)):
        raise ValueError('Cross-dataset source/XYZ acquisition mismatch: '+str(path))
    return data


def prepare_cross_projections(data_dir, projection_dir, dry_run=False, gpu='0'):
    """Share generated observations across baselines; never alter the pinned protocol module."""
    import numpy as np
    from ct_protocol import angle_arrays, sax_metadata, validate_sax_data
    from ct_protocol.prepare_data import project_astra
    from tools.run_v2_full_parallel import _consensus_exclusive, _ilv_example_converter
    data_dir, projection_dir = Path(data_dir).resolve(), Path(projection_dir).resolve()
    imported = _ilv_example_converter().validate_ilv_example(data_dir)
    if not dry_run:
        projection_dir.mkdir(parents=True, exist_ok=True)
    def generate():
        for scene, info in imported['cases'].items():
            source = data_dir/(scene+'.npz')
            pending = []
            for views in (6, 8, 10):
                path = projection_dir/f'{scene}_{views}.pickle'
                if path.exists() or path.with_suffix('.json').exists():
                    _cross_acquisition(path, source, info['npz_sha256'])
                    print('SKIP verified acquisition: '+path.name, flush=True)
                else:
                    pending.append(views)
            if not pending:
                continue
            print(f'Generate {scene}: {pending}, unified_ct_v2 ODL/ASTRA; GPU {gpu}', flush=True)
            if dry_run:
                continue
            # --gpus names physical devices, as in the baseline worker processes.
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            import astra
            astra.set_gpu_index(int(gpu))
            with np.load(source, allow_pickle=False) as archive:
                volume = np.asarray(archive['data'], dtype=np.float32)
            splits = {n: angle_arrays(n) for n in pending}
            angles = np.unique(np.concatenate([a for pair in splits.values() for a in pair]))
            projections = project_astra(volume, angles)
            for views, (train, val) in splits.items():
                data = sax_metadata(volume.shape, views)
                data.update(image=np.ascontiguousarray(volume.transpose(2, 1, 0)), projection_backend='astra',
                    source_volume_sha256=info['npz_sha256'],
                    train=dict(angles=train, projections=projections[np.searchsorted(angles, train)]),
                    val=dict(angles=val, projections=projections[np.searchsorted(angles, val)]))
                validate_sax_data(data, required_backend='astra')
                path = projection_dir/f'{scene}_{views}.pickle'
                pending_path = path.with_suffix('.pending.pickle')
                with pending_path.open('wb') as stream:
                    pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(pending_path, path)
                arch.dump_json(path.with_suffix('.json'), dict(scene=scene, dataset=info['dataset'],
                    views=views, projection_backend='astra', acquisition_protocol=v2.protocol_record(),
                    source_volume_sha256=info['npz_sha256'], pickle_sha256=arch.digest(path)))
    if dry_run:
        generate()
    else:
        with _consensus_exclusive(projection_dir/'active_generation.lock'):
            generate()


def prepare_cross_baselines(suite, data_dir=CROSS_DATA, projection_dir=CROSS_PROJECTIONS):
    import yaml
    import ct_protocol
    from tools.run_v2_full_parallel import _ilv_example_converter
    suite, data_dir, projection_dir = (Path(p).expanduser().resolve() for p in (suite, data_dir, projection_dir))
    if (suite/'cross_manifest.json').is_file():
        manifest = verify_cross_baselines(suite)
        if manifest['data_dir'] != str(data_dir) or manifest['projection_dir'] != str(projection_dir):
            raise ValueError('Cannot change cross-dataset inputs inside a prepared suite')
        return manifest
    if suite.exists() and any(p.name != 'active_cross_prepare.lock' for p in suite.iterdir()):
        raise ValueError('Cross-dataset baselines require a new empty suite; preserve prior runs')
    converter = _ilv_example_converter()
    imported = converter.validate_ilv_example(data_dir)
    paths = _cross_paths()
    base = yaml.safe_load((paths['3dgr']/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    sources = [Path(__file__).resolve(), ROOT/'convert_nifti_to_npz.py', data_dir/'ilv_example_manifest.json',
               *data_dir.glob('*.json'), *Path(ct_protocol.__file__).parent.glob('*.py'),
               *Path(ct_protocol.__file__).parent.glob('*.json')]
    sources += [paths['3dgr']/p for p in ('train_ct_recon.py', 'data.py', 'utils.py',
        'ct_geometry_projector.py', 'models/gaussian_model.py', 'gs_utils/Compute_intensity.py', 'configs/abdomen_6.yaml')]
    sources += [paths['r2-gaussian']/p for p in ('train.py', 'initialize_pcd.py')]
    sources += [p for p in (paths['r2-gaussian']/'r2_gaussian').rglob('*.py') if 'submodules' not in p.parts]
    sources += [paths['ilv']/p for p in ('train_unified.py', 'train_case.py', 'case_training.py',
        'unified_ct.py', 'supervised_ct.py', 'evaluate_unified.py', 'cuda_runtime.py')]
    sources += list((paths['ilv']/'lightning').rglob('*.py'))
    sources += [paths['ilv']/f'configs/ILV_{n}v.yaml' for n in (6, 8, 10)]
    manifest = dict(kind='ilv_example_cross_baselines_v1', created=datetime.now(timezone.utc).isoformat(),
        seed=2027, steps=CROSS_STEPS, eval_interval=100,
        methods=list(CROSS_METHODS), case_info=converter.ilv_case_info(), data_dir=str(data_dir),
        projection_dir=str(projection_dir), preprocessing=imported, acquisition_protocol=v2.protocol_record(),
        source_sha256={str(p): arch.digest(p) for p in sources},
        selection='Best whole-volume PSNR at step 1 and every 100 steps through 15000; GT-oracle, same-step SSIM/MSE/images.',
        cells=[], known_differences=[
            'Native 3DGR keeps its phase-FBP initialization and native density schedule; no G/R modules or auxiliary reference.',
            'Native 3DGR additionally supervises its low-resolution/transition stages with projections of eight '
            'GT-decimated volumes. These are auxiliary GT-derived targets beyond the nominal N full-resolution observations; '
            'do not claim identical observation-only supervision across the methods.',
            'R2-Gaussian keeps FDK initialization, L1+DSSIM and TV losses, and native 500k maximum capacity; training uses its renderer.',
            'ILV is fitted independently from a random network with DINO and checkpoint initialization disabled; observed-projection MSE only.',
            'All share the canonical source, nominal observed/held-out angle sets, 15000-step horizon and clipped-volume metrics. '
            'R2 held-out evaluation projects the voxel reconstruction through ODL/ASTRA, independently of its training renderer.',
            'Per-case fitting on six small supplied examples is external-source validation, not zero-shot or population-level evidence.'])
    (suite/'configs').mkdir(parents=True, exist_ok=True)
    for method in CROSS_METHODS:
        for scene, info in manifest['case_info'].items():
            for views in (6, 8, 10):
                key = f'{scene}_v{views}'
                acquisition = projection_dir/f'{scene}_{views}.pickle'
                if method == '3dgr':
                    cfg = dict(base, data=scene, img_path=str(data_dir/(scene+'.npz')), num_proj=views,
                        val_proj_num=views, display_image_num=views, gpu_id='0', use_multi_gpu=False,
                        acquisition_protocol='unified_ct_v2', max_iter=CROSS_STEPS, val_iter=100, ssim_iter=100,
                        early_stop_patience=0, ablation_seed=2027, image_save_iter=CROSS_STEPS,
                        cross_dataset_training_targets='native_gt_derived_multiresolution',
                        split_seed=2026, randomAngle=False, startAngle=0., totalAngle=180.)
                elif method == 'r2-gaussian':
                    cfg = dict(iterations=CROSS_STEPS, eval=True, test_iterations=[1, *range(100, CROSS_STEPS+1, 100)],
                        save_iterations=[], checkpoint_iterations=[], max_num_gaussians=500000,
                        lambda_dssim=.25, lambda_tv=.05, densify_until_iter=15000)
                else:
                    cfg = dict(max_steps=CROSS_STEPS, val_every=100, start_fine=0, seed=2027, random_encoder=True,
                        selection_metric='psnr_3d', projection_loss_normalization='voxel', tv_weight=0.,
                        precision='bfloat16', input_normalization='per_view_max')
                path = suite/'configs'/f'{method}_{key}.yaml'
                path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
                manifest['cells'].append(dict(method=method, scene=scene, views=views, dataset=info['dataset'],
                    key=key, source=str(data_dir/(scene+'.npz')), source_sha256=imported['cases'][scene]['npz_sha256'],
                    acquisition=str(acquisition), config=str(path.relative_to(suite)), config_sha256=arch.digest(path)))
    arch.dump_json(suite/'cross_manifest.json', manifest)
    return verify_cross_baselines(suite)


def verify_cross_baselines(suite):
    from tools.run_v2_full_parallel import _ilv_example_converter
    info = _ilv_example_converter().ilv_case_info()
    suite = Path(suite).resolve()
    manifest = json.loads((suite/'cross_manifest.json').read_text(encoding='utf-8'))
    expected = [(m, s, n) for m in CROSS_METHODS for s in info for n in (6, 8, 10)]
    if (manifest.get('kind') != 'ilv_example_cross_baselines_v1' or manifest.get('case_info') != info
            or [(c['method'], c['scene'], c['views']) for c in manifest['cells']] != expected
            or manifest['steps'] != CROSS_STEPS or manifest['seed'] != 2027
            or manifest['acquisition_protocol'] != v2.protocol_record()):
        raise ValueError('Cross-dataset cohort, budget or protocol changed')
    for path, sha in manifest['source_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('Cross-dataset pinned source/input changed: '+path)
    for cell in manifest['cells']:
        if (arch.digest(suite/cell['config']) != cell['config_sha256']
                or arch.digest(cell['source']) != cell['source_sha256']):
            raise ValueError('Cross-dataset config/source changed: '+cell['key'])
    return manifest


def cross_baseline_commands(suite, cell, attempt, gpu, args):
    entry = ROOT/'tools/run_v2_full_parallel.py'
    common = [sys.executable, str(entry), '--cross-baseline-worker', '--suite', str(suite),
        '--method', cell['method'], '--cell', cell['key'], '--attempt', str(attempt), '--gpu', str(gpu)]
    if cell['method'] == 'r2-gaussian':
        return [common+['--stage', 'init'], common+['--stage', 'train']]
    return [common+['--stage', 'train']]


def _cross_result_paths(attempt, cell):
    if cell['method'] == 'ilv':
        root = attempt/'ilv'/cell['scene']/'results'
        return {'best': root/'best', 'final': root/'last'}
    return {role: attempt/'results'/role for role in ('best', 'final')}


def _cross_results(attempt, cell):
    import math
    result = {}
    for role, path in _cross_result_paths(attempt, cell).items():
        value = json.loads((path/'metrics.json').read_text(encoding='utf-8'))
        context = value['context']
        step = value['step']
        if (value['category'] != cell['scene'] or value['val_proj_views'] != cell['views']
                or context['source_volume_sha256'] != cell['source_sha256']
                or value['acquisition_protocol'] != v2.protocol_record()
                or value['method'].lower() != cell['method']
                or not isinstance(step, int) or not 1 <= step <= CROSS_STEPS
                or (role == 'final' and step != CROSS_STEPS)
                or (role == 'best' and value['selection_metric'] != 'psnr_3d')
                or any(not math.isfinite(float(value['metrics'][k])) for k in ('psnr_3d', 'ssim_3d', 'vol_mse'))):
            raise ValueError('Cross-dataset result identity/step/selection mismatch: '+str(path))
        required = ['image_pred.npy', 'volume_pred_zyx.npz', 'proj_pred.npy',
                    'reconstruction_xyz_gt_pred.png', 'novel_view_synthesis_gt_pred.png']
        if any(not (path/name).is_file() for name in required):
            raise ValueError('Missing cross-dataset numerical/image export: '+str(path))
        result[role] = dict(step=step, **{k: value['metrics'][k] for k in ('psnr_3d', 'ssim_3d', 'vol_mse')},
                            directory=str(path))
    history = (attempt/'ilv'/cell['scene']/'metrics.csv') if cell['method'] == 'ilv' else attempt/'common_metrics.csv'
    with history.open(encoding='utf-8', newline='') as stream:
        evaluations = list(csv.DictReader(stream))
    if [int(r['step']) for r in evaluations] != [1, *range(100, CROSS_STEPS+1, 100)]:
        raise ValueError('Cross-dataset evaluation horizon is incomplete: '+str(history))
    best = max(evaluations, key=lambda r: float(r['psnr_3d']))
    for role, row in (('best', best), ('final', evaluations[-1])):
        if (int(row['step']) != result[role]['step'] or any(
                abs(float(row[k])-result[role][k]) > 1e-9 for k in ('psnr_3d', 'ssim_3d', 'vol_mse'))):
            raise ValueError('Cross-dataset images/metrics differ from the same selected history step: '+role)
    return result


def _cross_attempt(suite, cell):
    container = suite/'runs'/cell['method']/cell['key']
    attempts = sorted(container.glob('attempt_*'))
    if not attempts:
        return container, None, None
    last = attempts[-1]
    receipt = json.loads((last/'result.json').read_text(encoding='utf-8'))
    if receipt.get('status') == 'complete':
        if receipt.get('acquisition_sha256') and arch.digest(cell['acquisition']) != receipt['acquisition_sha256']:
            raise ValueError('Completed cross-dataset observed acquisition changed: '+cell['key'])
        _cross_results(last, cell)
        for path, sha in receipt['artifact_sha256'].items():
            if arch.digest(last/path) != sha:
                raise ValueError('Completed cross-dataset artifact changed: '+str(last/path))
    return container, last, receipt


def report_cross_baselines(suite, methods=CROSS_METHODS):
    suite = Path(suite).resolve()
    manifest = verify_cross_baselines(suite)
    rows = []
    for cell in manifest['cells']:
        _, attempt, receipt = _cross_attempt(suite, cell)
        row = {k: cell[k] for k in ('method', 'scene', 'views', 'dataset')}
        row.update(status=receipt['status'] if receipt else 'pending', best=None, final=None)
        if receipt and receipt['status'] == 'complete':
            row.update(_cross_results(attempt, cell))
        rows.append(row)
    aggregates = {}
    for method in CROSS_METHODS:
        aggregates[method] = {}
        for views in (6, 8, 10):
            selected = [r for r in rows if r['method'] == method and r['views'] == views]
            groups = {}
            for source in sorted({r['dataset'] for r in selected}):
                group = [r for r in selected if r['dataset'] == source]
                complete = all(r['status'] == 'complete' for r in group)
                groups[source] = dict(case_count=len(group), complete=complete,
                    mean_best={k: sum(r['best'][k] for r in group)/len(group)
                               for k in ('psnr_3d', 'ssim_3d', 'vol_mse')} if complete else None)
            complete = all(g['complete'] for g in groups.values())
            aggregates[method][str(views)] = dict(datasets=groups, complete=complete,
                case_mean={k: sum(r['best'][k] for r in selected)/len(selected)
                           for k in ('psnr_3d', 'ssim_3d', 'vol_mse')} if complete else None,
                dataset_macro_mean={k: sum(g['mean_best'][k] for g in groups.values())/len(groups)
                           for k in ('psnr_3d', 'ssim_3d', 'vol_mse')} if complete else None)
    report = dict(rows=rows, aggregates=aggregates, all_complete=all(r['status'] == 'complete' for r in rows),
        selected_complete=all(r['status'] == 'complete' for r in rows if r['method'] in methods),
        selection=manifest['selection'], known_differences=manifest['known_differences'])
    arch.dump_json(suite/'cross_baseline_report.json', report)
    with (suite/'cross_baseline_results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = ['method', 'dataset', 'scene', 'views', 'status', 'best_step', 'best_psnr_3d', 'same_step_ssim_3d', 'same_step_vol_mse']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            best = row['best'] or {}
            writer.writerow({**{k: row[k] for k in fields[:5]}, 'best_step': best.get('step'),
                'best_psnr_3d': best.get('psnr_3d'), 'same_step_ssim_3d': best.get('ssim_3d'),
                'same_step_vol_mse': best.get('vol_mse')})
    print(f'Cross-dataset baselines: {sum(r["status"] == "complete" for r in rows)}/54 complete; '
          f'selected complete={report["selected_complete"]}', flush=True)
    return report


def run_cross_baselines(args):
    from tools.run_v2_full_parallel import _consensus_exclusive, utc_now
    suite = args.suite.expanduser().resolve()
    data_dir = args.data_dir or CROSS_DATA
    projection_dir = args.baseline_projection_dir or CROSS_PROJECTIONS
    if args.baseline_prepare_data:
        return prepare_cross_projections(data_dir, projection_dir, args.dry_run, arch.resolve_gpus(args)[0])
    if args.baseline_report:
        return report_cross_baselines(suite, args.baseline_methods)
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Worker/thread counts must be positive')
    suite.mkdir(parents=True, exist_ok=True)
    with _consensus_exclusive(suite/'active_cross_prepare.lock'):
        manifest = prepare_cross_baselines(suite, data_dir, projection_dir)
    cells = [c for c in manifest['cells'] if c['method'] in args.baseline_methods]
    # Verify every required acquisition before starting any training process.
    if not args.dry_run:
        for cell in cells:
            if cell['method'] != '3dgr':
                _cross_acquisition(Path(cell['acquisition']), Path(cell['source']), cell['source_sha256'])
    plans = []
    for cell in cells:
        container, last, receipt = _cross_attempt(suite, cell)
        if receipt:
            if receipt['status'] == 'complete':
                print(f'SKIP complete: {cell["method"]}/{cell["key"]}', flush=True)
                continue
            if receipt['status'] != 'failed' or not receipt.get('finished'):
                raise ValueError('Active/unknown cross-dataset attempt; inspect '+str(last))
            if not args.retry_failed:
                raise ValueError('Failed attempt preserved; fix cause and use --retry-failed: '+str(last))
        number = len(list(container.glob('attempt_*')))+1
        plans.append((cell, container/f'attempt_{number:03d}'))
    if args.dry_run:
        for cell, attempt in plans:
            for cmd in cross_baseline_commands(suite, cell, attempt, arch.resolve_gpus(args)[0], args):
                print(subprocess.list2cmdline(cmd), flush=True)
        print(f'Prepared {len(cells)} selected conditions; {len(plans)} pending, no GPU execution.', flush=True)
        return report_cross_baselines(suite, args.baseline_methods)
    def execute(plan, gpu):
        cell, attempt = plan
        attempt.parent.mkdir(parents=True, exist_ok=True)
        with _consensus_exclusive(attempt.parent/'active_condition.lock'):
            attempt.mkdir()
            receipt = dict(status='running', started=utc_now(), method=cell['method'], cell=cell['key'], gpu=gpu,
                acquisition_sha256=arch.digest(cell['acquisition']) if cell['method'] != '3dgr' else None)
            arch.dump_json(attempt/'result.json', receipt)
            try:
                env = dict(os.environ, WANDB_MODE=args.wandb_mode, OMP_NUM_THREADS=str(args.cpu_threads_per_worker),
                           MKL_NUM_THREADS=str(args.cpu_threads_per_worker))
                for cmd in cross_baseline_commands(suite, cell, attempt, gpu, args):
                    with (attempt/'console.log').open('a', encoding='utf-8') as log:
                        subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                verify_cross_baselines(suite)
                _cross_results(attempt, cell)
                files = [p for root in _cross_result_paths(attempt, cell).values() for p in root.rglob('*') if p.is_file()]
                files.append(attempt/'ilv'/cell['scene']/'metrics.csv' if cell['method'] == 'ilv' else attempt/'common_metrics.csv')
                if cell['method'] != '3dgr' and arch.digest(cell['acquisition']) != receipt['acquisition_sha256']:
                    raise ValueError('Observed acquisition changed while training')
                receipt.update(status='complete', finished=utc_now(),
                    artifact_sha256={str(p.relative_to(attempt)): arch.digest(p) for p in files})
            except BaseException as exc:
                receipt.update(status='failed', finished=utc_now(), error=f'{type(exc).__name__}: {exc}')
                arch.dump_json(attempt/'result.json', receipt)
                raise
            arch.dump_json(attempt/'result.json', receipt)
    slots = [gpu for gpu in arch.resolve_gpus(args) for _ in range(args.workers_per_gpu)]
    # Existing scheduler validates unique GPU IDs; repeated slots are intentional here.
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue, Empty
    pending = Queue()
    for plan in plans:
        pending.put(plan)
    def consume(gpu):
        while True:
            try:
                plan = pending.get_nowait()
            except Empty:
                return
            print(f'START {plan[0]["method"]}/{plan[0]["key"]} on GPU {gpu}', flush=True)
            execute(plan, gpu)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures = [pool.submit(consume, gpu) for gpu in slots]
        for future in futures:
            future.result()
    report = report_cross_baselines(suite, args.baseline_methods)
    if not report['selected_complete']:
        raise ValueError('Selected cross-dataset baselines incomplete; inspect cross_baseline_report.json')
    return report


_CROSS_OBSERVER = None


def cross_observe(state, prediction_xyz, step, *, pred_projections=None, gt_projections=None):
    """Evaluation-only observer: common metrics and same-step best/final exports."""
    import numpy as np
    from ct_protocol.metrics import volume_metrics, projection_metrics
    from ct_protocol.prepare_data import project_astra
    from ct_protocol.results import save_result_bundle
    pred = np.ascontiguousarray(np.clip(prediction_xyz, 0, 1), dtype=np.float32)
    metrics = volume_metrics(pred, state['truth_xyz'])
    history = state['attempt']/'common_metrics.csv'
    with history.open('a', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['step', 'psnr_3d', 'ssim_3d', 'vol_mse'])
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(dict(step=step, **metrics))
    improved = metrics['psnr_3d'] > state['best_psnr']
    roles = (['best'] if improved else []) + (['final'] if step == CROSS_STEPS else [])
    if not roles:
        return metrics
    if pred_projections is None:
        pred_projections = project_astra(pred.transpose(2, 1, 0), state['angles'])
    if gt_projections is None:
        gt_projections = state['gt_projections']
    metrics.update(projection_metrics(pred_projections, gt_projections))
    cell = state['cell']
    for role in roles:
        path = state['attempt']/'results'/role
        save_result_bundle(path, pred, state['truth_xyz'], pred_projections, gt_projections,
            angles_rad=state['angles'], metrics=metrics, metadata=dict(
                method=cell['method'], scene=cell['scene'], nview=cell['views'], step=int(step),
                source_volume_sha256=cell['source_sha256'], checkpoint_role=role,
                selection_metric='psnr_3d' if role == 'best' else 'fixed_step',
                gt_in_training_loss=cell['method'] == '3dgr',
                gt_derived_auxiliary_targets=cell['method'] == '3dgr',
                training_target_policy='native_gt_derived_multiresolution' if cell['method'] == '3dgr' else 'observed_projections_only',
                seed=2027, evaluation_projector='odl_astra_cuda_metre_v2'))
        # The shared bundle writer has a historical ILV default; label both aliases explicitly.
        for name in ('metrics.json', 'test_metrics.json'):
            record = json.loads((path/name).read_text(encoding='utf-8'))
            record['method'] = cell['method']
            arch.dump_json(path/name, record)
    if improved:
        state['best_psnr'] = metrics['psnr_3d']
    return metrics


def cross_3dgr_observe(namespace):
    prediction = namespace['test_output'].detach().cpu().numpy().squeeze().transpose(2, 1, 0)
    return cross_observe(_CROSS_OBSERVER, prediction, int(namespace['iteration'])+1,
        pred_projections=namespace['test_proj_output'].detach().cpu().numpy().squeeze(0),
        gt_projections=namespace['val_projs'].detach().cpu().numpy().squeeze(0))


def cross_r2_observe(namespace):
    prediction = namespace['queryFunc'](namespace['scene'].gaussians)['vol'].detach().cpu().numpy()
    before = _CROSS_OBSERVER['best_psnr']
    result = cross_observe(_CROSS_OBSERVER, prediction, int(namespace['iteration']))
    if _CROSS_OBSERVER['best_psnr'] > before:
        import torch
        torch.save((namespace['scene'].gaussians.capture(), int(namespace['iteration'])),
                   _CROSS_OBSERVER['attempt']/'best_checkpoint.pth')
    return result


def instrument_cross_trainer(source, method):
    source = source.lstrip('\ufeff')
    if method == '3dgr':
        anchor = '            append_jsonl(train_log_path, test_log_payload)\n'
        hook = '            from tools.ablate_v2_transfer_batch import cross_3dgr_observe\n' \
               '            cross_3dgr_observe(locals())\n'
    elif method == 'r2-gaussian':
        anchor = '    if iteration in testing_iterations:\n'
        hook = '        from tools.ablate_v2_transfer_batch import cross_r2_observe\n' \
               '        cross_r2_observe(locals())\n        return\n'
        seed_anchor = '    safe_state(args.quiet, device=args.device)\n'
        if source.count(seed_anchor) != 1:
            raise ValueError('R2 native seeding anchor changed')
        source = source.replace(seed_anchor, seed_anchor+
            '    import random\n    random.seed(2027)\n    np.random.seed(2027)\n    torch.manual_seed(2027)\n')
    else:
        raise ValueError('Unsupported instrumented baseline')
    if source.count(anchor) != 1:
        raise ValueError('Native trainer evaluation anchor missing or ambiguous: '+method)
    return source.replace(anchor, anchor+hook)


def cross_baseline_worker(argv):
    global _CROSS_OBSERVER
    import random
    import numpy as np
    import yaml
    from ct_protocol import angle_arrays
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--method', choices=CROSS_METHODS, required=True)
    parser.add_argument('--cell', required=True)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--stage', choices=('init', 'train'), required=True)
    args = parser.parse_args(argv)
    suite, attempt = args.suite.resolve(), args.attempt.resolve()
    manifest = verify_cross_baselines(suite)
    cell, = [c for c in manifest['cells'] if c['method'] == args.method and c['key'] == args.cell]
    container = suite/'runs'/args.method/args.cell
    if attempt.parent != container or not attempt.name.startswith('attempt_') or not attempt.is_dir():
        raise ValueError('Cross-dataset worker must use its own prepared attempt directory')
    cfg = yaml.safe_load((suite/cell['config']).read_text(encoding='utf-8'))
    root = _cross_paths()[args.method]
    sys.path.insert(0, str(root))
    os.chdir(root)
    if args.method == 'r2-gaussian':
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import torch
    torch.cuda.set_device(int(args.gpu) if args.method == 'r2-gaussian' else 0)
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if args.method == 'ilv':
        if args.stage != 'train':
            raise ValueError('ILV has no separate initialization stage')
        # Reuse the independent projection-only training entry; every worker is a fresh process.
        import runpy
        command = [str(root/'train_unified.py'), '--nview', str(cell['views']), '--scene', cell['scene'],
            '--data-root', manifest['projection_dir'], '--output-dir', str(attempt/'ilv'), '--device', 'cuda:0', '--lpips', 'off']
        for key, value in cfg.items():
            flag = '--'+key.replace('_', '-')
            command.extend([flag] if value is True else [flag, str(value)])
        sys.argv = command
        runpy.run_path(command[0], run_name='__main__')
        return 0
    if args.method == 'r2-gaussian' and args.stage == 'init':
        entry = root/'initialize_pcd.py'
        source = entry.read_text(encoding='utf-8-sig')
        anchor = 'np.random.seed(0)'
        if source.count(anchor) != 1:
            raise ValueError('R2 initialization seeding anchor changed')
        sys.argv = [str(entry), '--data', cell['acquisition'], '--output', str(attempt/'initial_points.npy')]
        exec(compile(source.replace(anchor, 'np.random.seed(2027)'), str(entry), 'exec'),
             dict(__name__='__main__', __file__=str(entry)))
        arch.dump_json(attempt/'initialization.json', dict(method='fdk', seed=2027,
            acquisition_sha256=arch.digest(cell['acquisition']), points_sha256=arch.digest(attempt/'initial_points.npy')))
        return 0
    with np.load(cell['source'], allow_pickle=False) as archive:
        truth = np.ascontiguousarray(archive['data'].transpose(2, 1, 0), dtype=np.float32)
    _CROSS_OBSERVER = dict(attempt=attempt, cell=cell, truth_xyz=truth,
                           angles=angle_arrays(cell['views'])[1], best_psnr=-float('inf'))
    if args.method == 'r2-gaussian':
        import astra
        astra.set_gpu_index(int(args.gpu))
        data = _cross_acquisition(Path(cell['acquisition']), Path(cell['source']), cell['source_sha256'])
        _CROSS_OBSERVER['gt_projections'] = data['val']['projections']
        initialization = json.loads((attempt/'initialization.json').read_text(encoding='utf-8'))
        if (initialization['points_sha256'] != arch.digest(attempt/'initial_points.npy')
                or initialization['acquisition_sha256'] != arch.digest(cell['acquisition'])):
            raise ValueError('R2 initialization no longer matches this acquisition')
        entry = root/'train.py'
        sys.argv = [str(entry), '-s', cell['acquisition'], '-m', str(attempt/'native'), '--device', args.gpu,
            '--config', str(suite/cell['config']), '--ply_path', str(attempt/'initial_points.npy')]
    else:
        if args.stage != 'train':
            raise ValueError('3DGR initializes inside its single main trajectory')
        entry = root/'train_ct_recon.py'
        sys.argv = [str(entry), '--config', str(suite/cell['config']), '--output_path', str(attempt/'native'),
                    '--gpu_ids', args.gpu, '--wandb_project', '3dgr-cross-dataset']
    source = instrument_cross_trainer(entry.read_text(encoding='utf-8-sig'), args.method)
    exec(compile(source, str(entry), 'exec'), dict(__name__='__main__', __file__=str(entry)))
    return 0


def active_scenes(plan):
    return [scene for scene in plan['scenes'] if scene not in EXCLUDED_SCENES]


def scene_suite(root, scene):
    return root / f'{scene}6'


def read_plan(root):
    root = Path(root).resolve()
    path = root / 'batch_manifest.json'
    plan = json.loads(path.read_text(encoding='utf-8'))
    scenes = plan.get('scenes', [])
    if (plan.get('kind') != 'v2_growth_edge_transfer_batch' or not scenes
            or len(scenes) != len(set(scenes))
            or any(scene not in transfer.SCENES for scene in scenes)
            or plan.get('transfer_script_sha256') != arch.digest(Path(transfer.__file__))):
        raise ValueError(f'Invalid batch plan or changed transfer source: {path}')
    return plan


def prepare(args):
    root = args.suite.resolve()
    scenes = tuple(args.scenes)
    if len(scenes) != len(set(scenes)):
        raise ValueError('Each scene may appear only once')
    if not scenes or any(scene not in SCENES for scene in scenes):
        raise ValueError(f'Select scenes from {SCENES}; pelvis is excluded from future experiments')
    native_root = v2.resolve_baseline_root(args.baseline_root, scenes=scenes, views=(6,))
    expected = dict(version=1, kind='v2_growth_edge_transfer_batch',
                    scenes=list(scenes), seed=args.seed,
                    gradient_fraction=args.gradient_fraction,
                    baseline_root=str(native_root),
                    transfer_script_sha256=arch.digest(Path(transfer.__file__)))
    plan_path = root / 'batch_manifest.json'
    if root.exists():
        existing = read_plan(root) if plan_path.is_file() else {}
        comparable = dict(existing, scenes=active_scenes(existing)) if existing else {}
        if comparable != expected:
            raise FileExistsError(f'Existing directory is not this exact batch plan: {root}')
    else:
        root.mkdir(parents=True)
        arch.dump_json(plan_path, expected)
    for scene in scenes:
        child = scene_suite(root, scene)
        if child.exists():
            manifest = transfer.verify(child)
            if (manifest['scene'] != scene or manifest['seed'] != args.seed
                    or manifest['gradient_fraction'] != args.gradient_fraction
                    or (ROOT / manifest['baseline_root']).resolve() != native_root):
                raise ValueError(f'Existing scene suite differs from batch plan: {child}')
            print(f'SKIP prepared {scene}/6: {child}', flush=True)
            continue
        transfer.prepare(SimpleNamespace(suite=child, scene=scene, seed=args.seed,
            baseline_root=native_root, gradient_fraction=args.gradient_fraction))
    print(f'Prepared {len(scenes)} scene(s), one execution per condition; no training started.',
          flush=True)


def summarize(root):
    root = Path(root).resolve()
    plan = read_plan(root)
    rows = []
    excluded = [scene for scene in plan['scenes'] if scene in EXCLUDED_SCENES]
    for scene in active_scenes(plan):
        child = scene_suite(root, scene)
        payload = transfer.report(child)
        by_name = {row['condition']: row for row in payload['rows']}
        primary = next((pair for pair in payload['comparisons']
                        if pair['child'] == 'T4_growth_edge'
                        and pair['parent'] == 'C3_growth_full'), None)
        delta = (primary or {}).get('delta_common_best') or {}
        postfork = (primary or {}).get('delta_common_postfork_best') or {}
        t4_best_step = (by_name['T4_growth_edge'].get('whole_best') or {}).get('step')
        same_step = ((primary or {}).get('delta_fixed_steps') or {}).get(str(t4_best_step)) or {}
        def best(name, metric):
            return (by_name[name].get('whole_best') or {}).get(metric)
        rows.append(dict(scene=scene, views=6, seed=plan['seed'],
            W_fixed_status=by_name['W_fixed']['status'],
            W_growth_status=by_name['W_growth_full']['status'],
            C0_status=by_name['C0_native']['status'],
            C3_status=by_name['C3_growth_full']['status'],
            T4_status=by_name['T4_growth_edge']['status'],
            C0_best_psnr=best('C0_native', arch.METRICS[0]),
            C3_best_psnr=best('C3_growth_full', arch.METRICS[0]),
            T4_best_psnr=best('T4_growth_edge', arch.METRICS[0]),
            C3_best_ssim=best('C3_growth_full', arch.METRICS[1]),
            T4_best_ssim=best('T4_growth_edge', arch.METRICS[1]),
            T4_best_step=t4_best_step,
            T4_minus_C3_psnr=delta.get(arch.METRICS[0]),
            T4_minus_C3_ssim=delta.get(arch.METRICS[1]),
            T4_minus_C3_postfork_best_psnr=postfork.get(arch.METRICS[0]),
            T4_minus_C3_same_step_psnr=same_step.get(arch.METRICS[0]),
            T4_minus_C3_same_step_ssim=same_step.get(arch.METRICS[1]),
            common_end_step=(primary or {}).get('common_end_step'),
            shared_checkpoint=payload['primary_contrast_shared_checkpoint'],
            scene_suite=str(child)))
    all_complete = bool(rows) and all(row['W_fixed_status'] == row['W_growth_status'] ==
                       row['C0_status'] == row['C3_status'] == row['T4_status'] == 'complete'
                       and row['shared_checkpoint'] for row in rows)
    arch.dump_json(root / 'transfer_batch_report.json',
                   dict(scenes=rows, all_complete=all_complete, excluded_scenes=excluded,
                        interpretation='One run per scene. Best deltas compare peaks within a '
                        'common evaluation window; same-step deltas use the T4 best step.'))
    with (root / 'transfer_batch_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['scene'])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['scene']}/6: C0={row['C0_status']}, C3={row['C3_status']}, "
              f"T4={row['T4_status']}, T4-C3 PSNR={row['T4_minus_C3_psnr']}, "
              f"SSIM={row['T4_minus_C3_ssim']}, shared fork={row['shared_checkpoint']}",
              flush=True)
    if excluded:
        print(f'Excluded by user scope: {", ".join(excluded)}', flush=True)
    print(f'Batch all complete: {all_complete}', flush=True)
    return rows


def run(args):
    root = args.suite.resolve()
    plan = read_plan(root)
    for scene in plan['scenes']:
        if scene in EXCLUDED_SCENES:
            print(f'SKIP excluded scene {scene}/6', flush=True)
            continue
        child = scene_suite(root, scene)
        manifest = transfer.verify(child)
        if manifest['scene'] != scene or manifest['seed'] != plan['seed']:
            raise ValueError(f'Scene suite differs from batch plan: {child}')
        statuses = [capacity.load_row(child, manifest, exp)['status']
                    for exp in manifest['experiments']]
        if all(status == 'complete' for status in statuses):
            print(f'SKIP complete scene {scene}/6', flush=True)
            continue
        print(f'RUN {scene}/6 on GPUs {", ".join(args.gpus)}', flush=True)
        transfer.run(SimpleNamespace(suite=child, phase='all', dry_run=args.dry_run,
            gpus=args.gpus, workers_per_gpu=args.workers_per_gpu,
            cpu_threads_per_worker=args.cpu_threads_per_worker,
            wandb_mode=args.wandb_mode, wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity, retry=args.retry))
    if not args.dry_run:
        summarize(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--scenes', nargs='+', choices=SCENES, required=True)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--baseline-root', type=Path)
    p.add_argument('--gradient-fraction', type=float, default=.1)
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--gpus', nargs='+', default=['0', '1'])
    r.add_argument('--workers-per-gpu', type=int, default=1)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'), default='offline')
    r.add_argument('--wandb-project', default='3dgr-v2-growth-edge-transfer')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--retry', action='store_true')
    r.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'report':
        summarize(args.suite)
    else:
        run(args)


if __name__ == '__main__':
    main()
