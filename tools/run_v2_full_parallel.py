"""Single operational entry for the authorized v2 reconstruction experiments.

Prepare, run, report, log in, diagnose and recover through this entry. Scientific
implementations remain in their pinned modules; completed conditions are skipped.
"""
import argparse
import copy
import getpass
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_v2_full_rerun as full

arch, capacity, transfer, semantic = full.arch, full.capacity, full.transfer, full.semantic


def check_attempts(suite, manifest, retry_failed):
    """Never let the generic --retry option resubmit an active/unknown attempt."""
    for exp in manifest['experiments']:
        container = suite/'runs'/f'{exp["id"]}_s{exp["seed"]}'
        attempts = sorted(container.glob('attempt_*'))
        for index, attempt in enumerate(attempts):
            path = attempt/'result.json'
            try:
                receipt = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f'Unknown attempt state; inspect {attempt} before continuing') from exc
            status = receipt.get('status')
            if status == 'complete':
                if index != len(attempts) - 1:
                    raise RuntimeError(f'Completed condition has later attempts; inspect {container}')
                continue
            if status != 'failed' or not receipt.get('finished'):
                raise RuntimeError(f'Active or unknown attempt ({status}); inspect {attempt}')
        if attempts and receipt['status'] == 'failed' and not retry_failed:
            raise RuntimeError(f'Failed attempt: {attempts[-1]}; after fixing its cause, '
                               'use --retry-failed to create a new attempt (old files are preserved)')


def training_args(args, suite, gpus):
    return SimpleNamespace(suite=suite, phase='all', dry_run=False, gpus=gpus,
        workers_per_gpu=args.workers_per_gpu, cpu_threads_per_worker=args.cpu_threads_per_worker,
        wandb_mode=args.wandb_mode, wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
        retry=args.retry_failed, original_root=None, defer_report=True)


def archive_failed_inference(suite, manifest):
    """Preserve a confirmed failed inference before the user's explicit retry.

    Keep snapshot/config/checkpoint pins intact. A completed prior or any training
    attempt prevents replacement of inference evidence used by a condition.
    Called with both the full-suite and semantic locks held.
    """
    if manifest['inference_status'] == 'complete':
        return None
    receipt_path = suite/'inference_result.json'
    if not receipt_path.exists():
        if any((suite/name).exists() for name in ('localization', 'inference_console.log', 'model_sha256.json')):
            raise RuntimeError('Inference evidence has no receipt; inspect it before retrying')
        return None  # No inference has been attempted yet.
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if receipt.get('status') != 'failed':
        raise RuntimeError('Only a confirmed failed inference can be retried; inspect inference_result.json')
    if (manifest.get('prior_binding_complete') or (suite/'priors').exists()
            or any((suite/'runs').glob('*/attempt_*'))
            or any(exp.get('frozen_volume_prior') for exp in manifest['experiments'])):
        raise RuntimeError('Existing M priors/training prevent replacing their inference evidence')
    # Move the receipt last so a partial operation cannot look like a fresh run.
    names = ('localization', 'inference_console.log', 'model_sha256.json', 'inference_result.json')
    paths = [suite/name for name in names if (suite/name).exists()]
    for relative in manifest['artifact_sha256']:
        if Path(relative).parts[0] in names:
            raise RuntimeError(f'Cannot replace pinned inference evidence: {relative}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive = suite/'failed_inference'/f'{stamp}_{os.getpid()}'
    # Validate resolved targets before any directory move (also on Windows).
    for path in paths + [archive] + [archive/path.name for path in paths]:
        if suite.resolve() not in path.resolve().parents:
            raise ValueError(f'Inference archive path escapes the suite: {path}')
    archive.mkdir(parents=True)
    shutil.copyfile(suite/'manifest.json', archive/'manifest_before.json')
    record = dict(status='archiving', started=utc_now(),
        manifest_sha256=arch.digest(suite/'manifest.json'),
        original_receipt_sha256=arch.digest(receipt_path),
        entries=[path.name for path in paths], reason='explicit --retry-inference')
    arch.dump_json(archive/'archive_record.json', record)
    moved = []
    try:
        for path in paths:
            path.rename(archive/path.name)
            moved.append(path)
    except BaseException:
        for path in reversed(moved):
            (archive/path.name).rename(path)
        record['status'] = 'rolled_back'
        arch.dump_json(archive/'archive_record.json', record)
        raise
    record.update(status='archived', finished=utc_now())
    arch.dump_json(archive/'archive_record.json', record)
    print(f'Failed inference archived: {archive}; snapshot/config/checkpoints preserved.', flush=True)
    return archive


def print_inference_log(suite, lines=80):
    path = suite/'inference_console.log'
    print(f'Inference log: {path}', flush=True)
    if path.is_file():
        from collections import deque
        with path.open(encoding='utf-8', errors='replace') as stream:
            print(''.join(deque(stream, maxlen=lines)), flush=True)
    else:
        print('No inference console log found.', flush=True)


def run_semantic(args, root, gpus):
    suite = root/'medgemma'
    manifest = full.verify_semantic(root)
    lock = suite/'active_run.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        check_attempts(suite, manifest, args.retry_failed)
        if getattr(args, 'retry_inference', False):
            archive_failed_inference(suite, manifest)
        # The inference subprocess must exit before any concurrent training starts.
        # infer/bind_priors reuse verified completed artifacts on subsequent launches.
        inference_gpu = getattr(args, 'inference_gpu', None) or gpus[0]
        try:
            semantic.infer(suite, manifest, inference_gpu)
        except Exception:
            print_inference_log(suite)
            raise
        semantic.bind_priors(suite, manifest)
        manifest = full.verify_semantic(root)
        training = training_args(args, suite, gpus)
        training.ids = [exp['id'] for exp in manifest['experiments']]
        arch.run(training)
        semantic.report(suite)
    finally:
        lock.unlink()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def print_cross_baseline_failure(error, lines=80):
    """Show the worker's actual error without changing its failure or receipt."""
    command = error.cmd
    if not isinstance(command, (list, tuple)):
        return
    try:
        path = Path(command[command.index('--attempt')+1])/'console.log'
        stage = command[command.index('--stage')+1]
    except (ValueError, IndexError, TypeError):
        return
    print(f'Cross-dataset worker failed: stage={stage}, exit={error.returncode}', file=sys.stderr, flush=True)
    print(f'Worker log (last {lines} lines): {path}', file=sys.stderr, flush=True)
    try:
        from collections import deque
        with path.open(encoding='utf-8', errors='replace') as stream:
            tail = ''.join(deque(stream, maxlen=lines))
        print(tail or 'Worker log is empty.', file=sys.stderr, flush=True)
    except OSError as exc:
        print(f'Cannot read worker log: {exc}', file=sys.stderr, flush=True)


def _r2_cuda_environment(environment=None):
    """Share the unpinned native launcher's runtime fix without importing torch."""
    env = dict(os.environ if environment is None else environment)
    if sys.platform != 'linux':
        return env
    import importlib.util
    from tools import ablate_v2_transfer_batch as batch
    path = batch._cross_paths()['r2-gaussian']/'data_generator/naf_dataset/initialize_pcd_all.py'
    spec = importlib.util.spec_from_file_location('_r2_native_initialization_launcher', path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher.cuda_runtime_environment(env)


@contextmanager
def _r2_runtime_launches():
    """Apply LD_PRELOAD before R2 worker startup, scoped to R2 subprocesses."""
    import subprocess
    from unittest.mock import patch
    original = subprocess.run
    def launch(*positional, **kwargs):
        command = positional[0] if positional else kwargs.get('args')
        if isinstance(command, (list, tuple)) and '--cross-baseline-worker' in command:
            try:
                method = command[command.index('--method')+1]
            except (ValueError, IndexError):
                method = None
            if method == 'r2-gaussian':
                kwargs['env'] = dict(_r2_cuda_environment(kwargs.get('env')), PYTHONFAULTHANDLER='1')
        return original(*positional, **kwargs)
    with patch.object(subprocess, 'run', launch):
        yield


def _r2_init_worker_on_visible_gpu(argv):
    """Reuse pinned worker preflight, then run only native FDK/sampling code."""
    import inspect
    from tools import ablate_v2_transfer_batch as batch
    lines, first = inspect.getsourcelines(batch.cross_baseline_worker)
    source = ''.join(lines)
    anchor = "        os.environ.pop('CUDA_VISIBLE_DEVICES', None)\n"
    if source.count(anchor) != 1:
        raise ValueError('R2 worker device-routing anchor changed; cannot preserve GPU isolation')
    source = source.replace(anchor, '        pass  # CUDA mask is owned by the init scheduling wrapper\n')
    stop = '    import torch\n'
    if source.count(stop) != 1:
        raise ValueError('R2 worker preflight boundary changed')
    source = source.split(stop)[0] + '    return _r2_initialize_native_fdk(cell, attempt, root)\n'
    namespace = dict(vars(batch))
    namespace['_r2_initialize_native_fdk'] = _r2_initialize_native_fdk
    # Keep traceback line numbers aligned with the original worker on disk.
    exec(compile('\n'*(first-1)+source, str(Path(batch.__file__).resolve()), 'exec'), namespace)
    return namespace['cross_baseline_worker'](argv)


def _r2_validate_initial_points(path, n_points=50000):
    import numpy as np
    points = np.load(path, allow_pickle=False)
    if (points.shape != (n_points, 4) or not np.issubdtype(points.dtype, np.floating)
            or not np.isfinite(points).all() or (points[:, 3] <= 0).any()):
        raise ValueError('Native R2 initialization produced invalid points')
    return len(points)


def _r2_reuse_verified_initialization(cell, attempt):
    """Reuse this condition's completed init when a previous training stage failed."""
    acquisition_sha256 = arch.digest(cell['acquisition'])
    for previous in reversed(sorted(attempt.parent.glob('attempt_*'))):
        if previous.name >= attempt.name:
            continue
        status_path, init_path = previous/'result.json', previous/'initialization.json'
        points_path = previous/'initial_points.npy'
        if not all(p.is_file() for p in (status_path, init_path, points_path)):
            continue
        status = json.loads(status_path.read_text(encoding='utf-8'))
        # This scheduler records the failed command. A train-stage failure proves
        # its preceding init subprocess exited normally; a crashed init is never reused.
        if (status.get('status') != 'failed' or not status.get('finished')
                or status.get('method') != 'r2-gaussian' or status.get('cell') != cell['key']
                or "'--stage', 'train'" not in status.get('error', '')):
            continue
        initialization = json.loads(init_path.read_text(encoding='utf-8'))
        if (initialization.get('method') != 'fdk' or initialization.get('seed') != 2027
                or initialization.get('acquisition_sha256') != acquisition_sha256
                or status.get('acquisition_sha256') != acquisition_sha256
                or initialization.get('points_sha256') != arch.digest(points_path)):
            raise ValueError('Previous R2 initialization identity/hash mismatch: '+str(previous))
        _r2_validate_initial_points(points_path)
        shutil.copyfile(points_path, attempt/'initial_points.npy')
        shutil.copyfile(init_path, attempt/'initialization.json')
        if arch.digest(attempt/'initial_points.npy') != initialization['points_sha256']:
            raise ValueError('R2 initialization changed while copying')
        arch.dump_json(attempt/'initialization_reuse.json', dict(source_attempt=str(previous),
            source_result_sha256=arch.digest(status_path), source_receipt_sha256=arch.digest(init_path),
            points_sha256=initialization['points_sha256'], acquisition_sha256=acquisition_sha256))
        print(f'REUSE verified R2 initialization: {previous.name}; FDK skipped', flush=True)
        return True
    return False


def _r2_initialize_native_fdk(cell, attempt, root):
    """Execute the pinned native sampler without loading training extensions."""
    attempt = Path(attempt)
    points_path = attempt/'initial_points.npy'
    if points_path.exists() or (attempt/'initialization.json').exists():
        raise FileExistsError('R2 initialization already has output in this attempt')
    if _r2_reuse_verified_initialization(cell, attempt):
        return 0
    import ast
    import random
    import numpy as np
    import tigre.algorithms as algorithms
    _, projections, angles, geo, scanner = _r2_fdk_check_inputs(cell, with_scanner=True)
    namespace = dict(np=np, algs=algorithms, copy=copy, ArgumentParser=argparse.ArgumentParser)
    # Keep the actual default parameters, FDK reconstruction, axis transpose and
    # point sampling from the pinned files. Their module-level imports include
    # Open3D, torch and training CUDA extensions, none of which the sampler needs.
    for relative, names in (
            ('r2_gaussian/utils/argument_utils.py', ('GroupParams', 'ParamGroup')),
            ('r2_gaussian/utils/ct_utils.py', ('recon_volume',)),
            ('initialize_pcd.py', ('InitParams', 'init_pcd'))):
        path = root/relative
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        definitions = []
        for name in names:
            matches = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                       and n.name == name]
            if len(matches) != 1:
                raise ValueError('Native R2 initialization definition changed: '+name)
            definitions.extend(matches)
        exec(compile(ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[])),
                     str(path), 'exec'), namespace)
    parser = argparse.ArgumentParser()
    group = namespace['InitParams'](parser)
    params = group.extract(parser.parse_args([]))
    if params.recon_method != 'fdk':
        raise ValueError('Cross-dataset R2 requires its native FDK initialization')
    acquisition_sha256 = arch.digest(cell['acquisition'])
    random.seed(2027)
    np.random.seed(2027)
    print('R2 initialization: pinned native FDK/sampler; seed=2027; '
          'training extensions are not loaded', flush=True)
    # The shared probe helper returns vertically flipped projections. Native
    # recon_volume performs that flip itself, so supply the original orientation.
    namespace['init_pcd'](projections[:, ::-1, :], angles, geo, scanner, params, str(points_path))
    n_points = _r2_validate_initial_points(points_path, params.n_points)
    if arch.digest(cell['acquisition']) != acquisition_sha256:
        raise ValueError('Observed acquisition changed during R2 initialization')
    arch.dump_json(attempt/'initialization.json', dict(method='fdk', seed=2027,
        acquisition_sha256=acquisition_sha256, points_sha256=arch.digest(points_path)))
    print(f'R2 initialization verified: {n_points} points; receipt saved', flush=True)
    return 0


def run_cross_baseline_worker(argv):
    """Bind TIGRE's independent device list without changing pinned trainers."""
    from tools.ablate_v2_transfer_batch import cross_baseline_worker
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--method')
    parser.add_argument('--stage')
    parser.add_argument('--gpu')
    args, _ = parser.parse_known_args(argv)
    if args.method != 'r2-gaussian' or args.stage != 'init':
        return cross_baseline_worker(argv)
    # Isolate the FDK process before either CUDA runtime is initialized. TIGRE
    # then uses logical device 0, which maps to the requested physical GPU.
    gpu = int(args.gpu)
    if gpu < 0:
        raise ValueError('R2 initialization requires a nonnegative physical GPU ID')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    # Scope synchronous CUDA execution to this initialization subprocess. Training
    # is launched separately and retains its normal asynchronous execution.
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    import tigre.algorithms as algorithms
    from tigre.utilities.gpu import GpuIds
    from functools import wraps
    from unittest.mock import patch
    gpuids = GpuIds()
    if list(gpuids.devices) != [0]:
        raise ValueError(f'Physical GPU {gpu} is not exclusively visible to TIGRE: {gpuids.devices}')
    gpuids.devices = [0]
    logical_argv = list(argv)
    logical_argv[logical_argv.index('--gpu')+1] = '0'
    original = algorithms.fdk
    @wraps(original)
    def fdk(*inputs, **kwargs):
        import numpy as np
        projections, geometry, angles, *rest = inputs
        projections = np.ascontiguousarray(projections, dtype=np.float32)
        angles = np.ascontiguousarray(angles, dtype=np.float32)
        if (projections.shape != (len(angles), *map(int, geometry.nDetector))
                or not np.isfinite(projections).all() or not np.isfinite(angles).all()):
            raise ValueError('Invalid R2 FDK projection shape or nonfinite inputs')
        kwargs['gpuids'] = gpuids
        print(f'R2 FDK: physical_gpu={gpu}; CUDA_VISIBLE_DEVICES={gpu}; '
              f'TIGRE gpuids.devices={gpuids.devices} (logical); CUDA_LAUNCH_BLOCKING=1; '
              f'projections={projections.shape}, float32 contiguous', flush=True)
        return original(projections, geometry, angles, *rest, **kwargs)
    with patch.object(algorithms, 'fdk', fdk):
        return _r2_init_worker_on_visible_gpu(logical_argv)


def _r2_fdk_check_inputs(cell, *, with_scanner=False):
    """Use the pinned native scene scaling and TIGRE geometry, without torch."""
    import ast
    import numpy as np
    import tigre
    from tools import ablate_v2_transfer_batch as batch
    data = batch._cross_acquisition(Path(cell['acquisition']), Path(cell['source']), cell['source_sha256'])
    root = batch._cross_paths()['r2-gaussian']
    tree = ast.parse((root/'r2_gaussian/dataset/dataset_readers.py').read_text(encoding='utf-8-sig'))
    reader, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'readNAFInfo']
    # Stop before cameras/GT are transferred to torch. These first statements are
    # the native scanner configuration and scene_scale, not a second geometry.
    stop = next(i for i, n in enumerate(reader.body) if isinstance(n, ast.If)
                and isinstance(n.test, ast.Name) and n.test.id == 'eval')
    reader.body = reader.body[:stop] + ast.parse('return scanner_cfg, scene_scale').body
    tree = ast.parse((root/'r2_gaussian/utils/ct_utils.py').read_text(encoding='utf-8-sig'))
    geometry, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_geometry_tigre']
    namespace = dict(np=np, tigre=tigre, load_naf_data=lambda *a, **k: data)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[reader, geometry], type_ignores=[])),
                 '<native R2 FDK input check>', 'exec'), namespace)
    scanner, scale = namespace['readNAFInfo'](cell['acquisition'], False)
    geo = namespace['get_geometry_tigre'](scanner)
    projections = np.ascontiguousarray((data['train']['projections']*scale)[:, ::-1, :], dtype=np.float32)
    angles = np.ascontiguousarray(data['train']['angles'], dtype=np.float32)
    result = data, projections, angles, geo
    return (*result, scanner) if with_scanner else result


def _r2_fdk_check_worker(argv):
    import numpy as np
    from tools import ablate_v2_transfer_batch as batch
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--torch-context', choices=('off', 'on'), required=True)
    args = parser.parse_args(argv)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    manifest = batch.verify_cross_baselines(args.suite)
    cell = next(c for c in manifest['cells'] if c['method'] == 'r2-gaussian')
    data, projections, angles, geo = _r2_fdk_check_inputs(cell)
    import tigre.algorithms as algorithms
    from tigre.utilities.gpu import GpuIds
    gpuids = GpuIds()
    if list(gpuids.devices) != [0]:
        raise ValueError(f'Physical GPU {args.gpu} is not exclusively visible to TIGRE: {gpuids.devices}')
    gpuids.devices = [0]
    held = None
    if args.torch_context == 'on':
        import torch
        torch.cuda.set_device(0)
        held = [torch.as_tensor(np.ascontiguousarray(data['image'])).cuda(),
                torch.as_tensor(projections).cuda()]
        torch.cuda.synchronize(0)
        print(f'Torch CUDA={torch.version.cuda}; device={torch.cuda.get_device_name(0)}', flush=True)
    print(f'FDK check: physical_gpu={args.gpu}, CUDA_VISIBLE_DEVICES={args.gpu}, '
          f'gpuids={gpuids.devices} (logical), torch_context={args.torch_context}, '
          f'torch_imported={sys.modules.get("torch") is not None}, blocking={os.environ.get("CUDA_LAUNCH_BLOCKING")}', flush=True)
    print(f'FDK inputs: projections={projections.shape}, angles={angles.shape}, '
          f'nVoxel={geo.nVoxel.tolist()}, nDetector={geo.nDetector.tolist()}, '
          f'DSO={geo.DSO}, DSD={geo.DSD}', flush=True)
    volume = algorithms.fdk(projections, geo, angles, gpuids=gpuids)
    if volume.shape != tuple(geo.nVoxel) or not np.isfinite(volume).all():
        raise ValueError('FDK check returned invalid shape/nonfinite volume')
    print(f'FDK CHECK PASS: range=[{volume.min():.6g}, {volume.max():.6g}], '
          f'voxels_above_0.05={int((volume > .05).sum())}', flush=True)
    return 0


def _r2_fdk_sanitizer(command, env):
    """Collect the CUDA fault on the same isolated GPU, without a training run."""
    import subprocess
    sanitizer = shutil.which('compute-sanitizer')
    nvcc = shutil.which('nvcc')
    if not sanitizer and nvcc:
        cuda_root = Path(nvcc).resolve().parents[1]
        sanitizer = next((str(p) for p in (cuda_root/'bin/compute-sanitizer',
            cuda_root/'compute-sanitizer/compute-sanitizer') if p.is_file()), None)
    if not sanitizer:
        print('FDK check failed on the isolated GPU; compute-sanitizer is unavailable.', flush=True)
        return
    print('FDK CUDA memcheck: same physical GPU, pure TIGRE, synchronous execution', flush=True)
    command = list(command)
    command[command.index('--torch-context')+1] = 'off'
    try:
        result = subprocess.run([sanitizer, '--tool', 'memcheck', '--error-exitcode', '97', *command],
            env=env, cwd=ROOT, capture_output=True, text=True, errors='replace', timeout=60)
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', file=sys.stderr, flush=True)
        print(f'FDK CUDA memcheck exit={result.returncode}', flush=True)
    except subprocess.TimeoutExpired:
        print('FDK CUDA memcheck timed out after 60 seconds.', flush=True)


def check_r2_fdk(args):
    """Read-only probes in fresh processes; no attempts, checkpoints or training."""
    import importlib.metadata as metadata
    import importlib.util
    import subprocess
    from tools import ablate_v2_transfer_batch as batch
    gpus = arch.resolve_gpus(args)
    if len(gpus) != 1:
        raise ValueError('--baseline-check-r2-init requires one GPU ID')
    suite = args.suite.expanduser().resolve()
    manifest = batch.verify_cross_baselines(suite)
    cell = next(c for c in manifest['cells'] if c['method'] == 'r2-gaussian')
    if not args.dry_run:
        batch._cross_acquisition(Path(cell['acquisition']), Path(cell['source']), cell['source_sha256'])
    print(f'R2 FDK check: {cell["key"]}; Python={sys.executable}; version={sys.version.split()[0]}', flush=True)
    for name in ('pytigre', 'torch', 'numpy', 'astra-toolbox'):
        try:
            print(f'{name}={metadata.version(name)}', flush=True)
        except metadata.PackageNotFoundError:
            print(f'{name}=unknown', flush=True)
    for name in ('tigre', '_Atb'):
        spec = importlib.util.find_spec(name)
        print(f'{name} module={getattr(spec, "origin", None)}', flush=True)
        if name == '_Atb' and spec and os.name == 'posix' and not args.dry_run:
            try:
                result = subprocess.run(['ldd', spec.origin], capture_output=True, text=True,
                                        errors='replace', timeout=10)
                print('TIGRE CUDA extension dependencies:\n'+(result.stdout or result.stderr), flush=True)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f'Cannot inspect TIGRE extension dependencies: {exc}', flush=True)
    if not args.dry_run:
        for command in (['nvidia-smi', '--query-gpu=index,name,driver_version,memory.used', '--format=csv,noheader'],
                        ['nvcc', '--version']):
            try:
                result = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=10)
                print(result.stdout or result.stderr, flush=True)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f'{command[0]} unavailable: {exc}', flush=True)
    outcomes = []
    for context, blocking in (('off', '0'), ('off', '1'), ('on', '0'), ('on', '1')):
        command = [sys.executable, str(Path(__file__).resolve()), '--r2-fdk-check-worker',
                   '--suite', str(suite), '--gpu', gpus[0], '--torch-context', context]
        print(f'CHECK torch_context={context} CUDA_LAUNCH_BLOCKING={blocking}', flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline(command), flush=True)
            continue
        env = dict(os.environ, CUDA_LAUNCH_BLOCKING=blocking, PYTHONUNBUFFERED='1',
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpus[0])
        env = _r2_cuda_environment(env)
        try:
            result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True,
                                    text=True, errors='replace', timeout=60)
            print(result.stdout, end='', flush=True)
            print(result.stderr, end='', file=sys.stderr, flush=True)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        outcomes.append((context, blocking, code))
        if context == 'on' and blocking == '1' and code != 0:
            _r2_fdk_sanitizer(command, env)
    for context, blocking, code in outcomes:
        print(f'FDK CHECK RESULT: torch_context={context}, blocking={blocking}, exit={code}', flush=True)
    return int(any(code != 0 for _, _, code in outcomes))


def run(args):
    if getattr(args, 'all_ablation_report', False):
        return report_all_ablations(args.suite)
    if getattr(args, 'baseline_check_r2_init', False):
        return check_r2_fdk(args)
    if any(getattr(args, name, False) for name in ('cross_dataset_baselines', 'baseline_prepare_data', 'baseline_report')):
        from subprocess import CalledProcessError
        from tools.ablate_v2_transfer_batch import run_cross_baselines
        try:
            with _r2_runtime_launches():
                return run_cross_baselines(args)
        except CalledProcessError as exc:
            print_cross_baseline_failure(exc)
            raise
    if getattr(args, 'fresh_module', False):
        if not (args.module_ablation or args.module_report) or args.module_initialization != 'sart_tv':
            raise ValueError('--fresh-module requires --module-ablation/--module-report and --module-initialization sart_tv')
        return run_fresh_module(args)
    if getattr(args, 'full_method', False) or getattr(args, 'full_method_report', False):
        return run_full_method(args)
    if getattr(args, 'data_dir', None):
        raise ValueError('--data-dir requires --full-method')
    if getattr(args, 'full_method_initialization', None):
        raise ValueError('--full-method-initialization requires --full-method')
    if getattr(args, 'module_ablation', False) or getattr(args, 'module_report', False):
        if getattr(args, 'module_initialization', 'fbp') == 'sart_tv':
            return run_sart_module_ablation(args)
        if getattr(args, 'gr_pair_suite', None):
            raise ValueError('--gr-pair-suite requires --module-initialization sart_tv')
        return run_module_ablation(args)
    if getattr(args, 'gr_pair_suite', None) or getattr(args, 'module_initialization', 'fbp') != 'fbp':
        raise ValueError('--module-initialization/--gr-pair-suite require --module-ablation or --module-report')
    if getattr(args, 'innovation_ablation', False) or getattr(args, 'innovation_report', False):
        return run_innovation_ablation(args)
    if getattr(args, 'transfer_suites', None):
        raise ValueError('--transfer-suites requires --innovation-ablation')
    if getattr(args, 'innovation_scenes', None):
        raise ValueError('--innovation-scenes requires --innovation-ablation')
    if getattr(args, 'tv_groups', None) and not getattr(args, 'tv_comparison', False):
        raise ValueError('--tv-groups requires --tv-comparison')
    if getattr(args, 'awtv_refinement', False) or getattr(args, 'awtv_refinement_report', False):
        return run_awtv_refinement(args)
    if getattr(args, 'tv_comparison', False) or getattr(args, 'tv_comparison_report', False):
        return run_tv_comparison(args)
    if getattr(args, 'timing_conditions', None) and not getattr(args, 'timing_ablation', False):
        raise ValueError('--timing-conditions requires --timing-ablation')
    if getattr(args, 'timing_interaction', False) or getattr(args, 'timing_interaction_report', False):
        return run_timing_interaction(args)
    if getattr(args, 'timing_ablation', False) or getattr(args, 'timing_ablation_report', False):
        return run_timing_ablation(args)
    if getattr(args, 'sampling_ablation', False) or getattr(args, 'sampling_ablation_report', False):
        return run_sampling_ablation(args)
    if getattr(args, 'retry_truncated', False) and not getattr(args, 'infer_body_sampling', False):
        raise ValueError('--retry-truncated requires --infer-body-sampling')
    if getattr(args, 'body_guided_reconstruction', False):
        return run_body_reconstruction(args)
    if getattr(args, 'login_wandb', False):
        return login_wandb(getattr(args, 'wandb_host', None))
    if getattr(args, 'diagnose_tissue', False):
        return diagnose_tissue(args)
    if getattr(args, 'audit_semantic_effect', False):
        return audit_semantic_effect(args)
    if getattr(args, 'diagnose_body', False):
        return diagnose_body(args)
    if getattr(args, 'plan_body_sampling', False):
        return plan_body_sampling(args)
    if getattr(args, 'infer_body_sampling', False) or getattr(args, 'diagnose_body_assessment', False):
        return infer_body_sampling(args)
    if getattr(args, 'report', False):
        return report_suite(args.suite.expanduser().resolve())
    if getattr(args, 'consensus_worker', False):
        return _consensus_run(SimpleNamespace(suite=args.suite,
            gpu=args.inference_gpu or args.gpus[0], dry_run=args.dry_run, retry_failed=args.retry_failed))
    if getattr(args, 'show_inference_log', False):
        print_inference_log(args.suite.expanduser().resolve()/'medgemma')
        return
    # Validate scheduling before preparing any experiment files.
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('--workers-per-gpu and --cpu-threads-per-worker must be at least 1')
    gpus = arch.resolve_gpus(args)
    inference_gpu = getattr(args, 'inference_gpu', None)
    if inference_gpu is not None:
        inference_gpu = arch.resolve_gpus(SimpleNamespace(gpus=[inference_gpu]))[0]
        args.inference_gpu = inference_gpu
    phase = getattr(args, 'phase', 'all')
    if getattr(args, 'recover_consensus', False):
        if phase != 'medgemma' or getattr(args, 'retry_inference', False):
            raise ValueError('--recover-consensus requires --phase medgemma and cannot combine with --retry-inference')
    root = args.suite.expanduser().resolve()
    args.suite = root
    if not root.exists():
        if phase == 'medgemma':
            raise FileNotFoundError('M-only recovery needs an existing completed baseline suite: ' + str(root))
        full.prepare(args)
    plan = full.read_plan(root)
    full.check_requested_inputs(args, plan)
    manifest = full.verify_baseline(root)
    if (root/'medgemma').exists():
        full.verify_semantic(root)
    print(f'GPUs: {gpus}; workers per GPU: {args.workers_per_gpu}; '
          f'total training slots: {len(gpus) * args.workers_per_gpu}; W&B: {args.wandb_mode}', flush=True)
    stages = ('W_fixed + W_growth_full -> C3 + T4 -> C0 -> ' if phase == 'all' else '')
    print(f'Stages: {stages}MedGemma inference (GPU {inference_gpu or gpus[0]}, alone) -> '
          'M1 + M2 + M3. Completed conditions are skipped.', flush=True)
    if phase == 'medgemma' and any(capacity.load_row(root/'baseline', manifest, exp)['status'] != 'complete'
                                  for exp in manifest['experiments']):
        raise ValueError('M-only recovery requires all baseline/warmup conditions complete; no baseline jobs scheduled')
    if getattr(args, 'recover_consensus', False):
        # End the model process before the concurrent training workers start.
        import subprocess
        command = [sys.executable, str(Path(__file__)), '--consensus-worker', '--suite', str(root),
                   '--inference-gpu', inference_gpu or gpus[0]]
        if args.dry_run:
            command.append('--dry-run')
        if args.retry_failed:
            command.append('--retry-failed')
        subprocess.run(command, cwd=ROOT, check=True)
    if args.dry_run:
        print(f'Dry run: {root}; no inference or training started.', flush=True)
        return
    lock = root/'active_full_rerun.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    record_path = None
    record = dict(started=utc_now(), status='running', suite=str(root), gpus=gpus,
        workers_per_gpu=args.workers_per_gpu, cpu_threads_per_worker=args.cpu_threads_per_worker,
        wandb_mode=args.wandb_mode, retry_failed=args.retry_failed,
        phase=phase, inference_gpu=inference_gpu or gpus[0],
        retry_inference=getattr(args, 'retry_inference', False),
        scheduler_sha256=arch.digest(Path(__file__)))
    try:
        launches = root/'launches'
        launches.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        record_path = launches/f'parallel_{stamp}_{os.getpid()}.json'
        arch.dump_json(record_path, record)
        check_attempts(root/'baseline', manifest, args.retry_failed)
        if (root/'medgemma').exists():
            check_attempts(root/'medgemma', full.verify_semantic(root), args.retry_failed)
        statuses = [capacity.load_row(root/'baseline', manifest, exp)['status']
                    for exp in manifest['experiments']]
        if 'invalid' in statuses:
            raise ValueError('Baseline audit failed; inspect existing outputs before continuing')
        if not all(status == 'complete' for status in statuses):
            if phase == 'medgemma':
                raise ValueError('M-only recovery cannot schedule baseline/warmup jobs')
            transfer.run(training_args(args, root/'baseline', gpus))
        manifest = full.verify_baseline(root)
        if any(capacity.load_row(root/'baseline', manifest, exp)['status'] != 'complete'
               for exp in manifest['experiments']):
            raise ValueError('All baseline/warmup runs must pass audit before MedGemma')
        full.prepare_semantic(root, plan)
        run_semantic(args, root, gpus)
        result = report_suite(root)
        if not result['all_complete']:
            raise ValueError('Full suite audit did not confirm all six conditions complete')
        record['status'] = 'complete'
    except BaseException as exc:
        record.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        try:
            if record_path is not None:
                record['finished'] = utc_now()
                arch.dump_json(record_path, record)
        finally:
            lock.unlink()


def login_wandb(host=None):
    if not sys.stdin.isatty():
        raise ValueError('Run --login-wandb directly in the server terminal without redirected input')
    os.environ['WANDB_MODE'] = 'online'
    import wandb
    print('Open https://wandb.ai/authorize' if not host else 'Use an API key from the selected W&B server.')
    key = getpass.getpass('W&B API key (hidden input): ').strip()
    if not key:
        raise ValueError('API key was empty; no login attempted')
    try:
        logged_in = wandb.login(key=key, relogin=True, verify=True, host=host)
    except Exception as exc:
        print(f'W&B login failed ({type(exc).__name__}); check the key, host and network.', file=sys.stderr)
        return 1
    print('W&B login verified; no experiment started.' if logged_in else 'W&B did not confirm login.')
    return 0 if logged_in else 1


def report_suite(root):
    result = full.report(root)
    if (root/'body_reconstruction_v1/manifest.json').is_file():
        report_body_reconstruction(root/'body_reconstruction_v1')
    if (root/'medgemma/manifest.json').is_file():
        protocol = arch.read_manifest(root/'medgemma').get('inference_protocol')
        if protocol:
            result['medgemma_sampling_protocol'] = protocol
            arch.dump_json(root/'full_rerun_report.json', result)
            print(f'MedGemma sampling protocol: {protocol["id"]}', flush=True)
    return result


def _ablation_path(value, owner):
    """Keep POSIX server paths recognizable when summarizing on Windows too."""
    import posixpath
    import re
    value = str(value).replace('\\', '/')
    if not value.startswith('/') and not re.match(r'^[A-Za-z]:/', value):
        value = owner.resolve().as_posix()+'/'+value
    return posixpath.normpath(value)


def _ablation_report_rows(document, context=None):
    """Only visit run containers, never treat contrast/aggregate metrics as runs."""
    if not isinstance(document, dict):
        return
    context = dict(context or {})
    context.update({k: document[k] for k in ('scene', 'views', 'seed') if document.get(k) is not None})
    for key in ('rows', 'runs', 'mechanism_rows', 'warmups'):
        rows = document.get(key, [])
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and any(k in row for k in ('condition', 'id', 'method', 'module_label')):
                    yield dict(context, **row)
    for key in ('control', 'branch', 'historical_C0'):
        row = document.get(key)
        if isinstance(row, dict) and row.get('condition'):
            yield dict(context, **row)
    # Some batch reports nest the single-scene reports by scene name.
    for key in ('scenes', 'reports', 'results'):
        children = document.get(key, [])
        if isinstance(children, dict):
            children = list(children.values())
        if isinstance(children, list):
            for child in children:
                yield from _ablation_report_rows(child, context)


def report_all_ablations(root):
    """Import saved results into one CSV; never prepare, verify or rerun a suite.

    JSON reports retain their audit status. Latest attempt logs fill missing
    observations; they do not promote a failed scientific audit to complete.
    Controls are deduplicated by actual run directory, not condition name.
    """
    import csv
    import re
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Results directory does not exist: {root}')
    warnings, candidates, manifests, reports, summaries = [], [], [], [], []
    reported = set()
    skip = {'runs', 'launches', 'wandb', 'models', 'checkpoints', 'images', 'priors',
            'snapshot', 'localization', 'diagnostics', 'failed_inference', '__pycache__', '.git'}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip and not Path(directory, d).is_symlink())
        for name in sorted(files):
            path = Path(directory)/name
            if name in ('manifest.json', 'rerun_manifest.json', 'gr_manifest.json'):
                manifests.append(path)
            elif name.endswith('_report.json') or name == 'report.json':
                reports.append(path)
            elif name.endswith('_summary.csv') and name != 'all_ablation_results.csv':
                summaries.append(path)

    def read_json(path):
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            warnings.append(f'{path.relative_to(root)}: {exc}')
            return {}

    manifest_documents = {path: read_json(path) for path in manifests}

    def saved_context(owner):
        context = {}
        for folder in reversed([owner, *owner.parents]):
            for path, document in manifest_documents.items():
                if path.parent != folder or not isinstance(document, dict):
                    continue
                cfg = document.get('config') or {}
                if isinstance(cfg, dict):
                    context.update({k: cfg[v] for k, v in (('scene', 'data'), ('views', 'num_proj'),
                        ('seed', 'ablation_seed')) if cfg.get(v) is not None})
                context.update({k: document[k] for k in ('scene', 'views', 'seed') if document.get(k) is not None})
        return context

    def add(row, path, priority, audits=None):
        if not isinstance(row, dict):
            return
        row = copy.deepcopy(row)
        for key, value in saved_context(path.parent).items():
            if row.get(key) is None:
                row[key] = value
        row['condition'] = row.get('condition') or row.get('method') or row.get('module_label') or row.get('id')
        if not row['condition']:
            return
        match = re.search(r'(?P<scene>.+?)_v(?P<views>\d+)_(?P<condition>.+?)(?:_s(?P<seed>\d+)(?:_r\d+)?)?$', str(row.get('id', '')))
        if match:
            for key in ('scene', 'views', 'seed'):
                if row.get(key) is None and match[key]:
                    row[key] = int(match[key]) if key != 'scene' else match[key]
        owner = path.parent
        origin = _ablation_path(row.get('source_suite') or owner, owner)
        run_dir = row.get('directory') or row.get('reused_directory') or row.get('run_directory')
        row['_directory'] = _ablation_path(run_dir, owner) if run_dir else ''
        row['_logical'] = (origin, row.get('scene'), str(row.get('views', '')), str(row.get('seed', '')),
                           str(row.get('repeat', '')), row['condition'])
        row['_source'] = str(path.relative_to(root))
        row['_family'] = path.relative_to(root).parts[0] if owner != root else 'full_rerun'
        row['_rank'] = (priority, path.stat().st_mtime_ns)
        row.setdefault('_status_time', path.stat().st_mtime_ns)
        row['_audits'] = audits or []
        candidates.append(row)

    # Reports supply merged prefixes, same-best-step metrics and audit outcomes.
    for path in reports:
        document = read_json(path)
        if not isinstance(document, dict):
            continue
        pairs = document.get('contrasts', document.get('comparisons', []))
        if not isinstance(pairs, list):
            pairs = []
        for row in _ablation_report_rows(document, saved_context(path.parent)):
            condition = row.get('condition') or row.get('method')
            reported.add((str(path.parent), condition))
            if row.get('scene') and condition:
                reported.add((str(path.parent), str(row['scene'])+'/'+condition))
            audits = []
            for pair in pairs:
                if not isinstance(pair, dict) or row.get('condition') not in (pair.get('child'), pair.get('parent')):
                    continue
                if pair.get('scene') and row.get('scene') != pair['scene']:
                    continue
                audit = {k: pair[k] for k in ('label', 'child', 'parent', 'paired_inputs_valid',
                    'factor_attribution_eligible', 'failed_pair_checks', 'required_pair_checks',
                    'attribution_status', 'exact_shared_checkpoint') if k in pair}
                if any(k in audit for k in ('paired_inputs_valid', 'factor_attribution_eligible',
                                            'failed_pair_checks', 'attribution_status')):
                    audits.append(dict(source=str(path.relative_to(root)), **audit))
            add(row, path, 3, audits)

    # Receipts/logs also cover finished runs whose report has not been generated.
    for path in manifests:
        document = manifest_documents[path]
        if not isinstance(document, dict):
            continue
        for exp in document.get('experiments', []):
            if not isinstance(exp, dict):
                continue
            row = {k: document[k] for k in ('scene', 'views', 'seed') if k in document}
            row.update(exp)
            row.setdefault('status', 'not_run')
            directory = exp.get('reused_directory')
            if not directory and exp.get('id') and row.get('seed') is not None:
                receipts = sorted((path.parent/'runs'/f'{exp["id"]}_s{row["seed"]}').glob('attempt_*/result.json'))
                if receipts:
                    receipt = read_json(receipts[-1])
                    row['status'] = receipt.get('status', 'unknown')
                    row['_status_time'] = receipts[-1].stat().st_mtime_ns
                    directory = receipt.get('run_directory')
            if directory:
                row['directory'] = _ablation_path(directory, path.parent)
                log = Path(row['directory'])/'train_log.jsonl'
                if log.is_file():
                    row['_status_time'] = max(row.get('_status_time', 0), log.stat().st_mtime_ns)
                    values, end = {}, None
                    try:
                        for record in arch.read_jsonl(log):
                            if record.get('event') == 'test' and all(arch.finite(record.get(k)) for k in arch.METRICS):
                                values[str(int(record['global_step']))] = {k: record[k] for k in arch.METRICS}
                            elif record.get('event') == 'run_end':
                                end = record
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        warnings.append(f'{log}: {exc}')
                    row['evaluations'] = values
                    if end and values and row['status'] == 'not_run' and (
                            end.get('stop_reason') == 'early_stop' or
                            max(map(int, values)) == row.get('expected_steps', document.get('steps', 15000))):
                        row['status'] = 'complete'
                    row['stop_reason'] = (end or {}).get('stop_reason')
            add(row, path, 1)

    # Legacy summary-only folders remain usable, with explicit limited scope.
    for path in summaries:
        try:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for item in csv.DictReader(stream):
                    name = item.get('condition') or item.get('method')
                    if not name or (str(path.parent), name) in reported:
                        continue
                    row = dict(item, condition=name)
                    if '/' in name and not item.get('scene'):
                        row['scene'], row['condition'] = name.split('/', 1)
                    for key, prefixes in (('best', ('', 'best_', 'whole_best_')), ('final', ('final_',))):
                        point = {}
                        for metric, short in zip(arch.METRICS, ('psnr', 'ssim', 'mse')):
                            value = next((item[p+short] for p in prefixes if item.get(p+short) not in (None, '', '-')), None)
                            try:
                                point[metric] = float(value)
                            except (TypeError, ValueError):
                                pass
                        try:
                            point['step'] = int(float(item['best_step'])) if key == 'best' else 15000
                        except (KeyError, ValueError):
                            pass
                        row[key] = point
                    add(row, path, 2)
        except (OSError, csv.Error) as exc:
            warnings.append(f'{path.relative_to(root)}: {exc}')

    # Resolve a directory-less summary only when its logical identity has one run.
    known = {}
    for row in candidates:
        if row['_directory']:
            known.setdefault(row['_logical'], set()).add(row['_directory'])
    groups = {}
    for row in candidates:
        locations = known.get(row['_logical'], set())
        directory = row['_directory'] or (next(iter(locations)) if len(locations) == 1 else '')
        key = ('directory', directory) if directory else ('logical', *row['_logical'])
        groups.setdefault(key, []).append(row)

    output = []
    for group in groups.values():
        group.sort(key=lambda row: row['_rank'])
        merged = {}
        for row in group:
            merged.update({k: v for k, v in row.items() if v is not None and v != ''})
        points, evaluation_steps, conflicts, notes = {}, set(), set(), set()

        def observe(step, point):
            try:
                step = int(step)
            except (TypeError, ValueError):
                return
            if not isinstance(point, dict) or not all(arch.finite(point.get(k)) for k in arch.METRICS):
                return
            point = {k: point[k] for k in arch.METRICS}
            if step in points and any(abs(points[step][k]-point[k]) > 1e-10 for k in arch.METRICS):
                conflicts.add(step)
            points[step] = point

        for row in group:
            for step, point in row.get('evaluations', {}).items():
                observe(step, point)
                if str(step).isdigit() and int(step) in points:
                    evaluation_steps.add(int(step))
            summary = row.get('summary') or {}
            for point in (row.get('best'), row.get('whole_best'), summary.get('oracle_best'), row.get('paper_best')):
                if isinstance(point, dict):
                    observe(point.get('step'), point)
            final = summary.get('final') or row.get('final')
            if final:
                observe(final.get('step', 15000), final)
            if row.get('audit_errors'):
                notes.add('audit_errors='+json.dumps(row['audit_errors'], ensure_ascii=False))
        if conflicts:
            notes.add('conflicting_saved_steps='+','.join(map(str, sorted(conflicts)))+'; latest report takes precedence')
        best_step = max(points, key=lambda s: (points[s][arch.METRICS[0]], -s)) if points else None
        last_step = max(points) if points else None
        aliases = sorted({r['condition'] for r in group})
        # Fresh receipts can update stale pending reports, but cannot clear an
        # invalid status supplied by the latest saved scientific report.
        report_status = next((r.get('status') for r in reversed(group) if r['_rank'][0] == 3), None)
        status_sources = [r for r in group if r['_rank'][0] > 1 or r.get('status') != 'not_run'] or group
        status = (report_status if report_status == 'invalid' else
                  max(status_sources, key=lambda r: r['_status_time']).get('status', 'unknown'))
        record = dict(experiment_families=';'.join(sorted({r['_family'] for r in group})),
            scene=merged.get('scene'), views=merged.get('views'), seed=merged.get('seed'), repeat=merged.get('repeat'),
            condition=merged['condition'], condition_aliases=';'.join(aliases),
            module_label=merged.get('module_label'), G=merged.get('G'), R=merged.get('R'),
            role=merged.get('role', 'warmup' if all(n.startswith('W_') for n in aliases) else 'measured'),
            status=status, best_step=best_step,
            best_scope=(f'saved_evaluations:{min(evaluation_steps)}..{max(evaluation_steps)}' if evaluation_steps else 'saved_best_or_final_only'),
            evaluation_count=len(evaluation_steps), last_step=last_step,
            run_directory=next((r['_directory'] for r in reversed(group) if r['_directory']), ''),
            source_files=';'.join(sorted({r['_source'] for r in group})),
            settings=json.dumps(merged.get('settings', {}), ensure_ascii=False, sort_keys=True),
            pair_audits=json.dumps([a for r in group for a in r['_audits']], ensure_ascii=False, sort_keys=True),
            notes='; '.join(sorted(notes)))
        if not evaluation_steps and best_step is not None:
            record['best_scope'] = 'saved_best_or_final_only; full_history_not_available'
        # A final-only legacy CSV must not be relabeled as a best checkpoint.
        best_objects = [r.get(k) for r in group for k in ('best', 'whole_best', 'paper_best')]
        best_objects += [(r.get('summary') or {}).get('oracle_best') for r in group]
        has_best = bool(evaluation_steps or any(isinstance(p, dict) and p.get('step') is not None
                        and all(arch.finite(p.get(k)) for k in arch.METRICS) for p in best_objects))
        if not has_best:
            record['best_step'] = None
        for prefix, step in (('best', best_step if has_best else None), ('final_15000', 15000), ('last', last_step)):
            for metric, short in zip(arch.METRICS, ('psnr', 'ssim', 'mse')):
                record[prefix+'_'+short] = points.get(step, {}).get(metric)
        tail = [points[s] for s in range(14000, 15001, 100) if s in evaluation_steps]
        for metric, short in zip(arch.METRICS, ('psnr', 'ssim', 'mse')):
            record['late_mean_'+short] = sum(p[metric] for p in tail)/11 if len(tail) == 11 else None
        output.append(record)

    if not output:
        detail = '\n'.join(warnings)
        raise ValueError(f'No experiment rows found under {root}. Copy the saved reports/manifests into this directory.\n{detail}')
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and folder.name not in skip and not any(
                folder.name in r['experiment_families'].split(';') for r in output):
            warnings.append(f'{folder.name}: no saved experiment report/manifest rows found; not included')
    output.sort(key=lambda r: (str(r['scene'] or ''), int(r['views']) if str(r['views']).isdigit() else -1, str(r['seed'] or ''),
                               r['experiment_families'], r['condition'], r['run_directory']))
    fields = ['experiment_families', 'scene', 'views', 'seed', 'repeat', 'condition', 'condition_aliases',
        'module_label', 'G', 'R', 'role', 'status', 'best_step', 'best_psnr', 'best_ssim', 'best_mse',
        'best_scope', 'evaluation_count', 'final_15000_psnr', 'final_15000_ssim', 'final_15000_mse',
        'last_step', 'last_psnr', 'last_ssim', 'last_mse', 'late_mean_psnr', 'late_mean_ssim', 'late_mean_mse',
        'run_directory', 'source_files', 'settings', 'pair_audits', 'notes']
    destination = root/'all_ablation_results.csv'
    temporary = destination.with_name(f'.{destination.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'All ablation results: {len(output)} unique runs; {destination}', flush=True)
    print('Best SSIM/MSE use the same step as best PSNR. Saved statuses/audits are imported, not reverified. No training.', flush=True)
    for warning in warnings:
        print('WARNING: '+warning, flush=True)
    return dict(rows=output, output=str(destination), warnings=warnings)


def analyze_tissue_results(results, reference, guidance):
    """Use the actual parser/fusion/foreground contract, preserving abstentions."""
    from med_guidance.localization_diagnostics import summarize_results, adjacent_tissue_consistency
    from med_guidance.tissue_prior import LABELS, build_tissue_volume, foreground_mask, prepare_tissue_support
    guidance = replace(guidance, regularization_mode='tissue')
    summary = summarize_results(results)
    pairs = adjacent_tissue_consistency(results, guidance)
    support = build_tissue_volume(results, tuple(reference.shape), guidance)
    foreground = foreground_mask(reference, guidance)
    gated = support * foreground.unsqueeze(0)
    raw = Counter((roi['structure_name'] for result in results for roi in result.get('raw_rois', [])))
    matched = Counter((item['label'] for pair in pairs for item in pair['matched_labels']))
    rejection_counts = {label: Counter() for label in (*LABELS, 'unknown')}
    for result in results:
        for item in result.get('rejected_rois', []):
            label = item['roi']['structure_name']
            rejection_counts.setdefault(label, Counter()).update(item.get('reasons', []))
    classes = {}
    for index, label in enumerate(LABELS):
        before = int((support[index] > 0).sum())
        after = int((gated[index] > 0).sum())
        accepted = summary['accepted_labels'].get(label, 0)
        if not raw[label] and (not accepted):
            stage = 'no_parsed_class_labels'
        elif not accepted:
            stage = 'confidence_or_label_filter'
        elif not before:
            stage = 'adjacent_consensus_or_conflict_filter'
        elif not after:
            stage = 'air_gate'
        else:
            stage = 'retained'
        classes[label] = dict(parsed_labels=raw[label], accepted_labels=accepted, rejection_reasons=dict(rejection_counts[label]), matched_adjacent_cells=matched[label], consensus_voxels=before, after_air_gate_voxels=after, volume_fraction=after / reference.numel(), outcome=stage)
    error = None
    try:
        prepare_tissue_support(reference, support, guidance, require_both=True)
    except ValueError as exc:
        error = str(exc)
    per_slice = []
    for result in results:
        meta = result['metadata']
        confidences = {label: [float(roi['confidence']) for roi in result.get('raw_rois', []) if roi['structure_name'] == label] for label in (*LABELS, 'unknown')}
        per_slice.append(dict(slice_index=meta['slice_index'], status=result.get('status'), accepted_labels=dict(Counter((roi['structure_name'] for roi in result.get('rois', [])))), parsed_confidences=confidences, unqueried_cells=meta.get('unqueried_cells', [])))
    return dict(summary=summary, classes=classes, foreground_voxels=int(foreground.sum()), both_classes_retained=error is None, validation_error=error, adjacent_pairs=pairs, per_slice=per_slice)


def diagnose_tissue(args):
    import numpy as np
    import torch
    import yaml
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.slice_sampler import sample_slices
    from tools.offline_localize import reparse_tissue_results
    suite = args.suite.expanduser().resolve()
    if (suite / 'rerun_manifest.json').is_file():
        suite = suite / 'medgemma'
    manifest = semantic.verify(suite)
    protocol = manifest.get('inference_protocol', {})
    if protocol.get('id') == CONSENSUS_PROTOCOL:
        report = _consensus_read_json(suite / protocol['report'])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print('Validated recorded recovery protocol; no new inference or training.')
        return report
    cfg_path = suite / manifest['inference_config']
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    if guidance.semantic_task != 'tissue_grid':
        raise ValueError('This diagnostic requires tissue_grid inference')
    raw_path = suite / 'localization/medgemma_raw.json'
    if not raw_path.is_file():
        raise FileNotFoundError(f'No saved model answers: {raw_path}; inspect inference_console.log first')
    results = json.loads(raw_path.read_text(encoding='utf-8'))
    if not isinstance(results, list) or not results:
        raise ValueError('Saved model answers must be a nonempty list')
    snapshot = suite / 'snapshot/intermediate_volume.npy'
    volume = np.load(snapshot, allow_pickle=False)
    metadata = json.loads((suite / 'snapshot/snapshot.json').read_text(encoding='utf-8'))
    if metadata.get('source') != 'current_gaussian_reconstruction' or metadata.get('axis_order') != 'zyx' or list(volume.shape) != metadata.get('shape') or (not np.isfinite(volume).all()):
        raise ValueError('Expected the pinned reconstruction snapshot with matching zyx metadata')
    records = sample_slices(volume, cfg['data'], cfg['num_proj'], guidance)
    expected = {(record['metadata']['axis'], record['metadata']['slice_index']) for record in records}
    seen = set()
    for result in results:
        meta = result['metadata']
        key = (meta['axis'], meta['slice_index'])
        if key not in expected or key in seen or list(meta['volume_shape']) != list(volume.shape) or (meta.get('case_name') != cfg['data']) or (meta.get('view_num') != cfg['num_proj']):
            raise ValueError('Saved answer metadata differs from the prepared snapshot/config')
        seen.add(key)
    reference = torch.from_numpy(volume).float()
    saved = analyze_tissue_results(results, reference, guidance)
    reparsed = analyze_tissue_results(reparse_tissue_results(results, guidance), reference, guidance)
    complete_sampling = seen == expected
    if not complete_sampling:
        conclusion = 'incomplete_saved_sampling'
    elif not reparsed['both_classes_retained']:
        conclusion = 'insufficient_two_class_evidence'
    elif not saved['both_classes_retained']:
        conclusion = 'saved_parsing_differs_from_current_parser'
    else:
        conclusion = 'saved_support_passes_current_contract'
    report = dict(suite=str(suite), conclusion=conclusion, model_inference_started=False, training_started=False, protocol_changed=False, complete_sampling=complete_sampling, missing_centers=sorted(expected - seen), roi_min_confidence=guidance.roi_min_confidence, slice_stride=guidance.slice_stride, relative_foreground_threshold=guidance.relative_foreground_threshold, sha256=dict(raw=arch.digest(raw_path), config=arch.digest(cfg_path), snapshot=arch.digest(snapshot), tool=arch.digest(Path(__file__))), saved=saved, reparsed=reparsed)
    directory = suite / 'diagnostics'
    if suite not in directory.resolve().parents:
        raise ValueError('Diagnostic output directory escapes the suite')
    directory.mkdir(exist_ok=True)
    output = directory / 'tissue_support_report.json'
    if suite not in output.resolve().parents:
        raise ValueError('Diagnostic report path escapes the suite')
    arch.dump_json(output, report)
    print(json.dumps(dict(conclusion=conclusion, complete_sampling=complete_sampling, saved_summary=saved['summary'], saved_classes=saved['classes'], reparsed_classes=reparsed['classes'], report=str(output)), ensure_ascii=False, indent=2))
    print('CPU diagnosis only. No model inference, training, new priors, or acceptance-threshold changes.')
    return report


def body_region_mask(reference):
    """Reconstruction-only body envelope; intensity is NOT assumed to be HU."""
    import numpy as np
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    value = np.asarray(reference, dtype=np.float32)
    if value.ndim != 3 or min(value.shape) < 5 or not np.isfinite(value).all():
        raise ValueError('Body mask needs a finite 3D reconstruction, at least 5 voxels per axis')
    low, high = np.percentile(value, [.5, 99.5])
    if high <= low:
        raise ValueError('Insufficient reconstruction contrast for an adaptive body mask')
    normalized = np.clip((value - low) / (high - low), 0, 1)
    smooth = ndi.gaussian_filter(normalized, .8, mode='reflect')
    threshold = float(threshold_otsu(smooth, nbins=256))
    candidates = smooth > threshold
    structure = ndi.generate_binary_structure(3, 1)
    labels, count = ndi.label(candidates, structure=structure)
    sizes = np.bincount(labels.ravel())
    if not count:
        raise ValueError('No body candidate detected')
    minimum = max(8, int(np.ceil(sizes[1:].max() * .01)))
    keep = sizes >= minimum
    keep[0] = False
    retained = keep[labels]
    if not retained.any():
        raise ValueError('No substantial connected body candidate detected')
    # Edge padding avoids eroding anatomy at the first/last acquired slices.
    closed = ndi.binary_closing(np.pad(retained, 2, mode='edge'), structure=structure)[2:-2, 2:-2, 2:-2]
    # Axial filling preserves enclosed low-density anatomy even when its lumen
    # connects to the first/last z slice; 3D filling alone would lose that lumen.
    body = np.stack([ndi.binary_fill_holes(section) for section in closed]) | retained
    if body.all():
        raise ValueError('No exterior background detected; inspect the reconstruction/FOV')
    low_density = body & ~candidates
    masks = dict(body_mask=body, external_air_candidate=~body,
                 tissue_candidate=body & candidates, internal_low_density=low_density)
    metadata = dict(protocol='reconstruction_body_otsu_axial_fill_v1', hu_calibrated=False,
        normalization_percentiles=[.5, 99.5], normalization_lower=float(low), normalization_upper=float(high),
        gaussian_sigma_voxels=.8, otsu_threshold_normalized=threshold, histogram_bins=256,
        connectivity=6, minimum_component_voxels=minimum, retained_components=int(keep.sum()),
        closing_iterations=1, hole_fill='axial 2D, four-connected exterior',
        excluded_high_intensity_voxels=int((candidates & ~body).sum()),
        touches_lateral_fov=bool(body[:, (0, -1), :].any() or body[:, :, (0, -1)].any()),
        limitation='Heuristic envelope, not an anatomical segmentation or calibrated air measurement; inspect the overlay, especially with streaks, weak contrast or a cropped lateral FOV.')
    return masks, metadata


def _body_mask_preview(reference, masks, metadata, path, sampling_plan=None):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    low, high = metadata['normalization_lower'], metadata['normalization_upper']
    display = np.clip((reference - low) / (high - low), 0, 1)
    figure = Figure(figsize=(9, 9))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 3)
    for axis, name in enumerate(('z (axial)', 'y (coronal)', 'x (sagittal)')):
        for column, fraction in enumerate((.25, .5, .75)):
            index = int(round((reference.shape[axis] - 1) * fraction))
            if sampling_plan and sampling_plan['samples'] and axis == 0:
                levels = sorted({sample['z'] for sample in sampling_plan['samples']})
                index = levels[int(round((len(levels) - 1) * fraction))]
            ax = axes[axis, column]
            section = np.take(masks['body_mask'], index, axis=axis)
            enclosed = np.take(masks['internal_low_density'], index, axis=axis)
            ax.imshow(np.take(display, index, axis=axis), cmap='gray', vmin=0, vmax=1)
            if section.any() and not section.all():
                ax.contour(section.astype(float), levels=[.5], colors=['lime'], linewidths=.8)
            if enclosed.any():
                ax.imshow(np.ma.masked_where(~enclosed, enclosed), cmap=ListedColormap(['orange']),
                          vmin=0, vmax=1, alpha=.4, interpolation='nearest')
            for sample in (sampling_plan or {}).get('samples', []):
                z, y, x = sample['center_zyx']
                y0, x0, y1, x1 = sample['bounds_yx']
                if axis == 0 and z == index:
                    ax.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0,
                                           fill=False, edgecolor='cyan', linewidth=.8))
                elif axis == 1 and y0 <= index < y1:
                    ax.plot([x0-.5, x1-.5], [z, z], color='cyan', linewidth=.8)
                elif axis == 2 and x0 <= index < x1:
                    ax.plot([y0-.5, y1-.5], [z, z], color='cyan', linewidth=.8)
            ax.set_title(f'{name} = {index}', fontsize=10)
            ax.set_axis_off()
    subtitle = ('Cyan: new target cells and their plane intersections' if sampling_plan is not None
                else 'Reconstruction-only diagnostic; not HU-calibrated')
    figure.suptitle('Green: body envelope | Orange: retained internal low-density regions\n' + subtitle, fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, .94))
    figure.savefig(path, dpi=130)
    figure.clear()


def diagnose_body(args):
    """Export candidate masks for inspection without changing existing priors."""
    import numpy as np
    import torch
    import yaml
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.tissue_prior import foreground_mask, LABELS
    suite = args.suite.expanduser().resolve()
    if (suite / 'rerun_manifest.json').is_file():
        suite = suite / 'medgemma'
    manifest = semantic.verify(suite)
    snapshot = suite / 'snapshot/intermediate_volume.npy'
    cfg = yaml.safe_load((suite / manifest['inference_config']).read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    value = np.load(snapshot, allow_pickle=False)
    snapshot_meta = json.loads((snapshot.parent / 'snapshot.json').read_text(encoding='utf-8'))
    if (snapshot_meta.get('source') != 'current_gaussian_reconstruction'
            or snapshot_meta.get('axis_order') != 'zyx' or list(value.shape) != snapshot_meta.get('shape')):
        raise ValueError('Expected a pinned reconstruction snapshot with zyx metadata')
    masks, metadata = body_region_mask(value)
    old = foreground_mask(torch.from_numpy(value), guidance).numpy()
    body = masks['body_mask']
    coverage = {}
    tissue_path = suite / 'localization/tissue_volume.npy'
    if tissue_path.exists():
        tissue = np.load(tissue_path, allow_pickle=False)
        if (tissue.shape != (2, *value.shape) or not np.isfinite(tissue).all()
                or (tissue < 0).any() or (tissue > 1).any() or ((tissue > 0).sum(0) > 1).any()):
            raise ValueError('Saved tissue evidence is invalid')
        for index, label in enumerate(LABELS):
            support = (tissue[index] > 0) & old
            inside = int((support & body).sum())
            coverage[label] = dict(saved_support_voxels=int(support.sum()), inside_body_voxels=inside,
                outside_body_voxels=int((support & ~body).sum()), body_fraction=inside / int(body.sum()))
    output = suite / 'diagnostics/body_region'
    paths = [output / name for name in ('body_masks.npz', 'body_mask_preview.png', 'body_mask_report.json')]
    if any(suite not in path.resolve().parents for path in paths):
        raise ValueError('Body diagnostic output escapes the suite')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths[0], **masks, legacy_foreground=old)
    _body_mask_preview(value, masks, metadata, paths[1])
    report = dict(**metadata, shape_zyx=list(value.shape),
        snapshot_sha256=arch.digest(snapshot), tool_sha256=arch.digest(Path(__file__)),
        mask_sha256=arch.digest(paths[0]), inference_started=False, training_started=False,
        applied_to_training=False, uses_ground_truth=False,
        voxels={name: int(mask.sum()) for name, mask in masks.items()},
        volume_fractions={name: float(mask.mean()) for name, mask in masks.items()},
        legacy_foreground_voxels=int(old.sum()), legacy_foreground_fraction=float(old.mean()),
        legacy_foreground_removed_voxels=int((old & ~body).sum()),
        body_added_beyond_legacy_voxels=int((body & ~old).sum()), semantic_coverage=coverage,
        preview=str(paths[1]), masks=str(paths[0]))
    arch.dump_json(paths[2], report)
    print(json.dumps({key: report[key] for key in ('protocol', 'volume_fractions',
        'legacy_foreground_fraction', 'semantic_coverage', 'touches_lateral_fov', 'preview', 'masks')}, indent=2))
    print(f'CPU body-region diagnostic: {paths[2]}; existing priors and experiments unchanged.', flush=True)
    return report


def _queried_body_cells(results, shape, grid, case, views):
    """Read positions only, including abstentions and failed/low-confidence queries."""
    if not isinstance(results, list):
        raise ValueError('Expected the saved per-slice query list')
    seen = set()
    for result in results:
        meta = result['metadata']
        if (meta.get('axis') != 'axial' or meta.get('volume_shape') != list(shape)
                or meta.get('case_name') != case or meta.get('view_num') != views
                or meta.get('tissue_grid_size') != grid):
            raise ValueError('Saved query geometry differs from body sampling geometry')
        z = meta['slice_index']
        if type(z) is not int or not 0 <= z < shape[0]:
            raise ValueError('Invalid saved slice index')
        if 'queries' not in result:
            raise ValueError('Explicit saved query targets are required to avoid duplicate queries')
        for query in result['queries']:
            qmeta = query.get('metadata', meta)
            if any(qmeta.get(key, meta[key]) != meta[key] for key in
                   ('slice_index', 'axis', 'volume_shape', 'case_name', 'view_num', 'tissue_grid_size')):
                raise ValueError('Query and slice geometry disagree')
            if not query.get('targets'):
                raise ValueError('Missing saved query targets; cannot verify non-repetition')
            for target in query['targets']:
                cell = target['cell_id']
                if type(cell) is not int or not 0 <= cell < grid * grid:
                    raise ValueError('Invalid saved cell index')
                seen.add((z, cell))
    return seen


def body_sampling_positions(body, queried, grid=8, stride=8, count=64, minimum_fraction=.5):
    """Deterministic spatial coverage; no tissue, confidence or intensity input."""
    import numpy as np
    body = np.asarray(body)
    if (body.ndim != 3 or body.dtype != np.bool_ or not body.any()
            or min(body.shape[1:]) < grid or grid < 1 or stride < 1 or count < 1
            or not 0 < minimum_fraction <= 1):
        raise ValueError('Invalid body mask or sampling parameters')
    depth, height, width = body.shape
    centers = list(range(stride, depth, stride)) or [depth // 2]
    samples, excluded, duplicates = [], 0, 0
    scale = np.maximum(np.asarray(body.shape) - 1, 1)
    for z in centers:
        for cell in range(grid * grid):
            row, col = divmod(cell, grid)
            y0, y1 = row * height // grid, (row + 1) * height // grid
            x0, x1 = col * width // grid, (col + 1) * width // grid
            local = body[z, y0:y1, x0:x1]
            fraction = float(local.mean())
            if fraction < minimum_fraction:
                excluded += 1
                continue
            if (z, cell) in queried:
                duplicates += 1
                continue
            # Keep the representative point inside the mask even in a curved cell.
            pixels = np.argwhere(local) + np.array([y0, x0])
            middle = np.array([(y0+y1-1)/2, (x0+x1-1)/2])
            y, x = pixels[np.argmin(((pixels - middle)**2).sum(1))]
            samples.append(dict(id=f'z{z:04d}_c{cell:03d}', z=z, cell_id=cell,
                center_zyx=[z, int(y), int(x)], bounds_yx=[y0, x0, y1, x1], body_fraction=fraction))
    points = np.array([s['center_zyx'] for s in samples], dtype=np.float64).reshape(-1, 3) / scale
    distance = np.full(len(samples), np.inf)
    for z, cell in sorted(queried):
        row, col = divmod(cell, grid)
        center = np.array([z, (row*height//grid+(row+1)*height//grid-1)/2,
                           (col*width//grid+(col+1)*width//grid-1)/2]) / scale
        distance = np.minimum(distance, ((points-center)**2).sum(1))
    chosen = []
    for _ in range(min(count, len(samples))):
        if not queried and not chosen:
            # First point nearest the candidate centroid; remaining points fill gaps.
            index = int(np.argmin(((points - points.mean(0))**2).sum(1)))
        else:
            index = int(np.argmax(distance))
        sample = dict(samples[index], selection_order=len(chosen) + 1)
        chosen.append(sample)
        distance = np.minimum(distance, ((points-points[index])**2).sum(1))
        distance[index] = -1
    return dict(protocol='body_mask_spatial_sampling_v1', grid_size=grid, slice_stride=stride,
        requested_samples=count, selected_samples=len(chosen), minimum_body_fraction=minimum_fraction,
        candidate_count=len(samples), excluded_by_mask=excluded, already_queried_at_candidate_centers=duplicates,
        previous_unique_queries=len(queried), selection='greedy farthest point from previous and new samples in normalized zyx FOV; deterministic ties',
        uses_tissue_labels=False, uses_intensity_ranking=False, samples=chosen)


def _body_sampling_context(suite):
    import numpy as np
    import yaml
    suite = suite.expanduser().resolve()
    if (suite / 'rerun_manifest.json').is_file():
        suite = suite / 'medgemma'
    manifest = semantic.verify(suite)
    cfg = yaml.safe_load((suite / manifest['inference_config']).read_text(encoding='utf-8'))
    directory = suite / 'diagnostics/body_region'
    mask_path, report_path = directory / 'body_masks.npz', directory / 'body_mask_report.json'
    if not mask_path.is_file() or not report_path.is_file():
        raise FileNotFoundError('Run --diagnose-body once to save the body mask before planning positions')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    snapshot = suite / 'snapshot/intermediate_volume.npy'
    if (report['snapshot_sha256'] != arch.digest(snapshot) or report['mask_sha256'] != arch.digest(mask_path)
            or report['protocol'] != 'reconstruction_body_otsu_axial_fill_v1'):
        raise ValueError('Body mask/report does not match the saved reconstruction')
    value = np.load(snapshot, allow_pickle=False)
    with np.load(mask_path, allow_pickle=False) as archive:
        masks = {key: archive[key] for key in ('body_mask', 'internal_low_density')}
    if masks['body_mask'].shape != value.shape or list(value.shape) != report['shape_zyx']:
        raise ValueError('Body mask geometry differs from the reconstruction')
    raw_path = suite / 'localization/medgemma_raw.json'
    grid = cfg['med_guidance']['tissue_grid_size']
    queried = _queried_body_cells(json.loads(raw_path.read_text(encoding='utf-8')),
                                  value.shape, grid, cfg['data'], cfg['num_proj'])
    inputs = [snapshot, mask_path, report_path, raw_path, suite / manifest['inference_config']]
    return suite, cfg, value, masks, report, queried, {p.relative_to(suite).as_posix(): arch.digest(p) for p in inputs}


def _body_sampling_plan(context, stride, count, minimum_fraction):
    suite, cfg, value, masks, report, queried, inputs = context
    plan = body_sampling_positions(masks['body_mask'], queried, cfg['med_guidance']['tissue_grid_size'],
                                   stride, count, minimum_fraction)
    plan.update(shape_zyx=list(value.shape), case_name=cfg['data'], views=cfg['num_proj'],
        input_sha256=inputs,
        model_inference_started=False, training_started=False,
        note='Positions only: no bone/soft-tissue classification, label fusion, TV prior or training is performed.')
    return plan


def plan_body_sampling(args):
    context = _body_sampling_context(args.suite)
    suite, cfg, value, masks, report, queried, inputs = context
    plan = _body_sampling_plan(context, args.sampling_stride, args.new_samples, args.minimum_body_fraction)
    output = suite / 'body_sampling_v1'
    paths = [output / name for name in ('sampling_plan.json', 'sampling_preview.png')]
    if any(suite not in path.resolve().parents for path in paths):
        raise ValueError('Sampling output escapes the suite')
    output.mkdir(exist_ok=True)
    if paths[0].exists():
        if json.loads(paths[0].read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing sampling plan or inputs differ; preserve the fixed plan and use its original parameters')
        print('Reusing the existing sampling plan; no new positions added.', flush=True)
    else:
        arch.dump_json(paths[0], plan)
    if not paths[1].exists():
        _body_mask_preview(value, masks, report, paths[1], sampling_plan=plan)
    print(json.dumps({key: plan[key] for key in ('protocol', 'requested_samples', 'selected_samples',
        'candidate_count', 'previous_unique_queries', 'uses_tissue_labels', 'uses_intensity_ranking')}, indent=2))
    print(f'CPU plan: {paths[0]}\nPreview: {paths[1]}\nNo model inference or training started.', flush=True)
    return plan


BODY_ASSESSMENT_PROTOCOL = 'body_patch_assessment_v1'
BODY_ASSESSMENT_PROMPT = '''Assess the region INSIDE the white rectangle in this axial sparse-view CT reconstruction.
The rectangle is an annotation, not a boundary of anatomy. Surroundings provide context.
This image uses the full relative intensity range of the saved reconstruction, not calibrated HU.
Assess only visible image evidence. Do not infer unseen anatomy, name tissue classes, or diagnose disease.
structure_visibility: 0 means no discernible internal structure or boundaries, 0.5 means some
discernible structure with ambiguity, 1 means clearly discernible structure and boundaries.
artifact_interference: 0 means no apparent interference, 0.5 means moderate interference,
1 means streaks, speckles or blur dominate the target. Brightness alone is not structure.
confidence expresses certainty in these visual assessments, not a calibrated probability.
A genuinely uniform region can have low structure_visibility without high artifact_interference.
If the target cannot be assessed, abstain; do not guess. Return exactly one JSON object with
assessable (boolean), structure_visibility, artifact_interference and confidence, no extra keys,
explanation or markdown. Scores are numbers in [0,1]. For abstention use exactly
{"assessable":false,"structure_visibility":null,"artifact_interference":null,"confidence":0.0}.'''


def parse_body_assessment(raw):
    import math
    from med_guidance.medgemma_localizer import extract_final_answer

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate assessment key')
            result[key] = value
        return result

    value = json.loads(extract_final_answer(raw), object_pairs_hook=unique_keys)
    fields = {'assessable', 'structure_visibility', 'artifact_interference', 'confidence'}
    if not isinstance(value, dict) or set(value) != fields or type(value['assessable']) is not bool:
        raise ValueError('Expected the class-agnostic assessment schema')
    for key in fields - {'assessable'}:
        number = value[key]
        if not value['assessable'] and key != 'confidence':
            if number is not None:
                raise ValueError('Abstention requires null assessment scores')
        elif type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f'Invalid assessment {key}')
    if not value['assessable'] and value['confidence'] != 0:
        raise ValueError('Abstention requires zero confidence')
    return value


def _body_assessment_result(raw):
    try:
        value = parse_body_assessment(raw)
        return dict(status='assessed' if value['assessable'] else 'abstained', assessment=value)
    except (ValueError, TypeError) as exc:
        return dict(status='invalid_response', assessment=None, error=str(exc))


def _body_response_diagnosis(result, limit=256):
    """Classify saved generation failures without using drafts as final scores."""
    import re
    raw = result.get('raw', '').strip()
    meta = result.get('metadata', {})
    tokens = meta.get('generated_tokens')
    special = result.get('raw_with_special_tokens') or raw
    ended = bool(re.search(r'(?:<end_of_turn>|<eos>)\s*$', special)) or meta.get('generation_ended_with_eos', False)
    hit_limit = (meta.get('generation_hit_token_limit') is True and type(tokens) is int
                 and tokens >= limit and not ended)
    reason = result.get('status', 'unknown')
    if reason == 'invalid_response':
        reason = 'invalid_format_or_schema'
        if re.match(r'^<unused94>thought(?:\s|$)', raw) and '<unused95>' not in raw:
            reason = 'token_limit_before_final' if hit_limit else 'missing_final_boundary'
        elif hit_limit and raw.count('<unused95>') <= 1:
            # Detect an unfinished final object, never extract numbers from a draft.
            final = raw.partition('<unused95>')[2] if '<unused95>' in raw else raw
            final = re.sub(r'^```(?:json)?\s*', '', final.strip(), flags=re.IGNORECASE)
            if final.startswith('{') and not final.rstrip().endswith(('}', '```')):
                reason = 'token_limit_in_final_json'
    return dict(reason=reason, generated_tokens=tokens, generation_hit_token_limit=meta.get('generation_hit_token_limit'),
                max_new_tokens=limit, retryable_truncation=reason in ('token_limit_before_final', 'token_limit_in_final_json'))


def _body_generation_settings(directory, job, receipt, count):
    """Validate the one permitted 256 -> 1024 recovery and its immutable source."""
    settings = receipt.get('generation', dict(max_new_tokens=256)) if receipt else dict(max_new_tokens=256)
    if settings == dict(max_new_tokens=256):
        return settings
    if (set(settings) != {'max_new_tokens', 'recovery_protocol', 'source_attempt', 'source_sha256'}
            or settings['max_new_tokens'] != 1024 or settings['recovery_protocol'] != 'body_token_limit_recovery_v1'
            or type(settings['source_attempt']) is not int or not 0 < settings['source_attempt'] < count):
        raise ValueError('Invalid body generation recovery settings')
    source = directory / 'queries' / job['id'] / f'attempt_{settings["source_attempt"]:03d}' / 'result.json'
    old = _consensus_read_json(source)
    if (arch.digest(source) != settings['source_sha256'] or old['job'] != job or old['status'] != 'complete'
            or arch.digest(source.with_name('input.png')) != old['input_sha256']
            or old.get('generation', dict(max_new_tokens=256)) != dict(max_new_tokens=256)
            or not _body_response_diagnosis(old['result'])['retryable_truncation']):
        raise ValueError('Original token-limited response changed or is not eligible for recovery')
    return settings


def _body_query_images(reference, plan):
    """Same wide single-patch rendering; planned positions bypass tissue selection."""
    import numpy as np
    from PIL import Image
    from med_guidance.tissue_single import single_image
    if not np.isfinite(reference).all() or float(reference.max()) <= float(reference.min()):
        raise ValueError('Expected a finite, nonconstant reconstruction')
    low, high = float(reference.min()), float(reference.max())
    display = np.uint8(np.clip((reference - low) / (high - low), 0, 1) * 255)
    queries = {}
    for job in plan['samples']:
        image, transform = single_image(Image.fromarray(display[job['z']]).convert('RGB'), job, plan['grid_size'])
        queries[job['id']] = dict(image=image, metadata=dict(axis='axial', slice_index=job['z'],
            case_name=plan['case_name'], view_num=plan['views'], volume_shape=plan['shape_zyx'],
            cell_id=job['cell_id'], bounds_yx=job['bounds_yx'], transform=transform,
            normalization=dict(method='frozen_reconstruction_min_max', lower=low, upper=high,
                               hu_calibrated=False)))
    return queries


def _predict_body_assessment(localizer, query):
    """Use the existing local loader with the new prompt, never its tissue prompt."""
    import torch
    processor, model = localizer.processor, localizer.model
    content = [dict(type='image', image=query['image']), dict(type='text', text=BODY_ASSESSMENT_PROMPT)]
    text = processor.apply_chat_template([dict(role='user', content=content)],
                                        add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[query['image']], return_tensors='pt', do_pan_and_scan=False)
    query['metadata']['processor_input_shapes'] = {k: list(v.shape) for k, v in inputs.items() if hasattr(v, 'shape')}
    inputs = inputs.to(localizer.config.medgemma_device)
    if 'pixel_values' in inputs:
        inputs['pixel_values'] = inputs['pixel_values'].to(dtype=model.dtype)
    # Include Gemma's end-of-turn marker to avoid continuing into another answer.
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
    turn_end = processor.tokenizer.get_vocab().get('<end_of_turn>')
    if turn_end is not None and turn_end not in eos:
        eos.append(turn_end)
    kwargs = dict(max_new_tokens=localizer.config.max_new_tokens, do_sample=False, num_beams=1, num_return_sequences=1)
    if eos:
        kwargs['eos_token_id'] = eos
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    tokens = output[0, inputs['input_ids'].shape[-1]:]
    ended = bool(tokens.numel() and int(tokens[-1]) in eos)
    query['metadata'].update(generated_tokens=int(tokens.numel()), eos_token_ids=eos,
                            generation_ended_with_eos=ended,
                            generation_hit_token_limit=int(tokens.numel()) >= localizer.config.max_new_tokens and not ended)
    query['raw_with_special_tokens'] = processor.decode(tokens, skip_special_tokens=False)
    return processor.decode(tokens, skip_special_tokens=True)


def _body_assessment_summary(directory, plan, save=True):
    results, counts = [], Counter()
    for job in plan['samples']:
        receipt, _ = _consensus_latest_query(directory, job)
        status = receipt['status'] if receipt else 'pending'
        item = dict(job=job, status=status)
        if receipt and 'generation' in receipt:
            item['generation'] = receipt['generation']
        if status == 'complete':
            item.update(receipt['result'])
        counts[item['status']] += 1
        results.append(item)
    summary = dict(protocol=BODY_ASSESSMENT_PROTOCOL, selected_samples=len(results),
        status_counts=dict(counts), complete=sum(counts[k] for k in ('assessed', 'abstained', 'invalid_response')) == len(results),
        uses_tissue_labels=False, applied_to_training=False, results=results,
        note='Sparse visual model ratings only; confidence is not calibrated. No unsampled voxels are labeled.')
    if save:
        arch.dump_json(directory / 'assessment_results.json', summary)
    return summary


def _diagnose_body_assessment(directory, plan):
    saved = _body_assessment_summary(directory, plan, save=False)
    reasons, errors, eligible, details = Counter(), Counter(), [], []
    for item in saved['results']:
        limit = item.get('generation', {}).get('max_new_tokens', 256)
        diagnosis = _body_response_diagnosis(item, limit)
        reasons[diagnosis['reason']] += 1
        if item['status'] == 'invalid_response':
            errors[item.get('error', 'unknown')] += 1
            details.append(dict(id=item['job']['id'], **diagnosis))
            if limit == 256 and diagnosis['retryable_truncation']:
                eligible.append(item['job']['id'])
    report = dict(protocol=BODY_ASSESSMENT_PROTOCOL, selected_samples=saved['selected_samples'],
        status_counts=saved['status_counts'], complete=saved['complete'], reason_counts=dict(reasons),
        error_counts=dict(errors), eligible_256_to_1024=len(eligible), eligible_ids=eligible, invalid_details=details,
        model_inference_started=False, training_started=False)
    path = directory / 'response_diagnostic.json'
    arch.dump_json(path, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('eligible_ids', 'invalid_details')}, indent=2), flush=True)
    print(f'CPU response diagnosis: {path}', flush=True)
    return report


def infer_body_sampling(args):
    from contextlib import ExitStack
    diagnosis_only = getattr(args, 'diagnose_body_assessment', False)
    gpu = arch.resolve_gpus(SimpleNamespace(gpus=[args.inference_gpu or args.gpus[0]]))[0]
    if not diagnosis_only:
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    root = args.suite.expanduser().resolve()
    suite = root / 'medgemma' if (root / 'rerun_manifest.json').is_file() else root
    with ExitStack() as locks:
        if (suite.parent / 'rerun_manifest.json').is_file():
            locks.enter_context(_consensus_exclusive(suite.parent / 'active_full_rerun.lock'))
        locks.enter_context(_consensus_exclusive(suite / 'active_run.lock'))
        context = _body_sampling_context(suite)
        _, cfg, reference, _, _, _, _ = context
        directory = suite / 'body_sampling_v1'
        plan_path = directory / 'sampling_plan.json'
        if not plan_path.is_file():
            raise FileNotFoundError('Run --plan-body-sampling first; inference requires a saved fixed plan')
        plan = _consensus_read_json(plan_path)
        expected = _body_sampling_plan(context, plan['slice_stride'], plan['requested_samples'], plan['minimum_body_fraction'])
        if plan != expected:
            raise ValueError('Saved sampling plan or inputs changed; refuse to move or repeat query positions')
        from med_guidance.guidance_config import GuidanceConfig
        from med_guidance.medgemma_localizer import MedGemmaLocalizer
        guidance = replace(GuidanceConfig.from_dict(cfg['med_guidance']), medgemma_device='cuda:0',
                           max_new_tokens=256, model_lifecycle='load_on_demand')
        if args.model_path:
            guidance = replace(guidance, model_path=str(args.model_path.expanduser().resolve()))
        queries = _body_query_images(reference, plan)
        contract = dict(protocol=BODY_ASSESSMENT_PROTOCOL, plan_sha256=arch.digest(plan_path),
            prompt=BODY_ASSESSMENT_PROMPT, model_sha256=_consensus_read_json(suite / 'model_sha256.json'),
            model_dtype=guidance.model_dtype, max_new_tokens=guidance.max_new_tokens,
            do_sample=False, do_pan_and_scan=False, display='full_range_single_patch_384',
            uses_tissue_labels=False, applied_to_training=False)
        contract_path = directory / 'inference_manifest.json'
        if contract_path.exists() and _consensus_read_json(contract_path)['contract'] != contract:
            raise ValueError('Body inference contract changed; preserve existing answers')
        pending = []
        for job in plan['samples']:
            previous, count = _consensus_latest_query(directory, job)
            generation = _body_generation_settings(directory, job, previous, count)
            if previous:
                if not contract_path.exists() or previous['job'] != job:
                    raise ValueError('Cached query differs from the fixed plan/contract')
                if previous['status'] == 'complete':
                    from PIL import Image
                    import numpy as np
                    image = directory / 'queries' / job['id'] / f'attempt_{count:03d}' / 'input.png'
                    with Image.open(image) as saved:
                        same = np.array_equal(np.asarray(saved), np.asarray(queries[job['id']]['image']))
                    parsed = _body_assessment_result(previous['result']['raw'])
                    if (arch.digest(image) != previous['input_sha256'] or not same
                            or any(previous['result'].get(k) != v for k, v in parsed.items())):
                        raise ValueError('Cached body input or answer changed')
                    if (not diagnosis_only and getattr(args, 'retry_truncated', False)
                            and generation['max_new_tokens'] == 256
                            and _body_response_diagnosis(previous['result'])['retryable_truncation']):
                        source = directory / 'queries' / job['id'] / f'attempt_{count:03d}' / 'result.json'
                        pending.append((job, count + 1, dict(max_new_tokens=1024,
                            recovery_protocol='body_token_limit_recovery_v1', source_attempt=count,
                            source_sha256=arch.digest(source))))
                    continue
                if diagnosis_only:
                    continue
                if previous['status'] != 'failed' or not previous.get('finished') or not args.retry_failed:
                    raise RuntimeError(f"Query {job['id']}: inspect its attempt; --retry-failed only retries finished failed generation")
            pending.append((job, count + 1, generation))
        if diagnosis_only:
            return _diagnose_body_assessment(directory, plan)
        print(f'Fixed body sampling: {len(plan["samples"])} positions; {len(pending)} pending; GPU {gpu}.', flush=True)
        print(f'Pending token budgets: {dict(Counter(g["max_new_tokens"] for _, _, g in pending))}', flush=True)
        if args.dry_run:
            print('Validated saved positions and cached replies; no model loaded.', flush=True)
            return
        if pending:
            print('Checking local MedGemma weights and processor against the saved inference fingerprint.', flush=True)
            if semantic.model_fingerprint(guidance.model_path) != contract['model_sha256']:
                raise ValueError('MedGemma weights/processor differ from the saved inference')
        if not contract_path.exists():
            arch.dump_json(contract_path, dict(contract=contract, started=utc_now(),
                entry_source_sha256=arch.digest(Path(__file__))))
        localizer = MedGemmaLocalizer(guidance) if pending else None
        try:
            if localizer:
                from med_guidance.inference_lock import medgemma_inference_slot
                locks.enter_context(medgemma_inference_slot(replace(guidance, inference_slots_per_gpu=1)))
                localizer.load()
            for job, number, generation in pending:
                localizer.config = replace(guidance, max_new_tokens=generation['max_new_tokens'])
                query = queries[job['id']]
                attempt = directory / 'queries' / job['id'] / f'attempt_{number:03d}'
                attempt.mkdir(parents=True, exist_ok=False)
                query['image'].save(attempt / 'input.png')
                receipt = dict(status='running', started=utc_now(), job=job, physical_gpu=gpu,
                               input_sha256=arch.digest(attempt / 'input.png'), generation=generation)
                arch.dump_json(attempt / 'result.json', receipt)
                print(f'Assessing {job["id"]} ({job["selection_order"]}/{len(plan["samples"])}).', flush=True)
                try:
                    raw = _predict_body_assessment(localizer, query)
                    receipt.update(status='complete', result=dict(_body_assessment_result(raw), raw=raw,
                        raw_with_special_tokens=query.get('raw_with_special_tokens'), metadata=query['metadata']))
                except BaseException as exc:
                    receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    receipt['finished'] = utc_now()
                    arch.dump_json(attempt / 'result.json', receipt)
        finally:
            if localizer:
                localizer.release()
            summary = _body_assessment_summary(directory, plan)
            print(json.dumps({k: summary[k] for k in ('protocol', 'selected_samples', 'status_counts', 'complete')}, indent=2), flush=True)
            print(f'Body assessment results: {directory / "assessment_results.json"}', flush=True)
        return summary


def body_reconstruction_targets(body, plan, events=10, per_cell=8):
    """Frozen spatial proposals: equal cell quotas, farthest voxels within each slab."""
    import numpy as np
    body = np.asarray(body)
    if body.dtype != np.bool_ or list(body.shape) != plan['shape_zyx'] or not plan['samples']:
        raise ValueError('Body targets require a matching mask and a nonempty saved sampling plan')
    targets = [[] for _ in range(events)]
    stride = plan['slice_stride']
    scale = np.maximum(np.asarray(body.shape) - 1, 1)
    for job in plan['samples']:
        y0, x0, y1, x1 = job['bounds_yx']
        z0, z1 = max(0, job['z'] - stride//2), min(body.shape[0], job['z'] + (stride+1)//2)
        voxels = np.argwhere(body[z0:z1, y0:y1, x0:x1]) + [z0, y0, x0]
        if not len(voxels):
            continue
        points = voxels / scale
        distance = np.full(len(voxels), np.inf)
        first = int(np.argmin(((voxels - job['center_zyx'])**2).sum(1)))
        for n in range(min(events * per_cell, len(voxels))):
            i = first if n == 0 else int(np.argmax(distance))
            targets[n//per_cell].append(int(np.ravel_multi_index(voxels[i], body.shape)))
            distance = np.minimum(distance, ((points-points[i])**2).sum(1))
            distance[i] = -1
    flat = [i for group in targets for i in group]
    if len(flat) != len(set(flat)) or not flat:
        raise ValueError('Target slabs overlap or contain no new positions')
    return targets


class BodySamplingReconstruction:
    """Geometry fixes candidate locations; observed rays decide whether to accept."""
    def __init__(self, body, targets, config, settings, log):
        import numpy as np
        self.body = np.asarray(body, dtype=bool)
        self.targets, self.training_config, self.settings, self.log = targets, config, settings, log
        self.manager = None
        self.events = []

    def __call__(self, model, grid, projector, observed, step):
        import torch
        from unittest.mock import patch
        from med_guidance.budgeted_allocation import propose_transport, apply_proposal
        from med_guidance.gaussian_tracker import GaussianTracker
        from med_guidance.frozen_volume_regularizer import assert_fixed_count
        s = self.settings
        if step < s['first_step'] or step > s['last_step'] or (step-s['first_step']) % s['interval']:
            return
        event_index = (step-s['first_step']) // s['interval']
        if event_index != len(self.events):
            raise RuntimeError('Body guidance events must execute exactly once in order')
        if tuple(grid.shape[1:4]) != self.body.shape:
            raise ValueError('Body sampling and training grid shapes differ')
        assert_fixed_count(model, self.training_config['max_gaussians'])
        if self.manager is None:
            # Existing rows have no recorded birth ages; do not invent maturity evidence.
            self.manager = SimpleNamespace(model=model, training_config=self.training_config,
                tracker=GaussianTracker(model.get_xyz, iteration=5000), semantic_reference_sha256=None,
                config=SimpleNamespace(allocation_operator='legacy_reset', allocation_mode='physical',
                    allocation_max_slots=s['max_slots'], allocation_min_age=0, allocation_cooldown=0,
                    regional_sigma_voxels=1., regional_max_intensity=.05))
        manager = self.manager
        if manager.model is not model:
            raise ValueError('Body guidance must operate on one reconstruction')
        manager.iteration = step - 1
        ids = torch.tensor(self.targets[event_index], dtype=torch.long)
        if len(ids) and not self.body.reshape(-1)[ids.numpy()].all():
            raise ValueError('A proposed target lies outside the frozen body mask')

        def select(demand, count, config, prior=None):
            if prior is not None:
                raise ValueError('Body sampling cannot consume semantic scores')
            positive = ids[demand.cpu().reshape(-1)[ids] > 0]
            chosen = positive[:count]
            return chosen, dict(semantic_replacements=0, planned_targets=len(ids),
                                positive_demand_targets=len(positive), target_rule='frozen_spatial_order')

        with torch.no_grad(), patch('med_guidance.budgeted_allocation.select_targets', select):
            event, proposal = propose_transport(manager, grid, projector, observed)
            event = apply_proposal(manager, grid, projector, observed, event, proposal)
        assert_fixed_count(model, self.training_config['max_gaussians'])
        event.update(event='body_sampling_reallocation', global_step=step, protocol=s['protocol'],
                     event_index=event_index, planned_targets=len(ids), uses_medgemma=False)
        self.events.append(event)
        self.log(event)


def _instrument_body_trainer(source):
    # Python handles a UTF-8 BOM when loading a file, but compile(str) does not.
    if source.startswith('\ufeff'):
        source = source[1:]
    anchor = ('        if growth_comparison is not None:\n'
              '            growth_comparison.observe(iteration+1)\n'
              '        # END GROWTH_COMPARISON_HOOK\n')
    if source.count(anchor) != 1:
        raise ValueError('Expected one per-iteration growth hook in the pinned trainer')
    return source.replace(anchor, anchor +
        '        _body_sampling_step(gaussians, grid, ct_projector, projs, iteration+1)\n')


def _body_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in
        (body_reconstruction_targets, BodySamplingReconstruction, _instrument_body_trainer, _body_training_worker))


def verify_body_reconstruction(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'body_sampling_reconstruction_v1' or manifest.get('scene') != 'abdomen'
            or manifest.get('views') != 6 or len(manifest['experiments']) != 1
            or manifest['experiments'][0]['condition'] != 'B1_body_sampling'):
        raise ValueError('Expected the single abdomen/6 body-sampling branch')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError(f'Body reconstruction source artifact changed: {path}')
    if hashlib.sha256(_body_operator_source().encode()).hexdigest() != manifest['operator_sha256']:
        raise ValueError('Prepared body reconstruction implementation changed')
    for name, sha in manifest['artifact_sha256'].items():
        if arch.digest(suite/name) != sha:
            raise ValueError(f'Prepared body reconstruction artifact changed: {name}')
    return manifest


def prepare_body_reconstruction(root):
    import hashlib
    import numpy as np
    import yaml
    suite = root/'body_reconstruction_v1'
    if suite.exists():
        return suite, verify_body_reconstruction(suite)
    full.read_plan(root)
    baseline = full.verify_baseline(root)
    parent = capacity.unique(baseline, 'T4_growth_edge')
    row = capacity.load_row(root/'baseline', baseline, parent)
    if row['status'] != 'complete':
        raise ValueError('Complete T4 is required as the reused control; no T4 rerun is scheduled')
    context = _body_sampling_context(root)
    semantic_suite, _, _, masks, _, _, _ = context
    plan_path = semantic_suite/'body_sampling_v1/sampling_plan.json'
    plan = _consensus_read_json(plan_path)
    if plan != _body_sampling_plan(context, plan['slice_stride'], plan['requested_samples'], plan['minimum_body_fraction']):
        raise ValueError('Saved body sampling plan changed')
    config = copy.deepcopy(capacity.read_config(root/'baseline', parent))
    if (config['data'] != 'abdomen' or config['num_proj'] != 6 or config['max_gaussians'] != 300000
            or config.get('med_guidance', {}).get('enabled') or config['frozen_regularization_mode'] != 'structure'
            or parent['fork_step'] != 5000 or config['max_iter'] < 6000):
        raise ValueError('Expected the completed abdomen/6 T4 growth/edge configuration')
    settings = dict(protocol='body_sampling_reallocation_v1', first_step=5100, last_step=6000,
                    interval=100, events=10, per_cell=8, max_slots=8*len(plan['samples']))
    targets = body_reconstruction_targets(masks['body_mask'], plan, settings['events'], settings['per_cell'])
    config['body_sampling_reconstruction'] = settings
    source = _body_operator_source()
    paths = [root/'rerun_manifest.json', root/'baseline/manifest.json', root/'baseline'/parent['config'],
             Path(row['directory'])/'train_log.jsonl', Path(row['directory'])/'summary.json', plan_path,
             *[semantic_suite/p for p in plan['input_sha256']],
             Path(parent['resume_checkpoint']), Path(parent['frozen_volume_prior'])]
    # The control's metrics come from its audited log; some historical trainers omit summary.json.
    paths = [p for p in paths if p.name != 'summary.json' or p.is_file()]
    manifest = dict(kind='body_sampling_reconstruction_v1', scene='abdomen', views=6, seed=2027,
        repeats=1, steps=config['max_iter'], fork_step=5000, created=utc_now(),
        gradient_fraction=baseline['gradient_fraction'], acquisition_protocol=baseline['acquisition_protocol'],
        source_sha256=baseline['source_sha256'], datasets=baseline['datasets'],
        external_sha256={str(p): arch.digest(p) for p in paths},
        operator_sha256=hashlib.sha256(source.encode()).hexdigest(), settings=settings,
        control_suite=str(root/'baseline'), control_condition='T4_growth_edge',
        control_directory=row['directory'], experiments=[], uses_medgemma=False,
        interpretation='T4 plus body sampling and count-preserving transport; not an isolated mask-effect ablation')
    suite.mkdir()
    (suite/'configs').mkdir()
    path = suite/'configs/abdomen_v6_B1_body_sampling_s2027.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    exp = {k: parent[k] for k in ('resume_checkpoint', 'resume_sha256', 'fork_step',
        'frozen_volume_prior', 'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256')}
    exp.update(id='abdomen_v6_B1_body_sampling', condition='B1_body_sampling', scene='abdomen', views=6,
        seed=2027, repeat=1, parent='T4_growth_edge', expected_steps=config['max_iter'],
        config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
    manifest['experiments'] = [exp]
    np.savez_compressed(suite/'body_mask.npz', body_mask=masks['body_mask'])
    arch.dump_json(suite/'target_plan.json', dict(sampling_plan=plan, settings=settings, event_targets=targets))
    (suite/'operator_source.txt').write_text(source, encoding='utf-8')
    manifest['artifact_sha256'] = {p: arch.digest(suite/p) for p in ('body_mask.npz', 'target_plan.json', 'operator_source.txt')}
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared B1_body_sampling from T4\'s exact 5000-step fork; {sum(map(len, targets))} candidate locations, no model inference.', flush=True)
    return suite, verify_body_reconstruction(suite)


def _body_training_command(args, suite, exp, attempt, gpu, original):
    _, command = original(args, suite, exp, attempt, gpu)
    return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
        '--body-training-worker', '--body-suite', str(suite), *command[2:]]


def _body_training_worker(argv):
    """Seeded worker, with one explicit hook compiled into the unchanged trainer."""
    import random
    parser = argparse.ArgumentParser()
    parser.add_argument('--body-suite', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.body_suite.resolve()
    manifest = verify_body_reconstruction(suite)
    exp = manifest['experiments'][0]
    if args.entry.resolve() != ROOT/'train_ct_recon.py' or args.config.resolve() != suite/exp['config']:
        raise ValueError('Body worker must use the prepared trainer and config')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    config = capacity.read_config(suite, exp)
    seed = int(config['ablation_seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with np.load(suite/'body_mask.npz', allow_pickle=False) as archive:
        body = archive['body_mask']
    targets = _consensus_read_json(suite/'target_plan.json')['event_targets']
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()))
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)
    controller = BodySamplingReconstruction(body, targets, config, manifest['settings'], log)
    namespace['_body_sampling_step'] = controller
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    try:
        source = _instrument_body_trainer(args.entry.read_text(encoding='utf-8'))
        exec(compile(source, str(args.entry), 'exec'), namespace)
        if len(controller.events) != manifest['settings']['events']:
            raise RuntimeError('Body reconstruction did not execute all planned guidance events')
    finally:
        sys.argv = previous


def report_body_reconstruction(suite):
    manifest = verify_body_reconstruction(suite)
    exp = manifest['experiments'][0]
    # Apply the same growth-count/frozen-TV audits as T4, with the new branch identity.
    child = capacity.load_row(suite, manifest, dict(exp, condition='T4_growth_edge'))
    child['condition'] = exp['condition']
    parent_suite = Path(manifest['control_suite'])
    baseline = transfer.verify(parent_suite)
    parent = capacity.load_row(parent_suite, baseline, capacity.unique(baseline, 'T4_growth_edge'))
    events = []
    if child.get('directory'):
        events = [r for r in arch.read_jsonl(Path(child['directory'])/'train_log.jsonl')
                  if r.get('event') == 'body_sampling_reallocation']
    if child['status'] == 'complete':
        steps = list(range(5100, 6001, 100))
        if ([r['global_step'] for r in events] != steps or any(
                r['count_before'] != 300000 or r['count_after'] != 300000 for r in events)):
            child['status'] = 'invalid'
            child.setdefault('audit_errors', []).append('body_guidance_schedule_or_budget_invalid')
    for row in (child, parent):
        row.update(capacity.history_metrics(row))
    pair = capacity.compare_history(child, parent) if child['status'] == parent['status'] == 'complete' else None
    report = dict(protocol=manifest['kind'], control=parent, branch=child, paired_comparison=pair,
        accepted_events=sum(e.get('reason') == 'accepted' for e in events),
        actual_moved=sum(e.get('moved', 0) for e in events), reason_counts=dict(Counter(e['reason'] for e in events)),
        events=events, uses_medgemma=False, interpretation=manifest['interpretation'])
    arch.dump_json(suite/'body_reconstruction_report.json', report)
    print(f'B1_body_sampling: {child["status"]}; actual moved={report["actual_moved"]}; reasons={report["reason_counts"]}', flush=True)
    if pair:
        print(f'B1 - T4: common end={pair["common_end_step"]}; best deltas={pair["delta_common_best"]}', flush=True)
    return report


def run_body_reconstruction(args):
    from unittest.mock import patch
    root = args.suite.expanduser().resolve()
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_body_reconstruction(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            training = training_args(args, suite, arch.resolve_gpus(args))
            training.ids = [manifest['experiments'][0]['id']]
            training.dry_run = args.dry_run
            original = arch.training_command
            with patch.object(arch, 'training_command',
                    lambda *a: _body_training_command(*a, original=original)):
                arch.run(training)
            if not args.dry_run:
                return report_body_reconstruction(suite)


class BodyGuidedBirth:
    """Change only positions of rows already admitted by native clone/split."""
    def __init__(self, targets, interval, log):
        self.targets, self.interval, self.log = targets, interval, log

    def densify(self, model, grid, iteration, **kwargs):
        import torch
        from unittest.mock import patch
        index = iteration // self.interval - 1
        if iteration % self.interval or not 0 <= index < len(self.targets):
            raise ValueError('Unexpected body-guided density event')
        ids = self.targets[index]
        used, appended = 0, 0
        original = model.densification_postfix

        def append(xyz, intensity, scaling, rotation):
            nonlocal used, appended
            count = min(len(xyz), len(ids)-used)
            if count:
                xyz = xyz.clone()
                selected = torch.as_tensor(ids[used:used+count], device=grid.device)
                xyz[:count] = grid.reshape(-1, 3)[selected].to(xyz)
            original(xyz, intensity, scaling, rotation)
            used += count
            appended += len(xyz)

        # Scope excludes initialization, post-5000 relocation, and G's mass-preserving top-up.
        with torch.no_grad(), patch.object(model, 'densification_postfix', append):
            model.densify_and_prune(**kwargs)
        self.log(dict(event='body_guided_birth', protocol='body_guided_birth_v1',
            global_step=iteration+1, density_iteration=iteration, target_batch=index,
            planned_targets=len(ids), redirected=used, appended=appended,
            **model.last_density_stats))


def _instrument_sampling_trainer(source):
    source = source.lstrip('\ufeff')
    setup = '    guidance_manager = None\n'
    density = "gaussians.densify_and_prune(config['max_grad'], config['min_intensity'], sigma_extent=config['sigma_extent'])"
    if source.count(setup) != 1 or source.count(density) != 1:
        raise ValueError('Expected unique setup and density anchors in the pinned trainer')
    source = source.replace(setup,
        '    frozen_regularizer = _sampling_setup(frozen_regularizer, config, train_log_path)\n' + setup)
    return source.replace(density,
        "_sampling_densify(gaussians, grid, iteration, max_grad=config['max_grad'], "
        "min_intensity=config['min_intensity'], sigma_extent=config['sigma_extent'])")


def _sampling_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in
        (body_reconstruction_targets, BodyGuidedBirth, _instrument_sampling_trainer,
         _sampling_training_worker))


def verify_sampling_ablation(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'c0_sampling_ablation_v1' or manifest.get('scene') != 'abdomen'
            or manifest.get('views') != 6 or manifest.get('seed') != 2027):
        raise ValueError('Expected the C0-based sampling ablation')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError(f'Sampling ablation input changed: {path}')
    for path, sha in manifest['artifact_sha256'].items():
        if arch.digest(suite/path) != sha:
            raise ValueError(f'Sampling ablation artifact changed: {path}')
    if hashlib.sha256(_sampling_operator_source().encode()).hexdigest() != manifest['operator_sha256']:
        raise ValueError('Sampling ablation operator changed after preparation')
    return manifest


def prepare_sampling_ablation(root):
    """Reuse C0/G/GT; add S/T/ST/GS/GST, with one shared GS warmup."""
    import hashlib
    import numpy as np
    import yaml
    suite = root/'sampling_ablation_v1'
    if suite.exists():
        return suite, verify_sampling_ablation(suite)
    baseline = full.verify_baseline(root)
    controls = {name: capacity.unique(baseline, name)
                for name in ('C0_native', 'C3_growth_full', 'T4_growth_edge')}
    rows = {name: capacity.load_row(root/'baseline', baseline, exp) for name, exp in controls.items()}
    if any(row['status'] != 'complete' for row in rows.values()):
        raise ValueError('Reuse completed C0/C3/T4; this action never reruns them')
    configs = {name: capacity.read_config(root/'baseline', exp) for name, exp in controls.items()}
    native, edge = configs['C0_native'], controls['T4_growth_edge']
    if (native['data'] != 'abdomen' or native['num_proj'] != 6 or native['ablation_seed'] != 2027
            or native['densification_interval'] != 100 or native['densify_from_iter'] != 0
            or native['max_iter'] != 15000 or native['max_gaussians'] != 300000
            or native.get('med_guidance', {}).get('enabled')):
        raise ValueError('Expected current abdomen/6 seed-2027 C0, 100-step density and 15000-step limit')
    # Use the already audited B1 mask/coordinate artifacts, never model assessments.
    body_suite = root/'body_reconstruction_v1'
    body_manifest = verify_body_reconstruction(body_suite)
    saved = _consensus_read_json(body_suite/'target_plan.json')['sampling_plan']
    with np.load(body_suite/'body_mask.npz', allow_pickle=False) as archive:
        body = archive['body_mask']
    if list(body.shape) != native['img_size']:
        raise ValueError('Saved body mask and C0 lattice differ')
    settings = dict(protocol='body_guided_birth_v1', interval=100, per_cell=8,
                    first_density_iteration=100, last_density_iteration=14900)
    targets = body_reconstruction_targets(body, saved, events=149, per_cell=8)
    source = _sampling_operator_source()
    paths = [root/'baseline/manifest.json', body_suite/'manifest.json',
             body_suite/'body_mask.npz', body_suite/'target_plan.json']
    for name, exp in controls.items():
        paths += [root/'baseline'/exp['config'], Path(rows[name]['directory'])/'train_log.jsonl']
    warm = capacity.unique(baseline, 'W_growth_full')
    warm_row = capacity.load_row(root/'baseline', baseline, warm)
    paths += [root/'baseline'/warm['config'], Path(warm_row['directory'])/'train_log.jsonl']
    paths += [Path(edge['frozen_volume_prior'])]
    external = dict(baseline.get('external_sha256', {}), **body_manifest['external_sha256'])
    external.update({str(p): arch.digest(p) for p in paths})
    manifest = dict(kind='c0_sampling_ablation_v1', scene='abdomen', views=6, seed=2027, repeats=1,
        steps=15000, fork_step=5000, created=utc_now(), uses_medgemma=False,
        acquisition_protocol=baseline['acquisition_protocol'], gradient_fraction=baseline['gradient_fraction'],
        source_sha256=baseline['source_sha256'], datasets=baseline['datasets'],
        external_sha256=external, operator_sha256=hashlib.sha256(source.encode()).hexdigest(),
        control_suite=str(root/'baseline'), settings=settings, experiments=[],
        factors=dict(S='Body-mask spatial selection of native newborn positions',
            G='Existing C3 package: full-FBP initialization, boundary top-up/freeze, early stop off',
            T='Existing frozen gradient-edge TV, original coefficient/start/ramp'),
        reference_scope='Saved external fixed-300k step-5000 reconstruction; auxiliary reference cost belongs to S/T',
        historical_B1='Excluded from this factorial: post-5000 reallocation is a different operator')
    # Empty/G/GT rows are reused. Every remaining measured combination is new.
    arms = [('C0_native', '', 'C0_native'), ('C3_growth_full', 'G', 'C3_growth_full'),
            ('T4_growth_edge', 'GT', 'T4_growth_edge'), ('S_native', 'S', 'C0_native'),
            ('T_native', 'T', 'C0_native'), ('ST_native', 'ST', 'C0_native'),
            ('W_GS', 'GS', 'C3_growth_full'), ('GS_growth', 'GS', 'C3_growth_full'),
            ('GST_growth_edge', 'GST', 'T4_growth_edge')]
    (suite/'configs').mkdir(parents=True)
    for name, factors, base in arms:
        cfg = copy.deepcopy(configs[base])
        exp = dict(id=f'abdomen_v6_{name}', condition=name, factors=factors, scene='abdomen', views=6,
                   seed=2027, repeat=1, parent=base, expected_steps=15000,
                   role='warmup' if name == 'W_GS' else 'measured', audit_as=base)
        if name in controls:
            exp.update(reused_directory=rows[name]['directory'], reused=True)
            for key in ('resume_checkpoint', 'resume_sha256', 'fork_step', 'frozen_volume_prior',
                        'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256'):
                if key in controls[name]:
                    exp[key] = controls[name][key]
        else:
            cfg['sampling_ablation'] = dict(settings, sampling='S' in factors, native_tv=factors in ('T', 'ST'))
            if name == 'W_GS':
                cfg.update(stop_after_step=5000, frozen_regularization_mode='none')
                exp['expected_steps'] = 5000
            if 'G' in factors and name != 'W_GS':
                exp.update({k: controls[base][k] for k in ('frozen_volume_prior',
                    'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256')})
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp.update(config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
        manifest['experiments'].append(exp)
    manifest['native_tv_reference'] = {k: edge[k] for k in
        ('frozen_volume_prior', 'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256')}
    shutil.copy2(body_suite/'body_mask.npz', suite/'body_mask.npz')
    arch.dump_json(suite/'target_plan.json', dict(sampling_plan=saved, settings=settings, event_targets=targets))
    (suite/'operator_source.txt').write_text(source, encoding='utf-8')
    manifest['artifact_sha256'] = {p: arch.digest(suite/p) for p in
        ('body_mask.npz', 'target_plan.json', 'operator_source.txt')}
    arch.dump_json(suite/'manifest.json', manifest)
    print('Prepared C0/S/G/T ablation: reuse C0/C3/T4; five new measured arms plus one shared GS warmup.', flush=True)
    return suite, verify_sampling_ablation(suite)


def _sampling_training_worker(argv):
    import random
    parser = argparse.ArgumentParser()
    parser.add_argument('--sampling-suite', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.sampling_suite.resolve()
    manifest = verify_sampling_ablation(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if exp.get('reused') or args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Sampling worker can only execute a new condition using the pinned trainer')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    config = capacity.read_config(suite, exp)
    seed = int(config['ablation_seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    payload = _consensus_read_json(suite/'target_plan.json')
    with np.load(suite/'body_mask.npz', allow_pickle=False) as archive:
        mask = archive['body_mask']
    ids = [i for batch in payload['event_targets'] for i in batch]
    if not ids or len(ids) != len(set(ids)) or not mask.reshape(-1)[ids].all():
        raise ValueError('Sampling targets must be distinct and inside the saved body mask')
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()))
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)
    controller = BodyGuidedBirth(payload['event_targets'], manifest['settings']['interval'], log)

    def setup(regularizer, cfg, log_path):
        log(dict(event='sampling_ablation_setup', global_step=namespace['start_iteration'],
            factors=exp['factors'], sampling_protocol='body_guided_birth_v1',
            target_plan_sha256=manifest['artifact_sha256']['target_plan.json'],
            operator_sha256=manifest['operator_sha256'], uses_medgemma=False))
        if cfg['sampling_ablation']['native_tv']:
            if regularizer is not None:
                raise ValueError('Native TV must not stack with another frozen regularizer')
            ref = manifest['native_tv_reference']
            # 300k here describes the EXTERNAL calibration model, not C0's live count.
            regularizer = FrozenVolumeRegularizer(ref['frozen_volume_prior'],
                ref['frozen_volume_prior_sha256'], ref['prior_reference_checkpoint_sha256'],
                300000, 'structure', 5000, 200)
            log(dict(regularizer.evidence, global_step=0,
                prior_scope='external_fixed_reference_for_native_variable_count',
                exact_training_fork=False))
        return regularizer

    namespace['_sampling_setup'] = setup
    namespace['_sampling_densify'] = (controller.densify if config['sampling_ablation']['sampling']
        else lambda model, grid, iteration, **kwargs: model.densify_and_prune(**kwargs))
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    try:
        exec(compile(_instrument_sampling_trainer(args.entry.read_text(encoding='utf-8')),
                     str(args.entry), 'exec'), namespace)
    finally:
        sys.argv = previous


def _sampling_row(suite, manifest, exp):
    """Existing protocol/growth audits plus the explicit newborn-position evidence."""
    if exp['role'] == 'warmup':
        receipt = arch.latest_receipt(suite, exp)
        if not receipt or receipt.get('status') != 'complete':
            return dict(exp, status=receipt.get('status', 'not_run') if receipt else 'not_run')
        row = arch.collect_run(suite/receipt['run_directory'], 5000)
        row.update(condition=exp['condition'])
        if row['status'] == 'complete':
            cfg = capacity.read_config(suite, exp)
            row.update(transfer.v2.audit_run(Path(row['directory']), cfg,
                                            manifest['acquisition_protocol'], 5000))
            records = arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
            guard = next((r for r in records if r.get('event') == 'growth_budget_verified'), {})
            if (guard.get('observed_steps') != 5000 or guard.get('final_count') != 300000
                    or guard.get('cap') != 300000 or guard.get('exact_checks') != 1
                    or guard.get('peak_count', float('inf')) > 300000):
                row['audit_errors'].append('GS_warmup_growth_evidence_invalid')
    else:
        row = capacity.load_row(suite, manifest, dict(exp, condition=exp['audit_as']))
        row['condition'] = exp['condition']
    if row.get('directory'):
        records = arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
        row['fork_evidence'] = next((r for r in records if r.get('event') == 'fork_state'), {})
    if row.get('directory') and not exp.get('reused'):
        setup = next((r for r in records if r.get('event') == 'sampling_ablation_setup'), {})
        events = [r for r in records if r.get('event') == 'body_guided_birth']
        density = [r for r in records if r.get('event') == 'density_operation']
        row.update(redirected_newborns=sum(e['redirected'] for e in events), sampling_events=events)
        errors = row.setdefault('audit_errors', [])
        if (setup.get('operator_sha256') != manifest['operator_sha256']
                or setup.get('target_plan_sha256') != manifest['artifact_sha256']['target_plan.json']
                or setup.get('factors') != exp['factors']):
            errors.append('sampling_setup_evidence_invalid')
        if 'S' in exp['factors']:
            if ([e['global_step'] for e in events] != [e['global_step'] for e in density]
                    or any(not 0 <= e['redirected'] <= min(e['appended'], e['planned_targets']) for e in events)):
                errors.append('newborn_position_evidence_invalid')
        elif events:
            errors.append('unexpected_sampling_in_no_S_control')
        if exp['factors'] in ('T', 'ST') and exp['role'] != 'warmup':
            import math
            evidence = next((r for r in records if r.get('event') == 'frozen_regularization'), {})
            ref = manifest['native_tv_reference']
            if (evidence.get('prior_sha256') != ref['frozen_volume_prior_sha256']
                    or evidence.get('component_variant') != 'gradient_edge'
                    or evidence.get('prior_scope') != 'external_fixed_reference_for_native_variable_count'
                    or evidence.get('checkpoint_sha256') != ref['prior_reference_checkpoint_sha256']
                    or evidence.get('projection_loss_normalization') != 'voxel'
                    or evidence.get('acquisition_protocol') != manifest['acquisition_protocol']
                    or not math.isclose((evidence.get('calibration') or {}).get(
                        'actual_reference_gradient_fraction', float('nan')),
                        manifest['gradient_fraction'], rel_tol=1e-6)):
                errors.append('native_external_TV_evidence_invalid')
            row['tv_applied'] = any(r.get('train/regularization_loss', 0) > 0 for r in records)
        if errors and row['status'] == 'complete':
            row['status'] = 'invalid'
    return row


def _sampling_contrast_audit(child, parent, factor, intervention, events=()):
    """Describe attribution limits without subtracting drift or rewriting measurements."""
    def verified_fork(row):
        record = row.get('fork_evidence', {})
        return bool(row.get('resume_sha256') and record.get('checkpoint_sha256') == row['resume_sha256']
                    and record.get('global_step') == row.get('fork_step'))
    shared = bool(verified_fork(child) and verified_fork(parent)
                  and child['resume_sha256'] == parent['resume_sha256']
                  and child.get('fork_step') == parent.get('fork_step'))
    initial = (child['initial_parameter_sha256'] == parent['initial_parameter_sha256']
               if child.get('initial_parameter_sha256') and parent.get('initial_parameter_sha256') else None)
    first = (5001 if factor == 'T' else
             min((e['global_step'] for e in events if e.get('redirected', 0) > 0), default=101)
             if factor == 'S' else 0)
    av, bv = child.get('evaluations', {}), parent.get('evaluations', {})
    steps = sorted((s for s in av.keys() & bv.keys() if int(s) < first), key=int)
    deltas = {s: {m: av[s][m]-bv[s][m] for m in arch.METRICS} for s in steps}
    different = [s for s in steps if any(deltas[s][m] != 0 for m in arch.METRICS)]
    pre = dict(first_possible_or_recorded_effect_step=first,
        common_evaluations=len(steps), common_end_step=int(steps[-1]) if steps else None,
        source='merged_shared_warmup' if shared else 'independent_histories',
        max_absolute_gap={m: max(abs(deltas[s][m]) for s in steps) for m in arch.METRICS} if steps else None,
        first_recorded_difference=dict(step=int(different[0]), delta=deltas[different[0]]) if different else None,
        recorded_difference_detected=bool(different) if steps else None,
        comparison_rule='Exact recorded values; this is not a statistical significance test')
    if not intervention:
        attribution = 'no_intervention_in_common_window'
    elif factor == 'G':
        attribution = 'bundled_recipe_single_runs'
    elif different:
        attribution = 'inconsistent_shared_prefix' if shared else 'pre_intervention_difference'
    elif initial is False and not shared:
        attribution = 'different_initial_parameters'
    elif shared:
        attribution = 'shared_checkpoint_single_pair'
    else:
        attribution = 'independent_runs_single_seed'
    return dict(exact_shared_checkpoint=shared, same_initial_parameters=initial,
                pre_intervention=pre, attribution_status=attribution)


def report_sampling_ablation(suite):
    manifest = verify_sampling_ablation(suite)
    rows = {e['condition']: _sampling_row(suite, manifest, e) for e in manifest['experiments']}
    baseline = arch.read_manifest(Path(manifest['control_suite']))
    original_warm = capacity.load_row(Path(manifest['control_suite']), baseline,
                                    capacity.unique(baseline, 'W_growth_full'))
    for exp in manifest['experiments']:
        row = rows[exp['condition']]
        warm = (original_warm if exp.get('reused') else rows['W_GS']) if 'G' in exp['factors'] else None
        if exp['role'] != 'warmup':
            row.update(capacity.history_metrics(row, warm if warm and warm['status'] == 'complete' else None))
            if 'S' in exp['factors'] and 'G' in exp['factors']:
                row['redirected_newborns_in_warmup'] = rows['W_GS'].get('redirected_newborns', 0)
        row['factors'] = exp['factors']
        redirected = row.get('redirected_newborns', 0) + row.get('redirected_newborns_in_warmup', 0)
        print(f'{exp["condition"]}: {row["status"]}; redirected newborns={redirected}; '
              f'best={row.get("whole_best")}; TV applied={row.get("tv_applied", "see frozen-TV audit")}', flush=True)
    measured = {e['factors']: rows[e['condition']] for e in manifest['experiments'] if e['role'] == 'measured'}
    pairs = []
    for factors, child in measured.items():
        for factor in factors:
            parent = measured[''.join(f for f in factors if f != factor)]
            if child['status'] == parent['status'] == 'complete':
                pair = capacity.compare_history(child, parent)
                pair['changed_module'] = factor
                end = pair['common_end_step'] or 0
                events = []
                if factor == 'S':
                    events = child.get('sampling_events', []) + (
                        rows['W_GS'].get('sampling_events', []) if 'G' in factors else [])
                    pair['intervention_in_common_window'] = any(
                        e['redirected'] > 0 and e['global_step'] <= end for e in events)
                elif factor == 'T':
                    pair['intervention_in_common_window'] = end > 5000 and child.get('tv_applied', True)
                else:
                    pair['intervention_in_common_window'] = end > 0
                pair.update(_sampling_contrast_audit(child, parent, factor,
                    pair['intervention_in_common_window'], events))
                pairs.append(pair)
    report = dict(protocol=manifest['kind'], factors=manifest['factors'], rows=list(rows.values()),
        all_complete=all(row['status'] == 'complete' for row in rows.values()),
        contrasts=pairs, uses_medgemma=False, reference_scope=manifest['reference_scope'],
        interpretation='Single runs. G is a package, not isolated initialization/capacity. '
            'Native early stopping is preserved. Compare common evaluations and fixed steps; '
            'missing late steps are not extrapolated. B1 is not a newborn-sampling arm. '
            'Intervention executed does not establish attribution. Pre-intervention differences '
            'cannot be attributed to the later module. Shared-fork history is not independent repeatability evidence.')
    arch.dump_json(suite/'sampling_ablation_report.json', report)
    lines = ['Descriptive differences only. Intervention in window does not mean a proven module effect.',
             'Pre-gap is the maximum absolute recorded PSNR difference before module activation; "-" means no common pre-evaluations.',
             '',
             '| Child - parent | Module | Common end | Best PSNR delta | Final common PSNR delta | Intervention in window | Pre-gap (dB) | Attribution |',
             '|---|---|---:|---:|---:|---|---:|---|']
    for p in pairs:
        end = p['common_end_step']
        metric = 'test/psnr_3d'
        best = p['delta_common_best']
        final = p['delta_fixed_steps'].get(str(end), {})
        pre = p['pre_intervention']['max_absolute_gap']
        lines.append(f'| {p["child"]} - {p["parent"]} | {p["changed_module"]} | {end} | '
                     f'{best[metric] if best else None} | {final.get(metric)} | '
                     f'{p["intervention_in_common_window"]} | {pre[metric] if pre else "-"} | '
                     f'{p["attribution_status"]} |')
    (suite/'sampling_ablation_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return report


def run_sampling_ablation(args):
    from unittest.mock import patch
    root = args.suite.expanduser().resolve()
    if getattr(args, 'sampling_ablation_report', False):
        return report_sampling_ablation(root/'sampling_ablation_v1')
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_sampling_ablation(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            training = training_args(args, suite, arch.resolve_gpus(args))
            training.dry_run = args.dry_run
            original = arch.training_command
            def command(a, s, exp, attempt, gpu):
                _, cmd = original(a, s, exp, attempt, gpu)
                return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                    '--sampling-training-worker', '--sampling-suite', str(s), *cmd[2:]]
            warm = capacity.unique(manifest, 'W_GS')
            with patch.object(arch, 'training_command', command):
                training.ids = [e['id'] for e in manifest['experiments']
                                if not e.get('reused') and (e['role'] == 'warmup' or 'G' not in e['factors'])]
                arch.run(training)
                if args.dry_run:
                    print('After W_GS completes, GS and GST share its exact step-5000 checkpoint; no C0/C3/T4/M rerun.')
                    return
                warm_row = _sampling_row(suite, manifest, warm)
                if warm_row['status'] != 'complete':
                    raise ValueError('GS warmup failed its audit; branches not launched')
                checkpoint = Path(warm_row['directory'])/'checkpoints/last_model.pth'
                sha = arch.digest(checkpoint)
                for exp in manifest['experiments']:
                    if exp['condition'] in ('GS_growth', 'GST_growth_edge'):
                        if exp.get('resume_sha256') and exp['resume_sha256'] != sha:
                            raise ValueError('Prepared GS fork changed')
                        exp.update(resume_checkpoint=str(checkpoint), resume_sha256=sha, fork_step=5000)
                manifest['external_sha256'][str(checkpoint)] = sha
                arch.dump_json(suite/'manifest.json', manifest)
                training.ids = [e['id'] for e in manifest['experiments']
                                if e['condition'] in ('GS_growth', 'GST_growth_edge')]
                arch.run(training)
            report = report_sampling_ablation(suite)
            if not report['all_complete']:
                raise ValueError('Sampling runs finished but did not all pass audit; inspect sampling_ablation_report.json')
            return report


def _timing_specs():
    """Only phase A is executable: six new measured conditions and one prefix."""
    return [
        ('C3_growth_full', 5000, None, 'reused', None),
        ('T4_growth_edge', 5000, 5000, 'reused', None),
        ('W_timing_2500', 5000, None, 'warmup', None),
        ('A_T0', 5000, 0, 'measured', 0),
        ('A_T2500', 5000, 2500, 'measured', 2500),
        ('A_T7500', 5000, 7500, 'measured', 5000),
        ('A_R0', 0, None, 'measured', 0),
        ('A_R2500', 2500, None, 'measured', 2500),
        ('A_R7500', 7500, None, 'measured', 5000),
    ]


def _timing_fractions(step, settings):
    """Completed-step indexing, matching the legacy T4 at starts=5000."""
    def clip(value):
        return min(1., max(0., value))
    start = settings['resolution_start']
    full = 1. if start == 0 else clip((step-start)/settings['resolution_ramp'])
    tv_start = settings['tv_start']
    tv = (0. if tv_start is None else
          clip((step-tv_start)/settings['tv_ramp']) *
          clip((step-tv_start)/settings['tv_blend']))
    return full, tv


class TimingTV:
    """Use the validated historical prior with a separately shifted TV envelope."""
    def __init__(self, reference, settings):
        self.reference, self.settings = reference, settings
        self.evidence = dict(reference.evidence, timing=settings,
            prior_scope='external_fixed_reference_independent_of_training_clock')

    def loss(self, volume, iteration):
        from med_guidance.semantic_regularizer import weighted_tv
        reg = self.reference
        factor = _timing_fractions(iteration+1, self.settings)[1]
        if factor == 0:
            return volume.new_zeros(())
        if tuple(volume.shape) != reg.shape:
            raise ValueError('Timing TV must use the complete reference lattice')
        if reg.device_weights is None or reg.device_weights[0].device != volume.device:
            reg.device_weights = [w.to(volume) for w in reg.weights]
        normalized = (volume-reg.normalization['lower'])/reg.normalization['scale']
        # Preserve the legacy multiplication order for the two ramps.
        offset = iteration+1-self.settings['tv_start']
        own_ramp = min(1., offset/self.settings['tv_ramp'])
        blend = min(1., offset/self.settings['tv_blend'])
        return blend*(reg.coefficient*own_ramp*weighted_tv(normalized, reg.device_weights))


def _timing_loss(regularizer, model, grid, output, iteration, settings, log):
    full, factor = _timing_fractions(iteration+1, settings)
    extra = False
    value = output.new_zeros(())
    if factor:
        if regularizer is None:
            raise ValueError('Nonzero timing TV requires the pinned external reference')
        volume = output[0, ..., 0]
        if tuple(volume.shape) != regularizer.reference.shape:
            volume = model.grid_sample(grid)[0, ..., 0]
            extra = True
        value = regularizer.loss(volume, iteration)
    step = iteration+1
    if step % 100 == 0 or step in (1, settings['resolution_start']+1,
                                  (settings['tv_start'] or 0)+1):
        log(dict(event='timing_step', global_step=step, full_fraction=full,
            tv_fraction=factor, tv_loss=float(value.detach()),
            effective_tv_coefficient=(regularizer.reference.coefficient*factor if regularizer else 0.),
            extra_full_volume=extra, gaussian_count=len(model.get_xyz)))
    return value


def _instrument_timing_trainer(source):
    """Change loss clocks in memory; never modify pinned trainer/growth files."""
    source = source.lstrip('\ufeff')
    replacements = [
        ('        frozen_regularizer = load_shared_regularizer(config, opts, resume_payload, start_iteration)\n',
         '        frozen_regularizer = _timing_setup(config, opts, resume_payload, start_iteration)\n'),
        ('    # Train model\n',
         '    _timing_save_initial(gaussians, config, growth_comparison, checkpoint_directory)\n'
         '    timing_resolution_start = config["timing_ablation"]["resolution_start"]\n'
         '    # Train model\n'),
        ('        if iteration < low_reso_stage:\n',
         '        if iteration < timing_resolution_start:\n'),
        ('        elif transition_iters > 0 and iteration < (low_reso_stage + transition_iters):\n',
         '        elif timing_resolution_start > 0 and transition_iters > 0 and iteration < (timing_resolution_start + transition_iters):\n'),
        ('            alpha = (iteration - low_reso_stage + 1) / transition_iters\n',
         '            alpha = (iteration - timing_resolution_start + 1) / transition_iters\n'),
        ('        if frozen_regularizer is not None and iteration >= low_reso_stage:\n'
         '            regularization_loss = frozen_regularizer.loss(train_output[0,...,0], iteration)\n'
         '            full_fraction = alpha if transition_iters > 0 and iteration < low_reso_stage+transition_iters else 1.0\n'
         '            loss = loss + full_fraction*regularization_loss\n'
         '            regularization_contribution = float((full_fraction*regularization_loss).detach())\n',
         '        regularization_loss = _timing_loss(frozen_regularizer, gaussians, grid,\n'
         '            train_output, iteration, config["timing_ablation"],\n'
         '            lambda event: append_jsonl(train_log_path, event))\n'
         '        loss = loss + regularization_loss\n'
         '        regularization_contribution = float(regularization_loss.detach())\n'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f'Pinned timing trainer anchor missing or ambiguous: {old.splitlines()[0]}')
        source = source.replace(old, new)
    return source


def _timing_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (
        _timing_specs, _timing_fractions, TimingTV, _timing_loss, _instrument_timing_trainer,
        _timing_training_worker))


def verify_timing_ablation(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'v2_timing_ablation_v1'
            or (manifest.get('scene'), manifest.get('views'), manifest.get('seed')) != ('abdomen', 6, 2027)):
        raise ValueError('Expected abdomen/6 seed-2027 timing ablation')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError(f'Timing input changed: {path}')
    if (arch.digest(suite/'operator_source.txt') != manifest['operator_sha256']
            or hashlib.sha256(_timing_operator_source().encode()).hexdigest() != manifest['operator_sha256']):
        raise ValueError('Timing operator changed after preparation')
    return manifest


def prepare_timing_ablation(root):
    import hashlib
    import yaml
    suite = root/'timing_ablation_v1'
    if suite.exists():
        return suite, verify_timing_ablation(suite)
    baseline = full.verify_baseline(root)
    names = ('C3_growth_full', 'T4_growth_edge', 'W_growth_full', 'W_fixed')
    controls = {n: capacity.unique(baseline, n) for n in names}
    rows = {n: capacity.load_row(root/'baseline', baseline, e) for n, e in controls.items()}
    if any(row['status'] != 'complete' for row in rows.values()):
        raise ValueError('Timing ablation requires completed C3/T4 and both original warmups; no reruns')
    cfg = capacity.read_config(root/'baseline', controls['C3_growth_full'])
    expected = dict(data='abdomen', num_proj=6, ablation_seed=2027, max_iter=15000,
        low_reso_stage=5000, transition_iters=1000, num_gaussian=50000, max_gaussians=300000,
        growth_comparison_full_step=5000, growth_comparison_initialization='full',
        early_stop_patience=0, frozen_regularization_ramp=200, frozen_gradient_fraction=.1,
        freeze_densify_after_low_res=True, tv_weight=0)
    if (any(cfg.get(k) != v for k, v in expected.items())
            or cfg.get('med_guidance', {}).get('enabled') or cfg.get('fixed_gaussian_count', 0)):
        raise ValueError('Timing study requires the current full-FBP C3 50k/300k, 5000+1000 schedule')
    edge = controls['T4_growth_edge']
    edge_cfg = capacity.read_config(root/'baseline', edge)
    # Only the frozen regularizer mode may differ between these controls.
    left, right = copy.deepcopy(cfg), copy.deepcopy(edge_cfg)
    left.pop('frozen_regularization_mode', None)
    right.pop('frozen_regularization_mode', None)
    if left != right or edge_cfg['frozen_regularization_mode'] != 'structure':
        raise ValueError('C3/T4 differ beyond their TV intervention')
    reference = {k: edge[k] for k in ('frozen_volume_prior', 'frozen_volume_prior_sha256',
                                     'prior_reference_checkpoint_sha256')}
    fork = {k: controls['C3_growth_full'][k] for k in ('resume_checkpoint', 'resume_sha256', 'fork_step')}
    if fork['fork_step'] != 5000 or any(edge.get(k) != v for k, v in fork.items()):
        raise ValueError('C3 and T4 must share their exact original 5000-step checkpoint')
    paths = [root/'baseline/manifest.json', Path(reference['frozen_volume_prior']),
             Path(fork['resume_checkpoint'])]
    for name, exp in controls.items():
        paths += [root/'baseline'/exp['config'], Path(rows[name]['directory'])/'train_log.jsonl']
    source = _timing_operator_source()
    manifest = dict(kind='v2_timing_ablation_v1', scene='abdomen', views=6, seed=2027,
        repeats=1, steps=15000, created=utc_now(), uses_medgemma=False,
        acquisition_protocol=baseline['acquisition_protocol'], gradient_fraction=baseline['gradient_fraction'],
        source_sha256=baseline['source_sha256'], datasets=baseline['datasets'],
        external_sha256=dict(baseline.get('external_sha256', {})),
        operator_sha256=hashlib.sha256(source.encode()).hexdigest(),
        control_suite=str(root/'baseline'), reference=reference, original_fork=fork,
        original_warmup_directory=rows['W_growth_full']['directory'],
        reference_directory=rows['W_fixed']['directory'], experiments=[])
    manifest['external_sha256'].update({str(p): arch.digest(p) for p in paths})
    # Validate injection before creating a suite that could be mistaken for ready.
    compile(_instrument_timing_trainer((ROOT/'train_ct_recon.py').read_text(encoding='utf-8')),
            str(ROOT/'train_ct_recon.py'), 'exec')
    (suite/'configs').mkdir(parents=True)
    for name, res_start, tv_start, role, fork_step in _timing_specs():
        settings = dict(protocol='v2_independent_loss_clocks_v1', resolution_start=res_start,
            resolution_ramp=1000, tv_start=tv_start, tv_ramp=200, tv_blend=1000,
            density_stop=5000, topup_step=5000, target_count=300000,
            export_initial=role == 'warmup')
        config = copy.deepcopy(edge_cfg if tv_start is not None else cfg)
        exp = dict(id=f'abdomen_v6_{name}', condition=name, scene='abdomen', views=6,
            seed=2027, repeat=1, role=role, settings=settings, expected_steps=15000)
        if role == 'reused':
            exp.update(reused=True, reused_directory=rows[name]['directory'], **fork)
        else:
            config['timing_ablation'] = settings
            exp['prefix_step'] = fork_step
            if role == 'warmup':
                config['stop_after_step'] = exp['expected_steps'] = 2500
            elif fork_step == 5000:
                exp.update(fork)
        if tv_start is not None:
            exp.update(reference)
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        exp.update(config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
        manifest['experiments'].append(exp)
    (suite/'operator_source.txt').write_bytes(source.encode('utf-8'))
    arch.dump_json(suite/'manifest.json', manifest)
    print('Prepared timing study: reuse C3/T4; six new arms and one shared 2500-step prefix.', flush=True)
    return suite, verify_timing_ablation(suite)


def _timing_training_worker(argv):
    import random
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument('--timing-suite', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.timing_suite.resolve()
    manifest = verify_timing_ablation(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if exp.get('reused') or args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Timing worker may only run new conditions with the pinned trainer')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    from med_guidance.checkpoint import save_training_checkpoint, training_state
    config = capacity.read_config(suite, exp)
    seed = int(config['ablation_seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()), _timing_loss=_timing_loss)
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)

    def setup(cfg, opts, resume, start):
        expected_resume = exp.get('resume_checkpoint')
        if (bool(opts.resume) != bool(expected_resume)
                or (expected_resume and (Path(opts.resume).resolve() != Path(expected_resume).resolve()
                    or opts.resume_sha256 != exp['resume_sha256'] or start != exp['fork_step']))):
            raise ValueError('Timing worker checkpoint does not match the prepared prefix')
        if exp['role'] != 'warmup' and resume is None:
            raise ValueError('Measured timing conditions require their prepared shared prefix')
        log(dict(event='timing_setup', global_step=start, settings=exp['settings'],
                 operator_sha256=manifest['operator_sha256'], uses_medgemma=False))
        if exp['settings']['tv_start'] is None:
            if opts.frozen_volume_prior:
                raise ValueError('No-TV condition unexpectedly supplied a prior')
            return None
        ref = manifest['reference']
        if (Path(opts.frozen_volume_prior).resolve() != Path(ref['frozen_volume_prior']).resolve()
                or opts.frozen_volume_prior_sha256 != ref['frozen_volume_prior_sha256']):
            raise ValueError('Timing worker prior differs from manifest')
        reg = FrozenVolumeRegularizer(ref['frozen_volume_prior'], ref['frozen_volume_prior_sha256'],
            ref['prior_reference_checkpoint_sha256'], 300000, 'structure', 5000, 200)
        if (reg.evidence.get('component_variant') != 'gradient_edge'
                or reg.evidence.get('projection_loss_normalization') != 'voxel'
                or reg.evidence.get('acquisition_protocol') != manifest['acquisition_protocol']):
            raise ValueError('Expected the original v2 gradient-edge prior')
        return TimingTV(reg, exp['settings'])

    def save_initial(model, cfg, growth, directory):
        if exp['role'] != 'warmup':
            return
        if namespace['start_iteration'] != 0 or not exp['settings']['export_initial']:
            raise ValueError('Initial prefix export must precede all training updates')
        path = Path(directory)/'timing_initial.pth'
        if path.exists():
            raise FileExistsError(path)
        state = dict(training_state(namespace), growth_comparison=growth.state_dict())
        save_training_checkpoint(path, model, 0, cfg, None, state)
        log(dict(event='timing_initial_export', global_step=0, checkpoint_sha256=arch.digest(path)))

    namespace.update(_timing_setup=setup, _timing_save_initial=save_initial)
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    started = time.perf_counter()
    try:
        exec(compile(_instrument_timing_trainer(args.entry.read_text(encoding='utf-8')),
                     str(args.entry), 'exec'), namespace)
        log(dict(event='timing_process_cost', seconds=time.perf_counter()-started,
                 scope='this_process_only_excludes_shared_prefix_and_external_reference'))
    finally:
        sys.argv = previous


def _timing_row(suite, manifest, exp):
    if exp.get('reused'):
        baseline = arch.read_manifest(Path(manifest['control_suite']))
        return dict(capacity.load_row(Path(manifest['control_suite']), baseline,
                    capacity.unique(baseline, exp['condition'])), **{
                    'condition': exp['condition'], 'reused': True, 'role': 'reused',
                    'resume_sha256': exp['resume_sha256'], 'fork_step': exp['fork_step']})
    row = dict(exp, status='not_run')
    receipt = arch.latest_receipt(suite, exp)
    if not receipt:
        return row
    row['status'] = receipt['status']
    if not receipt.get('run_directory'):
        return row
    directory = suite/receipt['run_directory']
    row.update(arch.collect_run(directory, exp['expected_steps']))
    if receipt.get('status') != 'complete' or receipt.get('exit_code') != 0:
        row['status'] = receipt['status']
        return row
    row.update(transfer.v2.audit_run(directory, capacity.read_config(suite, exp),
                                   manifest['acquisition_protocol'], exp['expected_steps']))
    records = arch.read_jsonl(directory/'train_log.jsonl')
    events = {name: [r for r in records if r.get('event') == name] for name in
              ('timing_setup', 'timing_step', 'growth_budget_verified', 'fork_state',
               'timing_initial_export', 'frozen_regularization', 'timing_process_cost')}
    errors = row.setdefault('audit_errors', [])
    setup = events['timing_setup'][0] if len(events['timing_setup']) == 1 else {}
    if setup.get('settings') != exp['settings'] or setup.get('operator_sha256') != manifest['operator_sha256']:
        errors.append('timing_setup_mismatch')
    guard = events['growth_budget_verified'][-1] if events['growth_budget_verified'] else {}
    if (guard.get('observed_steps') != exp['expected_steps'] or guard.get('cap') != 300000
            or guard.get('peak_count', float('inf')) > 300000
            or guard.get('exact_checks') != max(0, exp['expected_steps']-4999)
            or (exp['expected_steps'] >= 5000 and guard.get('final_count') != 300000)):
        errors.append('timing_capacity_schedule_mismatch')
    row.update(growth_evidence=guard, timing_events=events['timing_step'],
               fork_evidence=events['fork_state'][-1] if events['fork_state'] else {},
               process_cost=events['timing_process_cost'])
    if exp['role'] == 'warmup':
        path = directory/'checkpoints/timing_initial.pth'
        evidence = events['timing_initial_export']
        if not path.is_file() or len(evidence) != 1 or evidence[0].get('checkpoint_sha256') != arch.digest(path):
            errors.append('timing_initial_export_invalid')
    elif (row['fork_evidence'].get('checkpoint_sha256') != exp.get('resume_sha256')
          or row['fork_evidence'].get('global_step') != exp.get('fork_step')):
        errors.append('timing_training_fork_mismatch')
    expected_steps = set(range((exp.get('fork_step', 0)//100+1)*100, exp['expected_steps']+1, 100))
    actual_steps = {e['global_step'] for e in events['timing_step']}
    if not expected_steps <= actual_steps:
        errors.append('timing_schedule_evidence_missing')
    import math
    for event in events['timing_step']:
        full_fraction, tv_fraction = _timing_fractions(event['global_step'], exp['settings'])
        if (not math.isclose(event.get('full_fraction', -1), full_fraction, abs_tol=1e-12)
                or not math.isclose(event.get('tv_fraction', -1), tv_fraction, abs_tol=1e-12)
                or not arch.finite(event.get('tv_loss')) or event['tv_loss'] < 0
                or (tv_fraction == 0 and event['tv_loss'] != 0)):
            errors.append('timing_actual_loss_schedule_mismatch')
            break
    tv_start = exp['settings']['tv_start']
    if tv_start is not None:
        evidence = events['frozen_regularization'][-1] if events['frozen_regularization'] else {}
        if (evidence.get('prior_sha256') != manifest['reference']['frozen_volume_prior_sha256']
                or evidence.get('component_variant') != 'gradient_edge'):
            errors.append('timing_prior_mismatch')
        if not any(e['tv_loss'] > 0 for e in events['timing_step']):
            errors.append('timing_TV_not_applied')
        if tv_start < exp['settings']['resolution_start'] and not any(
                tv_start < e['global_step'] <= exp['settings']['resolution_start']
                and e['tv_loss'] > 0 and e.get('extra_full_volume') for e in events['timing_step']):
            errors.append('early_TV_not_applied_on_full_lattice')
    if errors:
        row['status'] = 'invalid'
    return row


def _bind_timing_prefix(suite, manifest):
    warm = capacity.unique(manifest, 'W_timing_2500')
    row = _timing_row(suite, manifest, warm)
    if row['status'] != 'complete':
        raise ValueError('Shared timing prefix has not completed its audit')
    checkpoints = {step: Path(row['directory'])/'checkpoints'/name
                   for step, name in ((0, 'timing_initial.pth'), (2500, 'last_model.pth'))}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    for exp in manifest['experiments']:
        step = exp.get('prefix_step')
        if exp['role'] != 'measured' or step not in checkpoints:
            continue
        path = checkpoints[step]
        values = dict(resume_checkpoint=str(path), resume_sha256=arch.digest(path), fork_step=step)
        if exp.get('resume_sha256') and any(exp.get(k) != v for k, v in values.items()):
            raise ValueError('Prepared timing prefix changed; do not replace existing forks')
        exp.update(values)
        manifest['external_sha256'][str(path)] = values['resume_sha256']
    log_path = Path(row['directory'])/'train_log.jsonl'
    manifest['external_sha256'][str(log_path)] = arch.digest(log_path)
    arch.dump_json(suite/'manifest.json', manifest)
    return verify_timing_ablation(suite)


def _timing_summary(row):
    values = row.get('evaluations', {})
    tail = [values[str(step)] for step in range(14000, 15001, 100) if str(step) in values]
    return dict(final=values.get('15000'),
        late_mean={k: sum(v[k] for v in tail)/len(tail) for k in arch.METRICS} if len(tail) == 11 else None,
        late_evaluations=len(tail), oracle_best=row.get('whole_best', row.get('best')))


def _collect_timing_rows(suite, manifest):
    """Read and audit histories without rewriting any source-suite reports."""
    rows = [_timing_row(suite, manifest, exp) for exp in manifest['experiments']]
    by_name = {r['condition']: r for r in rows}
    original = arch.collect_run(Path(manifest['original_warmup_directory']), 5000)
    warm = by_name.get('W_timing_2500')
    for exp, row in zip(manifest['experiments'], rows):
        if exp['role'] == 'warmup':
            continue
        prefix = original if exp.get('fork_step') == 5000 else warm if exp.get('fork_step') == 2500 else None
        if prefix and prefix.get('status') == 'complete':
            row.update(capacity.history_metrics(row, prefix, exp.get('fork_step', 0)))
        row['summary'] = _timing_summary(row)
        if row.get('reused') and row.get('directory'):
            records = arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
            row['fork_evidence'] = next((r for r in records if r.get('event') == 'fork_state'), {})
    return rows


def _timing_contrast(a, b, first_step):
    value = capacity.compare_history(a, b)
    sa, sb = a['summary'], b['summary']
    for metric in ('final', 'late_mean'):
        value['delta_'+metric] = ({k: sa[metric][k]-sb[metric][k] for k in arch.METRICS}
                                 if sa[metric] and sb[metric] else None)
    prefix_steps = [s for s in a.get('evaluations', {}) if s in b.get('evaluations', {}) and int(s) < first_step]
    max_gap = max((abs(a['evaluations'][s][arch.METRICS[0]]-b['evaluations'][s][arch.METRICS[0]])
                   for s in prefix_steps), default=None)
    a_fork, b_fork = a.get('fork_evidence', {}), b.get('fork_evidence', {})
    exact = bool(a_fork.get('checkpoint_sha256') and a_fork == b_fork
                 and a_fork.get('checkpoint_sha256') == a.get('resume_sha256') == b.get('resume_sha256'))
    value.update(first_intervention_step=first_step, exact_shared_checkpoint=exact,
                 shared_checkpoint_step=a_fork.get('global_step') if exact else None,
                 pre_intervention_evaluations=len(prefix_steps), pre_intervention_max_psnr_gap=max_gap,
                 attribution=('pre_intervention_difference' if max_gap is not None and max_gap > 1e-6
                              else 'shared_checkpoint_single_pair' if exact else 'different_prefix_single_seed'))
    return value


def report_timing_ablation(suite):
    manifest = verify_timing_ablation(suite)
    rows = _collect_timing_rows(suite, manifest)
    by_name = {r['condition']: r for r in rows}
    pairs = []
    contrasts = [('T4_growth_edge', 'C3_growth_full', 5001)]
    for name, res, tv, role, _ in _timing_specs():
        if role == 'measured':
            contrasts.append((name, 'T4_growth_edge' if tv is not None else 'C3_growth_full',
                              min(tv if tv is not None else res, 5000)+1))
    for child, parent, first_step in contrasts:
        a, b = by_name[child], by_name[parent]
        if a['status'] != 'complete' or b['status'] != 'complete':
            continue
        pairs.append(_timing_contrast(a, b, first_step))
    report = dict(protocol='v2_timing_ablation_v1', runs=rows, contrasts=pairs,
        primary='PSNR/SSIM/MSE at step 15000; late mean requires all 11 evaluations at 14000..15000',
        cost_scope='Include original external reference and each required shared prefix; process costs alone are not end-to-end costs',
        inference='One run per condition. Different-prefix contrasts are not exact checkpoint pairs.')
    arch.dump_json(suite/'timing_report.json', report)
    _write_timing_summary(suite/'timing_summary.csv', rows)
    return report


def _write_timing_summary(path, rows):
    import csv
    fields = ['condition', 'status', 'final_psnr', 'final_ssim', 'final_mse', 'late_psnr', 'late_ssim']
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            summary = row.get('summary', {})
            final, late = summary.get('final') or {}, summary.get('late_mean') or {}
            writer.writerow(dict(condition=row['condition'], status=row['status'],
                final_psnr=final.get(arch.METRICS[0]), final_ssim=final.get(arch.METRICS[1]),
                final_mse=final.get(arch.METRICS[2]), late_psnr=late.get(arch.METRICS[0]),
                late_ssim=late.get(arch.METRICS[1])))
            print(f'{row["condition"]}: {row["status"]}; final={final or None}', flush=True)


@contextmanager
def _timing_training_commands():
    from unittest.mock import patch
    original = arch.training_command
    def command(a, s, exp, attempt, gpu):
        if exp.get('reused'):
            raise ValueError('Refuse to launch a reused timing control')
        _, cmd = original(a, s, exp, attempt, gpu)
        return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
            '--timing-training-worker', '--timing-suite', str(s), *cmd[2:]]
    with patch.object(arch, 'training_command', command):
        yield


def run_timing_ablation(args):
    root = args.suite.expanduser().resolve()
    if getattr(args, 'timing_ablation_report', False):
        return report_timing_ablation(root/'timing_ablation_v1')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Training worker/thread counts must be positive')
    gpus = arch.resolve_gpus(args)
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_timing_ablation(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            selected = set(args.timing_conditions or [e['condition'] for e in manifest['experiments'] if e['role'] == 'measured'])
            training = training_args(args, suite, gpus)
            training.dry_run = args.dry_run
            needs_prefix = any(e['condition'] in selected and e.get('prefix_step') in (0, 2500)
                               for e in manifest['experiments'])
            with _timing_training_commands():
                if needs_prefix:
                    training.ids = [capacity.unique(manifest, 'W_timing_2500')['id']]
                    arch.run(training)
                    if args.dry_run and _timing_row(suite, manifest, capacity.unique(manifest, 'W_timing_2500'))['status'] != 'complete':
                        print('Pending dependency: W_timing_2500 exports step-0 and step-2500 checkpoints; '
                              'then launch ' + ', '.join(sorted(selected)) + '. No completed control is rerun.', flush=True)
                        return manifest
                    manifest = _bind_timing_prefix(suite, manifest)
                training.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in selected]
                arch.run(training)
            if args.dry_run:
                return manifest
            report = report_timing_ablation(suite)
            invalid = [r['condition'] for r in report['runs'] if r['condition'] in selected and r['status'] != 'complete']
            if invalid:
                raise ValueError('Timing conditions failed completion/audit: ' + ', '.join(invalid))
            return report


def verify_timing_interaction(suite):
    manifest = verify_timing_ablation(suite)
    if manifest.get('study') != 'tv_resolution_interaction_v1':
        raise ValueError('Expected the two-condition TV/resolution interaction extension')
    expected = {'A_R0_T0': 0, 'A_R0_T5000': 5000}
    if len(manifest['experiments']) != 2 or {e['condition'] for e in manifest['experiments']} != set(expected):
        raise ValueError('Interaction study may schedule only its two new conditions')
    source = verify_timing_ablation(Path(manifest['source_timing_suite']))
    initial = capacity.unique(source, 'A_T0')
    for exp in manifest['experiments']:
        if (exp.get('reused') or exp['role'] != 'measured' or exp.get('fork_step') != 0
                or exp.get('resume_checkpoint') != initial.get('resume_checkpoint')
                or exp.get('resume_sha256') != initial.get('resume_sha256')
                or exp['settings']['resolution_start'] != 0
                or exp['settings']['tv_start'] != expected[exp['condition']]
                or capacity.read_config(suite, exp).get('timing_ablation') != exp['settings']):
            raise ValueError('Interaction condition differs from its declared initial fork or clocks')
    return manifest


def prepare_timing_interaction(root):
    """Add only the missing 2x2 cells; preserve all phase-A files and operators."""
    import yaml
    suite, source = root/'timing_interaction_v1', root/'timing_ablation_v1'
    if suite.exists():
        return suite, verify_timing_interaction(suite)
    original = verify_timing_ablation(source)
    controls = ('A_T0', 'T4_growth_edge', 'A_R0', 'C3_growth_full')
    rows = {r['condition']: r for r in _collect_timing_rows(source, original)}
    needed = controls + ('W_timing_2500',)
    if any(rows[n]['status'] != 'complete' for n in needed):
        raise ValueError('Complete and audit the existing timing controls/prefix first; they will not be rerun')
    initial = capacity.unique(original, 'A_T0')
    zero = Path(rows['W_timing_2500']['directory'])/'checkpoints/timing_initial.pth'
    for name in ('A_T0', 'A_R0'):
        exp = capacity.unique(original, name)
        if (exp.get('fork_step') != 0 or Path(exp.get('resume_checkpoint', '')).resolve() != zero.resolve()
                or exp.get('resume_sha256') != arch.digest(zero)):
            raise ValueError('Completed A_T0/A_R0 must share the saved step-0 state')
    config = capacity.read_config(source, initial)
    manifest = copy.deepcopy(original)
    manifest.update(study='tv_resolution_interaction_v1', created=utc_now(),
        source_timing_suite=str(source), reused_conditions=list(controls), experiments=[],
        design=dict(resolution_starts=[0, 5000], tv_starts=[0, 5000],
                    fixed_density_stop=5000, fixed_topup_step=5000, fixed_budget=300000),
        note='Reuse the phase-A worker and step-0 checkpoint; no new warmup or repeated control')
    paths = [source/'manifest.json', source/'operator_source.txt', zero]
    paths += [source/e['config'] for e in original['experiments']]
    paths += [Path(rows[n]['directory'])/'train_log.jsonl' for n in needed]
    manifest['external_sha256'].update({str(p): arch.digest(p) for p in paths})
    (suite/'configs').mkdir(parents=True)
    for name, tv_start in (('A_R0_T0', 0), ('A_R0_T5000', 5000)):
        exp = copy.deepcopy(initial)
        settings = dict(initial['settings'], resolution_start=0, tv_start=tv_start)
        cfg = copy.deepcopy(config)
        cfg['timing_ablation'] = settings
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp.update(id=f'abdomen_v6_{name}', condition=name, settings=settings,
                   config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
        manifest['experiments'].append(exp)
    (suite/'operator_source.txt').write_bytes((source/'operator_source.txt').read_bytes())
    arch.dump_json(suite/'manifest.json', manifest)
    print('Prepared A_R0_T0/A_R0_T5000 from the saved step-0 state; no control or warmup reruns.', flush=True)
    return suite, verify_timing_interaction(suite)


def _timing_interaction_effect(by_name):
    names = ('A_R0_T5000', 'A_R0_T0', 'T4_growth_edge', 'A_T0')
    result = dict(formula='(A_R0_T5000 - A_R0_T0) - (T4_growth_edge - A_T0)',
        meaning='Change in the effect of delaying TV from 0 to 5000 when supervision is full-resolution from the start',
        inference='Descriptive single-seed interaction; the four cells do not share one exact training checkpoint')
    ready = all(by_name[n]['status'] == 'complete' for n in names)
    for metric in ('final', 'late_mean'):
        values = [by_name[n].get('summary', {}).get(metric) for n in names]
        result[metric] = ({k: (values[0][k]-values[1][k])-(values[2][k]-values[3][k])
                           for k in arch.METRICS} if ready and all(values) else None)
    return result


def report_timing_interaction(suite):
    manifest = verify_timing_interaction(suite)
    source = Path(manifest['source_timing_suite'])
    original = verify_timing_ablation(source)
    controls = {r['condition']: r for r in _collect_timing_rows(source, original)}
    rows = [dict(controls[n], reused=True, source_suite=str(source)) for n in manifest['reused_conditions']]
    rows += _collect_timing_rows(suite, manifest)
    by_name = {r['condition']: r for r in rows}
    pairs = [('A_R0_T0', 'A_T0', 1), ('A_R0_T5000', 'T4_growth_edge', 1),
             ('A_R0_T5000', 'A_R0_T0', 1), ('T4_growth_edge', 'A_T0', 1),
             ('A_R0_T0', 'A_R0', 1), ('A_R0_T5000', 'A_R0', 5001),
             ('A_T0', 'C3_growth_full', 1), ('T4_growth_edge', 'C3_growth_full', 5001)]
    contrasts = [_timing_contrast(by_name[a], by_name[b], step) for a, b, step in pairs
                 if by_name[a]['status'] == by_name[b]['status'] == 'complete']
    report = dict(protocol=manifest['study'], runs=rows, contrasts=contrasts,
        interaction=_timing_interaction_effect(by_name),
        all_complete=all(r['status'] == 'complete' for r in rows),
        primary='Step 15000 PSNR/SSIM/MSE and all 11 evaluations at 14000..15000; no best-step substitution',
        inference='A shared step-0 state is not a shared step-5000 state. Inspect pre-intervention gaps; no repeat variance.',
        cost_scope='Include the original external reference and required shared prefix; process wall times under concurrency are not isolated GPU costs')
    arch.dump_json(suite/'interaction_report.json', report)
    _write_timing_summary(suite/'interaction_summary.csv', rows)
    print('TV timing x supervision interaction (final): ' + str(report['interaction']['final']), flush=True)
    return report


def run_timing_interaction(args):
    root = args.suite.expanduser().resolve()
    if getattr(args, 'timing_interaction_report', False):
        return report_timing_interaction(root/'timing_interaction_v1')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Training worker/thread counts must be positive')
    gpus = arch.resolve_gpus(args)
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_timing_interaction(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            training = training_args(args, suite, gpus)
            training.dry_run = args.dry_run
            training.ids = [e['id'] for e in manifest['experiments']]
            with _timing_training_commands():
                arch.run(training)
            if args.dry_run:
                return manifest
            report = report_timing_interaction(suite)
            if not report['all_complete']:
                raise ValueError('Interaction conditions failed completion/audit; inspect interaction_report.json')
            return report


def _tv_comparison_specs():
    """Equal nine-point budgets, plus one-factor controls; aliases never launch."""
    specs = []
    def add(name, method='edge', reference='external', update=0, eta=.1,
            parameter=1.4, coefficient='matched', groups=(), reused=None):
        specs.append(dict(condition=name, settings=dict(method=method, reference=reference,
            update_interval=update, eta=eta, parameter=parameter, coefficient=coefficient),
            groups=list(groups), reused=reused))
    add('C3_growth_full', method='none', groups=('uniform',), reused='C3_growth_full')
    strength = (.03, .04, .05333333333333334, .075, .1, .13333333333333333, .16875, .225, .3)
    for method in ('uniform_axis', 'uniform_iso'):
        for index, eta in enumerate(strength):
            add(f'U_{method}_{index}', method=method, eta=eta, parameter=0., groups=('uniform', 'literature'))
    for method, parameters in (('edge', (.7, 1.4, 2.1)),
                               ('eptv', (.05, .075, .1)), ('awtv', (.01, .03, .1))):
        for i, eta in enumerate((.03, .1, .3)):
            for j, parameter in enumerate(parameters):
                name = 'T4_growth_edge' if method == 'edge' and i == j == 1 else f'L_{method}_{i}_{j}'
                add(name, method=method, parameter=parameter, eta=eta,
                    reference='external' if method == 'edge' else 'self',
                    update=0 if method == 'edge' else 1, groups=('literature',),
                    reused='T4_growth_edge' if name == 'T4_growth_edge' else None)
    for reference in ('self', 'fbp'):
        add('R_'+reference, reference=reference, groups=('reference',))
    for reference in ('external', 'self'):
        for interval in (1, 100):
            add(f'D_{reference}_{interval}', reference=reference, update=interval, groups=('dynamic',))
    for method, parameter in (('eptv', .075), ('awtv', .03)):
        add('D_'+method+'_frozen', method=method, reference='self', parameter=parameter, groups=('dynamic', 'literature'))
        add('R_'+method+'_external', method=method, reference='external', parameter=parameter, groups=('reference', 'literature'))
    # Lock the ONE already-recorded T4 lambda, instead of recalibrating each rule.
    # Edge/external/frozen at that lambda is exactly T4 and is an alias, not a run.
    anchors = ['U_uniform_axis_4', 'U_uniform_iso_4', 'R_self', 'R_fbp',
               'D_external_100', 'D_self_100', 'L_eptv_1_1', 'L_awtv_1_1']
    for anchor in anchors:
        original = next(s for s in specs if s['condition'] == anchor)
        item = copy.deepcopy(original)
        item.update(condition='K_'+anchor, groups=['coefficient'], paired_parent=anchor)
        item['settings']['coefficient'] = 'locked_T4'
        specs.append(item)
    return specs


def _tv_backward_differences(volume):
    """Voxel-aligned backward differences with zero normal boundary derivative."""
    import torch
    result = []
    for axis in range(3):
        shape = list(volume.shape)
        shape[axis] = 1
        result.append(torch.cat((volume.new_zeros(shape), volume.diff(dim=axis)), dim=axis))
    return result


def _tv_comparison_weights(reference, foreground, settings):
    """Stop-gradient weights. All reference volumes use the same affine units."""
    import torch
    from med_guidance.regularization_components import component_weights
    method = settings['method']
    with torch.no_grad():
        reference = reference.detach()
        if method == 'uniform_axis':
            return [torch.ones_like(reference.diff(dim=i)) for i in range(3)], {}
        if method == 'edge':
            weights = component_weights(dict(normalized_reference=reference.cpu(), foreground=foreground.cpu()),
                'gradient_edge', scales=(.7, settings['parameter'], 2.1))
            return [w.to(reference) for w in weights], {}
        delta = _tv_backward_differences(reference)
        if method == 'uniform_iso':
            return [torch.ones_like(reference)], {}
        if method == 'eptv':
            # 3D isotropic adaptation; q=.05--.10 follows the paper's stated
            # 90--95% upper tail. Exclude exact-flat voxels from the histogram:
            # padded air otherwise makes sigma=0. This adaptation is recorded.
            magnitude = sum(d.square() for d in delta).sqrt()
            positive = magnitude[magnitude > 1e-12]
            raw_sigma = (torch.quantile(positive, settings['parameter']) if positive.numel()
                         else magnitude.new_tensor(1.))
            sigma = raw_sigma.clamp_min(1e-6)
            return [torch.exp(-(magnitude/sigma).square())], dict(
                sigma=float(sigma), sigma_floor_active=bool(raw_sigma < 1e-6),
                histogram_population='gradient_magnitude_gt_1e-12',
                histogram_voxels=int(positive.numel()),
                fraction_above_sigma=float((magnitude > sigma).float().mean()))
        if method == 'awtv':
            return [torch.exp(-(d/settings['parameter']).square()) for d in delta], dict(delta=settings['parameter'])
        raise ValueError('Unknown TV method: '+method)


def _tv_comparison_penalty(volume, weights, method):
    from med_guidance.semantic_regularizer import weighted_tv
    if method in ('edge', 'uniform_axis'):
        return weighted_tv(volume, weights)
    delta = _tv_backward_differences(volume)
    if method == 'awtv':
        # Directional weights INSIDE the square root (Liu et al., Eq. 15).
        return ((sum(w*d.square() for w, d in zip(weights, delta))+1e-12).sqrt()-1e-6).mean()
    if method not in ('uniform_iso', 'eptv'):
        raise ValueError('Unknown TV penalty: '+method)
    magnitude = (sum(d.square() for d in delta)+1e-12).sqrt()-1e-6
    return (weights[0]*magnitude).mean()


class ComparisonTV:
    """New operator; does not modify any pinned historical regularizer."""
    def __init__(self, bundle, settings, reference, log):
        import math
        import numpy as np
        import scipy
        import torch
        from med_guidance.regional_allocation import volume_digest
        self.settings, self.log = settings, log
        self.normalization = bundle['metadata']['normalization']
        self.shape = tuple(bundle['features']['normalized_reference'].shape)
        self.foreground = bundle['features']['foreground'].detach().cpu()
        self.updates = 0
        if reference.shape != bundle['features']['normalized_reference'].shape or not torch.isfinite(reference).all():
            raise ValueError('TV reference is not a finite volume on the common lattice')
        self.weights, info = _tv_comparison_weights(reference.detach().cpu(), self.foreground, settings)
        with torch.enable_grad():
            query = bundle['features']['normalized_reference'].detach().clone().requires_grad_(True)
            grad, = torch.autograd.grad(_tv_comparison_penalty(query, self.weights, settings['method']), query)
        norm = float(grad.double().norm())/self.normalization['scale']
        data_norm = bundle['metadata']['data_gradient_norm']
        if not math.isfinite(norm) or norm <= 0 or not math.isfinite(data_norm) or data_norm <= 0:
            raise ValueError('Zero/nonfinite calibration gradient; do not silently substitute a TV rule')
        self.coefficient = (settings['eta']*data_norm/norm if settings['coefficient'] == 'matched'
                            else bundle['coefficients']['structure'])
        if not math.isfinite(self.coefficient) or self.coefficient <= 0:
            raise ValueError('Nonfinite TV coefficient')
        self.evidence = dict(event='tv_comparison_setup', settings=settings, coefficient=self.coefficient,
            calibration_gradient_norm=norm, data_gradient_norm=data_norm,
            actual_reference_gradient_fraction=self.coefficient*norm/data_norm,
            normalization=self.normalization, reference_sha256=volume_digest(reference.cpu()),
            calibration_reference_sha256=volume_digest(bundle['features']['normalized_reference']),
            initial_weight_sha256=[volume_digest(w) for w in self.weights], weight_details=info,
            software=dict(torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__),
            external_foreground_shared=True, calibration_scope='saved_W_fixed_5000_voxel_data_loss_full_ramp')

    def loss(self, volume, iteration):
        import torch
        from med_guidance.regional_allocation import volume_digest
        if tuple(volume.shape) != self.shape:
            raise ValueError('TV comparison must operate on the full common lattice')
        normalized = (volume-self.normalization['lower'])/self.normalization['scale']
        interval = self.settings['update_interval']
        # Start all online arms with their declared initial map. First refresh
        # after interval completed optimization steps: iteration=5000+interval.
        if interval and iteration > 5000 and (iteration-5000) % interval == 0:
            self.weights, info = _tv_comparison_weights(normalized.detach(), self.foreground, self.settings)
            self.updates += 1
        else:
            info = {}
        self.weights = [w.to(volume) for w in self.weights]
        ramp = min(1., (iteration-5000+1)/200)
        value = self.coefficient*ramp*_tv_comparison_penalty(normalized, self.weights, self.settings['method'])
        step = iteration+1
        if step == 5001 or step % 100 == 0:
            with torch.enable_grad():
                probe = normalized.detach().requires_grad_(True)
                grad, = torch.autograd.grad(_tv_comparison_penalty(probe, self.weights, self.settings['method']), probe)
            self.log(dict(event='tv_comparison_step', global_step=step,
                tv_loss=float(value.detach()), coefficient=self.coefficient, own_ramp=ramp,
                blend=min(1., (step-5000)/1000), updates=self.updates,
                raw_volume_tv_gradient_norm=float(grad.double().norm())/self.normalization['scale'],
                weight_min=[float(w.min()) for w in self.weights],
                weight_mean=[float(w.mean()) for w in self.weights],
                zero_weight_fraction=[float((w == 0).float().mean()) for w in self.weights],
                weight_sha256=[volume_digest(w.detach().cpu()) for w in self.weights], weight_details=info))
        return value


def _instrument_tv_comparison(source):
    source = source.lstrip('\ufeff')
    old = '        frozen_regularizer = load_shared_regularizer(config, opts, resume_payload, start_iteration)\n'
    if source.count(old) != 1:
        raise ValueError('TV comparison trainer anchor missing or ambiguous')
    return source.replace(old, '        frozen_regularizer = _comparison_setup(config, opts, resume_payload, start_iteration)\n')


def _tv_comparison_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (_tv_comparison_specs,
        _tv_backward_differences, _tv_comparison_weights, _tv_comparison_penalty,
        ComparisonTV, _instrument_tv_comparison, _tv_comparison_worker))


def verify_tv_comparison(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'v2_tv_comparison_v1' or
            (manifest.get('scene'), manifest.get('views'), manifest.get('seed')) != ('abdomen', 6, 2027)):
        raise ValueError('Expected abdomen/6 single-seed TV comparison')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('TV comparison input changed: '+path)
    if (hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest() != manifest['operator_sha256']
            or arch.digest(suite/'operator_source.txt') != manifest['operator_sha256']):
        raise ValueError('TV comparison operator changed after preparation')
    study = manifest.get('study')
    if study not in (None, 'awtv_refinement_v1'):
        raise ValueError('Unknown TV comparison extension')
    specs = _awtv_refinement_specs() if study else _tv_comparison_specs()
    if len(manifest['experiments']) != len(specs):
        raise ValueError('TV comparison catalog changed')
    for exp, spec in zip(manifest['experiments'], specs):
        if any(exp.get(k) != v for k, v in spec.items()):
            raise ValueError('TV comparison settings changed')
        if any(exp.get(k) != v for k, v in manifest['original_fork'].items()):
            raise ValueError('TV comparisons require one exact 5000-step fork')
        if not exp.get('reused') and capacity.read_config(suite, exp).get('tv_comparison') != spec['settings']:
            raise ValueError('TV comparison config and manifest disagree')
    if study:
        _verify_awtv_refinement_inputs(suite, manifest)
    return manifest


def prepare_tv_comparison(root):
    import hashlib
    import yaml
    suite = root/'tv_comparison_v1'
    if suite.exists():
        return suite, verify_tv_comparison(suite)
    baseline = full.verify_baseline(root)
    controls = {n: capacity.unique(baseline, n) for n in ('C3_growth_full', 'T4_growth_edge', 'W_growth_full', 'W_fixed')}
    rows = {n: capacity.load_row(root/'baseline', baseline, e) for n, e in controls.items()}
    if any(r['status'] != 'complete' for r in rows.values()):
        raise ValueError('Complete and audit existing C3/T4 and warmups first; no repeats')
    cfg = capacity.read_config(root/'baseline', controls['T4_growth_edge'])
    c3 = capacity.read_config(root/'baseline', controls['C3_growth_full'])
    expected = dict(data='abdomen', num_proj=6, ablation_seed=2027, max_iter=15000,
        low_reso_stage=5000, transition_iters=1000, num_gaussian=50000, max_gaussians=300000,
        growth_comparison_full_step=5000, growth_comparison_initialization='full',
        early_stop_patience=0, frozen_regularization_ramp=200, frozen_gradient_fraction=.1,
        freeze_densify_after_low_res=True, tv_weight=0)
    left, right = copy.deepcopy(c3), copy.deepcopy(cfg)
    left.pop('frozen_regularization_mode', None)
    right.pop('frozen_regularization_mode', None)
    if (left != right or any(cfg.get(k) != v for k, v in expected.items())
            or cfg.get('med_guidance', {}).get('enabled') or cfg.get('fixed_gaussian_count', 0)):
        raise ValueError('Expected the unchanged C3/T4 full-FBP 50k/300k v2 controls')
    reference = {k: controls['T4_growth_edge'][k] for k in ('frozen_volume_prior',
        'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256')}
    fork = {k: controls['C3_growth_full'][k] for k in ('resume_checkpoint', 'resume_sha256', 'fork_step')}
    if fork['fork_step'] != 5000 or any(controls['T4_growth_edge'].get(k) != v for k, v in fork.items()):
        raise ValueError('C3/T4 must share the exact original 5000-step checkpoint')
    source = _tv_comparison_operator_source()
    manifest = dict(kind='v2_tv_comparison_v1', scene='abdomen', views=6, seed=2027,
        repeats=1, steps=15000, created=utc_now(), uses_medgemma=False,
        acquisition_protocol=baseline['acquisition_protocol'],
        source_sha256=copy.deepcopy(baseline['source_sha256']), datasets=baseline['datasets'],
        external_sha256=dict(baseline.get('external_sha256', {})),
        operator_sha256=hashlib.sha256(source.encode()).hexdigest(),
        control_suite=str(root/'baseline'), reference=reference, original_fork=fork,
        original_warmup_directory=rows['W_growth_full']['directory'], experiments=[],
        coefficient_alias={'K_edge_external': 'T4_growth_edge'},
        literature_scope='3D regularizer adaptations inside the SAME Gaussian/Adam/projector; not original solvers',
        selection='Predeclared central settings; grids are descriptive sensitivity, not held-out evidence')
    scientific = ('med_guidance/semantic_regularizer.py', 'med_guidance/regularization_components.py',
                  'med_guidance/frozen_volume_regularizer.py', 'med_guidance/regional_allocation.py')
    manifest['source_sha256'].update({p: arch.digest(ROOT/p) for p in scientific})
    paths = [root/'baseline/manifest.json', Path(reference['frozen_volume_prior']), Path(fork['resume_checkpoint'])]
    for name, exp in controls.items():
        paths += [root/'baseline'/exp['config'], Path(rows[name]['directory'])/'train_log.jsonl']
    manifest['external_sha256'].update({str(p): arch.digest(p) for p in paths})
    compile(_instrument_tv_comparison((ROOT/'train_ct_recon.py').read_text(encoding='utf-8')),
            str(ROOT/'train_ct_recon.py'), 'exec')
    (suite/'configs').mkdir(parents=True)
    for spec in _tv_comparison_specs():
        name = spec['condition']
        config = copy.deepcopy(c3 if name == 'C3_growth_full' else cfg)
        if not spec['reused']:
            config['tv_comparison'] = spec['settings']
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        exp = dict(spec, id=f'abdomen_v6_{name}', scene='abdomen', views=6, seed=2027,
            repeat=1, expected_steps=15000, config=path.relative_to(suite).as_posix(),
            config_sha256=arch.digest(path), **fork, **reference)
        manifest['experiments'].append(exp)
    (suite/'operator_source.txt').write_bytes(source.encode())
    arch.dump_json(suite/'manifest.json', manifest)
    count = sum(not e['reused'] for e in manifest['experiments'])
    print(f'Prepared {count} new TV conditions; C3/T4 and all warmups reused. No MedGemma.', flush=True)
    return suite, verify_tv_comparison(suite)


def _tv_comparison_worker(argv):
    import random
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison-suite', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.comparison_suite.resolve()
    manifest = verify_tv_comparison(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if exp.get('reused') or args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('TV worker may only run new conditions with the pinned trainer')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()))
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)
    def setup(cfg, opts, resume, start):
        if (resume is None or start != 5000 or opts.fork_step != 5000
                or Path(opts.resume).resolve() != Path(exp['resume_checkpoint']).resolve()
                or opts.resume_sha256 != exp['resume_sha256']
                or cfg.get('tv_comparison') != exp['settings']):
            raise ValueError('TV worker checkpoint/settings differ from manifest')
        ref = manifest['reference']
        if (Path(opts.frozen_volume_prior).resolve() != Path(ref['frozen_volume_prior']).resolve()
                or opts.frozen_volume_prior_sha256 != ref['frozen_volume_prior_sha256']):
            raise ValueError('TV worker prior differs from manifest')
        guard = FrozenVolumeRegularizer(ref['frozen_volume_prior'], ref['frozen_volume_prior_sha256'],
            ref['prior_reference_checkpoint_sha256'], 300000, 'structure', 5000, 200)
        if (guard.evidence.get('component_variant') != 'gradient_edge'
                or guard.evidence.get('projection_loss_normalization') != 'voxel'
                or guard.evidence.get('acquisition_protocol') != manifest['acquisition_protocol']):
            raise ValueError('Expected original voxel-calibrated v2 edge reference')
        bundle = torch.load(ref['frozen_volume_prior'], map_location='cpu', weights_only=True)
        source = exp['settings']['reference']
        with torch.no_grad():
            if source == 'external':
                reference = bundle['features']['normalized_reference'].clone()
            else:
                # Neither test volume nor validation rays enter this hook.
                raw = (namespace['gaussians'].grid_sample(namespace['grid'])[0, ..., 0]
                       if source == 'self' else namespace['fbp_recon'][0, ..., 0])
                norm = bundle['metadata']['normalization']
                reference = (raw.detach().cpu()-norm['lower'])/norm['scale']
        reg = ComparisonTV(bundle, exp['settings'], reference, log)
        reg.evidence.update(operator_sha256=manifest['operator_sha256'],
            prior_sha256=ref['frozen_volume_prior_sha256'], checkpoint_sha256=exp['resume_sha256'])
        return reg
    namespace['_comparison_setup'] = setup
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    started = time.perf_counter()
    try:
        exec(compile(_instrument_tv_comparison(args.entry.read_text(encoding='utf-8')),
                     str(args.entry), 'exec'), namespace)
        log(dict(event='tv_comparison_cost', seconds=time.perf_counter()-started,
                 scope='process_only_shared_prefix_and_external_reference_excluded'))
    finally:
        sys.argv = previous


def _tv_comparison_row(suite, manifest, exp):
    if exp.get('reused'):
        baseline = arch.read_manifest(Path(manifest['control_suite']))
        row = capacity.load_row(Path(manifest['control_suite']), baseline, capacity.unique(baseline, exp['condition']))
        row = dict(row, **{k: exp[k] for k in ('reused', 'settings', 'condition', 'resume_sha256', 'fork_step')})
        if row.get('directory'):
            row['fork_evidence'] = next((r for r in arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
                                         if r.get('event') == 'fork_state'), {})
        row['summary'] = _timing_summary(row)
        return row
    row = dict(exp, status='not_run')
    receipt = arch.latest_receipt(suite, exp)
    if receipt:
        row['status'] = receipt['status']
        if receipt.get('run_directory'):
            directory = suite/receipt['run_directory']
            row.update(arch.collect_run(directory, 15000))
            if receipt.get('status') != 'complete' or receipt.get('exit_code') != 0:
                row['status'] = receipt['status']
            else:
                row.update(transfer.v2.audit_run(directory, capacity.read_config(suite, exp),
                                                manifest['acquisition_protocol'], 15000))
                records = arch.read_jsonl(directory/'train_log.jsonl')
                setup = [r for r in records if r.get('event') == 'tv_comparison_setup']
                steps = [r for r in records if r.get('event') == 'tv_comparison_step']
                forks = [r for r in records if r.get('event') == 'fork_state']
                guards = [r for r in records if r.get('event') == 'growth_budget_verified']
                errors = row.setdefault('audit_errors', [])
                evidence = setup[0] if len(setup) == 1 else {}
                if (evidence.get('settings') != exp['settings']
                        or evidence.get('operator_sha256') != manifest['operator_sha256']
                        or evidence.get('prior_sha256') != manifest['reference']['frozen_volume_prior_sha256']):
                    errors.append('tv_setup_mismatch')
                fork = forks[0] if len(forks) == 1 else {}
                if fork.get('global_step') != 5000 or fork.get('checkpoint_sha256') != exp['resume_sha256']:
                    errors.append('tv_fork_mismatch')
                guard = guards[-1] if guards else {}
                if (guard.get('observed_steps') != 15000 or guard.get('exact_checks') != 10001
                        or guard.get('cap') != 300000 or guard.get('final_count') != 300000
                        or guard.get('peak_count', float('inf')) > 300000):
                    errors.append('tv_capacity_mismatch')
                if {r['global_step'] for r in steps} != {5001, *range(5100, 15001, 100)}:
                    errors.append('tv_steps_incomplete')
                interval = exp['settings']['update_interval']
                for step in steps:
                    completed = step['global_step']
                    updates = (completed-5001)//interval if interval else 0
                    if (step.get('updates') != updates or step.get('coefficient') != evidence.get('coefficient')
                            or not arch.finite(step.get('tv_loss')) or step['tv_loss'] < 0
                            or not arch.finite(step.get('raw_volume_tv_gradient_norm'))
                            or step.get('own_ramp') != min(1., (completed-5000)/200)
                            or step.get('blend') != min(1., (completed-5000)/1000)):
                        errors.append('tv_loss_or_update_evidence_invalid')
                        break
                if not steps or not any(r.get('tv_loss', 0) > 0 for r in steps):
                    errors.append('tv_not_applied')
                row.update(fork_evidence=fork, setup=evidence, tv_steps=steps,
                           cost=[r for r in records if r.get('event') == 'tv_comparison_cost'])
                if errors:
                    row['status'] = 'invalid'
    row['summary'] = _timing_summary(row)
    if row['status'] == 'complete' and (row['summary']['final'] is None or row['summary']['late_mean'] is None):
        row.setdefault('audit_errors', []).append('tv_final_or_late_window_incomplete')
        row['status'] = 'invalid'
    return row


def report_tv_comparison(suite):
    manifest = verify_tv_comparison(suite)
    rows = [_tv_comparison_row(suite, manifest, e) for e in manifest['experiments']]
    by_name = {r['condition']: r for r in rows}
    pairs = [('T4_growth_edge', 'C3_growth_full'), ('T4_growth_edge', 'U_uniform_axis_4'),
             ('L_eptv_1_1', 'U_uniform_iso_4'), ('L_awtv_1_1', 'U_uniform_iso_4'),
             ('T4_growth_edge', 'L_eptv_1_1'), ('T4_growth_edge', 'L_awtv_1_1'),
             ('R_self', 'T4_growth_edge'), ('R_fbp', 'T4_growth_edge')]
    pairs += [(f'D_{ref}_{i}', 'T4_growth_edge' if ref == 'external' else 'R_self')
              for ref in ('external', 'self') for i in (1, 100)]
    pairs += [(f'L_{method}_1_1', f'D_{method}_frozen') for method in ('eptv', 'awtv')]
    pairs += [(f'R_{method}_external', f'D_{method}_frozen') for method in ('eptv', 'awtv')]
    pairs += [('T4_growth_edge', f'R_{method}_external') for method in ('eptv', 'awtv')]
    pairs += [(e['condition'], e['paired_parent']) for e in manifest['experiments'] if 'paired_parent' in e]
    contrasts = [_timing_contrast(by_name[a], by_name[b], 5001) for a, b in pairs
                 if by_name[a]['status'] == by_name[b]['status'] == 'complete']
    for pair, contrast in zip([(a, b) for a, b in pairs if by_name[a]['status'] == by_name[b]['status'] == 'complete'], contrasts):
        contrast['label'] = pair[0]+' - '+pair[1]
    # Do not select an apparent winner from a partially finished grid.
    grids = {}
    for method in ('uniform_axis', 'uniform_iso', 'edge', 'eptv', 'awtv'):
        subset = [r for r in rows if r['settings']['method'] == method and
                  (r['condition'].startswith(('U_', 'L_')) or r['condition'] == 'T4_growth_edge')]
        ready = len(subset) == 9 and all(r['status'] == 'complete' and r['summary']['final'] for r in subset)
        grids[method] = dict(conditions=[r['condition'] for r in subset], complete=ready,
            oracle_final_psnr_winner=(max(subset, key=lambda r: r['summary']['final'][arch.METRICS[0]])['condition'] if ready else None))
    report = dict(protocol=manifest['kind'], runs=rows, contrasts=contrasts, grids=grids,
        all_complete=all(r['status'] == 'complete' for r in rows), aliases=manifest['coefficient_alias'],
        primary='Predeclared central settings; step 15000 and mean of all 11 evaluations at 14000..15000',
        grid_scope='Nine settings per family. Test-metric oracle sensitivity only, NOT held-out validation or a superiority claim.',
        reference_scope='All arms retain the external common calibration volume, affine units and foreground. Self/FBP change only the weight reference.',
        coefficient_scope='One T4 numeric lambda versus per-rule gradient matching on this case; does not establish cross-case transfer.',
        literature_scope=manifest['literature_scope'],
        cost_scope='Process wall times under concurrency exclude shared prefix/reference. Count auxiliary reconstruction cost separately.')
    arch.dump_json(suite/'tv_comparison_report.json', report)
    _write_timing_summary(suite/'tv_comparison_summary.csv', rows)
    for contrast in contrasts:
        print(contrast['label']+': final delta='+str(contrast['delta_final']), flush=True)
    return report


@contextmanager
def _tv_comparison_commands():
    from unittest.mock import patch
    original = arch.training_command
    def command(a, s, exp, attempt, gpu):
        if exp.get('reused'):
            raise ValueError('Refuse to repeat completed TV controls')
        _, cmd = original(a, s, exp, attempt, gpu)
        return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
            '--tv-comparison-worker', '--comparison-suite', str(s), *cmd[2:]]
    with patch.object(arch, 'training_command', command):
        yield


def run_tv_comparison(args):
    root = args.suite.expanduser().resolve()
    if getattr(args, 'tv_comparison_report', False):
        return report_tv_comparison(root/'tv_comparison_v1')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Training worker/thread counts must be positive')
    gpus = arch.resolve_gpus(args)
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_tv_comparison(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            groups = set(args.tv_groups or ('uniform', 'reference', 'dynamic', 'coefficient', 'literature'))
            selected = {e['condition'] for e in manifest['experiments'] if not e['reused'] and groups.intersection(e['groups'])}
            # Include missing parents needed to interpret a requested subset.
            parents = {e.get('paired_parent') for e in manifest['experiments'] if e['condition'] in selected}
            selected.update(p for p in parents if p)
            if 'reference' in groups or 'dynamic' in groups:
                selected.update(('R_self', 'R_fbp'))
            if 'reference' in groups:
                selected.update(('D_eptv_frozen', 'D_awtv_frozen'))
            if 'dynamic' in groups:
                selected.update(('L_eptv_1_1', 'L_awtv_1_1'))
            training = training_args(args, suite, gpus)
            training.dry_run = args.dry_run
            training.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in selected]
            with _tv_comparison_commands():
                arch.run(training)
            if args.dry_run:
                return manifest
            report = report_tv_comparison(suite)
            incomplete = [r['condition'] for r in report['runs'] if r['condition'] in selected and r['status'] != 'complete']
            if incomplete:
                raise ValueError('TV comparison failed completion/audit: '+', '.join(incomplete))
            return report


def _awtv_refinement_controls():
    return ('L_awtv_0_1', 'L_awtv_1_1', 'D_awtv_frozen', 'R_awtv_external')


def _awtv_refinement_specs():
    """Only the four authorized missing cells; reuse the deployed TV operator."""
    return [dict(condition=name, settings=dict(method='awtv', reference=reference,
                update_interval=interval, eta=eta, parameter=.03, coefficient='matched'),
                groups=['awtv_refinement'], reused=None)
            for name, eta, reference, interval in (
                ('AW_dynamic_001', .01, 'self', 1),
                ('AW_dynamic_002', .02, 'self', 1),
                ('AW_frozen_self_003', .03, 'self', 0),
                ('AW_frozen_external_003', .03, 'external', 0))]


def _awtv_refinement_pairs():
    return [('AW_dynamic_001', 'L_awtv_0_1', 'strength'),
            ('AW_dynamic_002', 'L_awtv_0_1', 'strength'),
            ('AW_dynamic_002', 'AW_dynamic_001', 'strength'),
            ('AW_frozen_self_003', 'L_awtv_0_1', 'freeze'),
            ('AW_frozen_external_003', 'AW_frozen_self_003', 'reference'),
            ('AW_frozen_external_003', 'L_awtv_0_1', 'reference_and_freeze'),
            ('AW_frozen_self_003', 'D_awtv_frozen', 'strength'),
            ('AW_frozen_external_003', 'R_awtv_external', 'strength'),
            ('D_awtv_frozen', 'L_awtv_1_1', 'freeze'),
            ('R_awtv_external', 'D_awtv_frozen', 'reference')]


def _awtv_refinement_design_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (
        _awtv_refinement_controls, _awtv_refinement_specs, _awtv_refinement_pairs))


def _verify_awtv_refinement_inputs(suite, manifest):
    import hashlib
    source = Path(manifest['source_tv_suite'])
    original = arch.read_manifest(source)
    if source.resolve() == suite.resolve() or original.get('study') is not None:
        raise ValueError('AwTV extension must reference the original TV comparison suite')
    original = verify_tv_comparison(source)
    if (arch.digest(suite/'design_source.txt') != manifest['design_sha256']
            or hashlib.sha256(_awtv_refinement_design_source().encode()).hexdigest() != manifest['design_sha256']
            or manifest['reused_conditions'] != list(_awtv_refinement_controls())
            or manifest['original_fork'] != original['original_fork']
            or manifest['reference'] != original['reference']
            or manifest['operator_sha256'] != original['operator_sha256']):
        raise ValueError('AwTV extension design or original fork/reference changed')
    template = capacity.read_config(source, capacity.unique(original, 'L_awtv_0_1'))
    for exp in manifest['experiments']:
        expected = dict(template, tv_comparison=exp['settings'])
        if (capacity.read_config(suite, exp) != expected
                or any(exp.get(k) != v for k, v in original['reference'].items())
                or exp['expected_steps'] != 15000 or exp['seed'] != 2027 or exp['repeat'] != 1):
            raise ValueError('AwTV extension changed more than the authorized TV settings')


def prepare_awtv_refinement(root):
    import hashlib
    import yaml
    suite, source = root/'awtv_refinement_v1', root/'tv_comparison_v1'
    if suite.exists():
        manifest = verify_tv_comparison(suite)
        if manifest.get('study') != 'awtv_refinement_v1':
            raise ValueError('Refuse to schedule anything except the four-condition AwTV extension')
        return suite, manifest
    original = verify_tv_comparison(source)
    if original.get('study') is not None:
        raise ValueError('Expected the original 64-condition TV suite')
    controls = {name: capacity.unique(original, name) for name in _awtv_refinement_controls()}
    rows = {name: _tv_comparison_row(source, original, exp) for name, exp in controls.items()}
    if any(row['status'] != 'complete' for row in rows.values()):
        raise ValueError('AwTV controls must already be complete and audited; they will not be rerun')
    template = controls['L_awtv_0_1']
    config = capacity.read_config(source, template)
    manifest = copy.deepcopy(original)
    design = _awtv_refinement_design_source()
    manifest.update(study='awtv_refinement_v1', created=utc_now(), source_tv_suite=str(source),
        reused_conditions=list(controls), experiments=[], coefficient_alias={},
        design_sha256=hashlib.sha256(design.encode()).hexdigest(),
        selection='Four follow-up conditions selected after the abdomen grid; exploratory single-case, not independent validation')
    paths = [source/'manifest.json', source/'operator_source.txt']
    for name, exp in controls.items():
        paths += [source/exp['config'], Path(rows[name]['directory'])/'train_log.jsonl']
        receipts = sorted((source/'runs'/f'{exp["id"]}_s{exp["seed"]}').glob('attempt_*/result.json'))
        paths.append(receipts[-1])
    manifest['external_sha256'].update({str(p): arch.digest(p) for p in paths})
    (suite/'configs').mkdir(parents=True)
    for spec in _awtv_refinement_specs():
        name = spec['condition']
        cfg = dict(config, tv_comparison=spec['settings'])
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp = dict(copy.deepcopy(template), **spec)
        exp.update(id=f'abdomen_v6_{name}', config=path.relative_to(suite).as_posix(),
                   config_sha256=arch.digest(path))
        manifest['experiments'].append(exp)
    (suite/'operator_source.txt').write_bytes((source/'operator_source.txt').read_bytes())
    (suite/'design_source.txt').write_bytes(design.encode())
    arch.dump_json(suite/'manifest.json', manifest)
    print('Prepared four AwTV branches from the existing step-5000 fork; all earlier conditions reused.', flush=True)
    return suite, verify_tv_comparison(suite)


def report_awtv_refinement(suite):
    import math
    manifest = verify_tv_comparison(suite)
    if manifest.get('study') != 'awtv_refinement_v1':
        raise ValueError('Expected the four-condition AwTV extension')
    source = Path(manifest['source_tv_suite'])
    original = verify_tv_comparison(source)
    rows = [dict(_tv_comparison_row(source, original, capacity.unique(original, name)),
                 reused=True, source_suite=str(source)) for name in manifest['reused_conditions']]
    rows += [_tv_comparison_row(suite, manifest, exp) for exp in manifest['experiments']]
    by_name = {row['condition']: row for row in rows}
    contrasts = []
    for child, parent, factor in _awtv_refinement_pairs():
        a, b = by_name[child], by_name[parent]
        if a['status'] != 'complete' or b['status'] != 'complete':
            continue
        contrast = _timing_contrast(a, b, 5001)
        sa, sb = a.get('setup', {}), b.get('setup', {})
        checks = {k: bool(sa.get(k) is not None and sa[k] == sb.get(k)) for k in
                  ('prior_sha256', 'calibration_reference_sha256', 'normalization',
                   'reference_sha256', 'initial_weight_sha256')}
        expected_ratio = a['settings']['eta']/b['settings']['eta']
        ca, cb = sa.get('coefficient'), sb.get('coefficient')
        ratio = ca/cb if arch.finite(ca) and arch.finite(cb) and cb > 0 else None
        ratio_matches = (ratio is not None and math.isclose(
            ratio, expected_ratio, rel_tol=1e-6, abs_tol=1e-12))
        required_checks = dict(exact_shared_checkpoint=bool(contrast['exact_shared_checkpoint']))
        required_checks.update({k: checks[k] for k in
                               ('prior_sha256', 'calibration_reference_sha256', 'normalization')})
        if factor in ('strength', 'freeze'):
            required_checks.update(reference_sha256=checks['reference_sha256'],
                                   initial_weight_sha256=checks['initial_weight_sha256'],
                                   coefficient_ratio_matches=ratio_matches)
        failed_checks = [name for name, passed in required_checks.items() if not passed]
        contrast.update(label=child+' - '+parent, factor=factor, input_checks=checks,
            actual_coefficient_ratio=ratio, expected_ratio_if_same_weights=expected_ratio,
            coefficient_ratio_matches=ratio_matches, required_pair_checks=required_checks,
            failed_pair_checks=failed_checks, factor_attribution_eligible=not failed_checks)
        contrasts.append(contrast)
    report = dict(protocol=manifest['study'], runs=rows, contrasts=contrasts,
        all_complete=all(row['status'] == 'complete' for row in rows),
        primary='Step 15000 and mean of all 11 evaluations at 14000..15000; no best-step substitution',
        inference=manifest['selection'],
        reference_scope='Self weights still share external calibration/normalization; not removal of all auxiliary-reference cost',
        pair_scope='Exact input hashes and coefficient ratios are checked; failed checks prohibit one-factor attribution, not silent reruns')
    arch.dump_json(suite/'awtv_refinement_report.json', report)
    _write_timing_summary(suite/'awtv_refinement_summary.csv', rows)
    for contrast in contrasts:
        print(contrast['label']+': final delta='+str(contrast['delta_final'])+
              '; paired inputs valid='+str(contrast['factor_attribution_eligible']), flush=True)
        if contrast['failed_pair_checks']:
            print('  Pair audit: failed='+', '.join(contrast['failed_pair_checks'])+
                  '; coefficient ratio='+str(contrast['actual_coefficient_ratio'])+
                  '; expected if same weights='+str(contrast['expected_ratio_if_same_weights'])+
                  '; ratio required='+str('coefficient_ratio_matches' in contrast['required_pair_checks']), flush=True)
    return report


def run_awtv_refinement(args):
    root = args.suite.expanduser().resolve()
    if getattr(args, 'awtv_refinement_report', False):
        return report_awtv_refinement(root/'awtv_refinement_v1')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Training worker/thread counts must be positive')
    gpus = arch.resolve_gpus(args)
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_awtv_refinement(root)
        with _consensus_exclusive(suite/'active_run.lock'):
            check_attempts(suite, manifest, args.retry_failed)
            training = training_args(args, suite, gpus)
            training.dry_run = args.dry_run
            training.ids = [exp['id'] for exp in manifest['experiments']]
            with _tv_comparison_commands():
                arch.run(training)
            if args.dry_run:
                return manifest
            report = report_awtv_refinement(suite)
            if not report['all_complete']:
                raise ValueError('AwTV extension failed completion/audit; inspect awtv_refinement_report.json')
            return report


def _innovation_specs():
    """Missing abdomen mechanisms and a locked two-policy transfer study."""
    specs = []
    for scene, name, reference, update, coefficient, shift in (
            ('abdomen', 'I_fbp', 'fbp', 0, 'matched', False),
            ('abdomen', 'I_external_dynamic', 'external', 1, 'matched', False),
            ('abdomen', 'I_shifted', 'external', 0, 'locked_abdomen', True),
            *((scene, name, 'external', 0, coefficient, False)
              for scene in ('chest', 'foot', 'head', 'jaw')
              for name, coefficient in (('I_calibrated', 'matched'), ('I_locked', 'locked_abdomen')))):
        specs.append(dict(scene=scene, condition=name, shifted=shift,
            settings=dict(method='awtv', reference=reference, update_interval=update,
                          eta=.03, parameter=.03, coefficient=coefficient)))
    return specs


class InnovationTV(ComparisonTV):
    """Keep the deployed AwTV loss/update rule; isolate shift and lambda transfer."""
    def __init__(self, bundle, settings, reference, log, shifted=False, locked_lambda=None):
        import torch
        from med_guidance.regional_allocation import volume_digest
        super().__init__(bundle, dict(settings, coefficient='matched'), reference, log)
        self.settings = settings
        self.evidence['settings'] = settings
        self.evidence['aligned_weight_sha256'] = list(self.evidence['initial_weight_sha256'])
        shifts = [n//2 for n in reference.shape] if shifted else [0, 0, 0]
        if shifted:
            if settings['update_interval'] or settings['reference'] != 'external':
                raise ValueError('Only frozen external weights can be spatially shifted')
            # One identical cyclic translation for all directional maps: exact marginals retained.
            self.weights = [torch.roll(w, shifts, (0, 1, 2)) for w in self.weights]
            with torch.enable_grad():
                query = bundle['features']['normalized_reference'].detach().clone().requires_grad_(True)
                gradient, = torch.autograd.grad(_tv_comparison_penalty(query, self.weights, 'awtv'), query)
            self.evidence['calibration_gradient_norm'] = float(gradient.double().norm())/self.normalization['scale']
        norm, data_norm = self.evidence['calibration_gradient_norm'], self.evidence['data_gradient_norm']
        if not arch.finite(norm) or norm <= 0:
            raise ValueError('Invalid innovation calibration gradient')
        matched = settings['eta']*data_norm/norm
        if settings['coefficient'] == 'locked_abdomen' and locked_lambda is None:
            raise ValueError('Fixed-lambda arm requires the recorded abdomen coefficient')
        self.coefficient = matched if locked_lambda is None else locked_lambda
        if not arch.finite(self.coefficient) or self.coefficient <= 0:
            raise ValueError('Invalid innovation coefficient')
        self.evidence.update(coefficient=self.coefficient, matched_coefficient=matched,
            actual_reference_gradient_fraction=self.coefficient*norm/data_norm,
            weight_shift_zyx=shifts, initial_weight_sha256=[volume_digest(w) for w in self.weights])


def _innovation_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (
        _innovation_specs, InnovationTV, _innovation_worker))


def _innovation_control_row(pointer):
    source = Path(pointer['suite'])
    manifest = arch.read_manifest(source)
    exp = capacity.unique(manifest, pointer['condition'])
    if manifest.get('kind') == 'v2_tv_comparison_v1':
        row = _tv_comparison_row(source, manifest, exp)
    else:
        row = capacity.load_row(source, manifest, exp)
        row.update({k: exp[k] for k in ('resume_sha256', 'fork_step') if k in exp})
        if row.get('directory'):
            row['fork_evidence'] = next((r for r in arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
                                         if r.get('event') == 'fork_state'), {})
        row['summary'] = _timing_summary(row)
    return dict(row, scene=pointer['scene'], reused=True, source_suite=str(source))


INNOVATION_SCENES = ('abdomen', 'chest', 'foot', 'head', 'jaw')


def _innovation_transfer_sources(paths, scenes=INNOVATION_SCENES[1:]):
    if not scenes:
        return {}
    roots = [Path(p).expanduser().resolve() for p in paths] if paths else [ROOT/'results']
    matches = {scene: set() for scene in scenes}
    for root in roots:
        if not root.is_dir():
            raise ValueError('Transfer search directory missing: '+str(root))
        candidates = [root/'manifest.json'] if (root/'manifest.json').is_file() else root.rglob('manifest.json')
        for path in candidates:
            try:
                manifest = arch.read_manifest(path.parent)
            except (OSError, ValueError):
                continue
            scene = manifest.get('scene')
            if (manifest.get('kind') == 'v2_growth_edge_transfer' and scene in matches
                    and manifest.get('views') == 6 and manifest.get('seed') == 2027):
                matches[scene].add(path.parent.resolve())
    problems = {scene: [str(p) for p in sorted(found)] for scene, found in matches.items() if len(found) != 1}
    if problems:
        raise ValueError('Need exactly one existing transfer suite per scene; empty lists mean missing. '
            'Copy the completed suites/checkpoints or pass --transfer-suites DIR [DIR ...]. '
            'To run only the available abdomen mechanisms, use --innovation-scenes abdomen. '
            'No warmup or completed condition will be rerun: '+str(problems))
    return {scene: next(iter(found)) for scene, found in matches.items()}


def prepare_innovation_ablation(root, transfer_paths=(), scenes=None):
    import hashlib
    import torch
    import yaml
    suite = root/'innovation_ablation_v1'
    selected = set(INNOVATION_SCENES if scenes is None else scenes)
    if not selected or not selected <= set(INNOVATION_SCENES):
        raise ValueError('Select abdomen/chest/foot/head/jaw; pelvis is excluded')
    previous = verify_innovation_ablation(suite) if suite.exists() else None
    bound = set(previous['scenes']) if previous else set()
    if previous and selected <= bound:
        return suite, previous
    # Abdomen supplies the locked coefficient even for a transfer-only invocation.
    prepared = [s for s in INNOVATION_SCENES if s in selected | bound | {'abdomen'}]
    original = verify_tv_comparison(root/'tv_comparison_v1')
    verify_tv_comparison(root/'awtv_refinement_v1')
    transfers = {s: Path(previous['states'][s]['source_suite']) for s in prepared if s in bound and s != 'abdomen'}
    transfers.update(_innovation_transfer_sources(transfer_paths,
                     [s for s in prepared if s not in bound and s != 'abdomen']))
    controls = [dict(scene='abdomen', suite=str(root/dirname), condition=name)
        for dirname, names in (
            ('tv_comparison_v1', ('C3_growth_full', 'T4_growth_edge', 'U_uniform_iso_0')),
            ('awtv_refinement_v1', ('AW_frozen_external_003', 'AW_frozen_self_003', 'AW_dynamic_002')))
        for name in names]
    for scene in prepared[1:]:
        source = transfers[scene]
        transfer.verify(source)
        controls += [dict(scene=scene, suite=str(source), condition=name)
                     for name in ('C3_growth_full', 'T4_growth_edge')]
    rows = [_innovation_control_row(p) for p in controls]
    if any(r['status'] != 'complete' or r['summary']['final'] is None or r['summary']['late_mean'] is None for r in rows):
        raise ValueError('Required existing controls must be complete through 15000, including the late window; no reruns')
    anchor = next(r for r in rows if r['condition'] == 'AW_frozen_external_003')
    anchor_lambda = anchor['setup']['coefficient']
    if not arch.finite(anchor_lambda) or anchor_lambda <= 0:
        raise ValueError('The completed abdomen anchor has no positive recorded lambda')
    if previous and anchor_lambda != previous['anchor_coefficient']:
        raise ValueError('Cannot change the locked abdomen coefficient when extending the study')
    source_dirs = {Path(p['suite']) for p in controls}
    sources, external, datasets = {}, {}, {}
    for source in source_dirs:
        old = arch.read_manifest(source)
        for key, sha in old['source_sha256'].items():
            if key in sources and sources[key] != sha:
                raise ValueError('Cross-scene training source differs: '+key)
            sources[key] = sha
        external.update(old.get('external_sha256', {}))
        external[str(source/'manifest.json')] = arch.digest(source/'manifest.json')
        for data in old.get('datasets', []):
            if data['path'] in datasets and datasets[data['path']] != data:
                raise ValueError('Cross-scene dataset pin conflict')
            datasets[data['path']] = data
    for pointer, row in zip(controls, rows):
        source = Path(pointer['suite'])
        exp = capacity.unique(arch.read_manifest(source), pointer['condition'])
        receipt = sorted((source/'runs'/f'{exp["id"]}_s2027').glob('attempt_*/result.json'))
        for path in (source/exp['config'], Path(row['directory'])/'train_log.jsonl', *receipt[-1:]):
            external[str(path)] = arch.digest(path)
    states = {}
    for scene in prepared:
        if scene in bound:
            states[scene] = previous['states'][scene]
            continue
        source = root/'tv_comparison_v1' if scene == 'abdomen' else transfers[scene]
        old = arch.read_manifest(source)
        t4, c3 = (capacity.unique(old, n) for n in ('T4_growth_edge', 'C3_growth_full'))
        cfg = capacity.read_config(source, t4)
        expected = dict(data=scene, num_proj=6, ablation_seed=2027, max_iter=15000,
            num_gaussian=50000, max_gaussians=300000, growth_comparison_initialization='full',
            growth_comparison_full_step=5000, low_reso_stage=5000, transition_iters=1000,
            early_stop_patience=0, tv_weight=0, projection_loss_normalization='voxel',
            frozen_regularization_ramp=200, freeze_densify_after_low_res=True)
        if (any(cfg.get(k) != v for k, v in expected.items()) or cfg.get('med_guidance', {}).get('enabled')
                or old['acquisition_protocol'] != original['acquisition_protocol']):
            raise ValueError('Transfer must use the existing matched C3/T4 v2 recipe: '+scene)
        fork = {k: t4[k] for k in ('resume_checkpoint', 'resume_sha256', 'fork_step')}
        ref = {k: t4[k] for k in ('frozen_volume_prior', 'frozen_volume_prior_sha256', 'prior_reference_checkpoint_sha256')}
        if fork['fork_step'] != 5000 or any(c3.get(k) != v for k, v in fork.items()):
            raise ValueError('C3/T4 do not share the exact existing fork: '+scene)
        for key, sha_key in (('resume_checkpoint', 'resume_sha256'), ('frozen_volume_prior', 'frozen_volume_prior_sha256')):
            path = Path((fork if key in fork else ref)[key])
            sha = (fork if key in fork else ref)[sha_key]
            if arch.digest(path) != sha:
                raise ValueError('Missing/changed saved transfer artifact: '+str(path))
            external[str(path)] = sha
        bundle = torch.load(ref['frozen_volume_prior'], map_location='cpu', weights_only=True)
        settings = dict(method='awtv', reference='external', update_interval=0,
                        eta=.03, parameter=.03, coefficient='matched')
        reg = InnovationTV(bundle, settings, bundle['features']['normalized_reference'], lambda _: None)
        if scene == 'abdomen':
            import math
            if (any(reg.evidence[k] != anchor['setup'].get(k) for k in
                    ('normalization', 'reference_sha256', 'calibration_reference_sha256', 'initial_weight_sha256'))
                    or not math.isclose(reg.coefficient, anchor_lambda, rel_tol=1e-6)):
                raise ValueError('Saved external reference no longer reproduces the completed anchor inputs')
        cfg.pop('tv_comparison', None)
        states[scene] = dict(source_suite=str(source), template=cfg, fork=fork, reference=ref,
                             expected_setup=reg.evidence)
    if previous:
        # Preserve every old pin, including artifacts already bound before this extension.
        for current, old, label in ((sources, previous['source_sha256'], 'source'),
                                    (external, previous['external_sha256'], 'external')):
            if any(k in current and current[k] != v for k, v in old.items()):
                raise ValueError('Cannot replace existing innovation '+label+' pins')
            current.update(old)
    manifest = dict(kind='v2_awtv_innovation_v1', created=previous['created'] if previous else utc_now(), steps=15000, seed=2027,
        repeats=1, uses_medgemma=False, scenes=list(states), source_sha256=sources,
        datasets=list(datasets.values()), external_sha256=external,
        acquisition_protocol=original['acquisition_protocol'], controls=controls, states=states,
        anchor_coefficient=anchor_lambda, experiments=[],
        base_operator_sha256=hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest(),
        operator_sha256=hashlib.sha256(_innovation_operator_source().encode()).hexdigest(),
        selection='Abdomen mechanisms are exploratory. eta=.03/delta=.03 and abdomen lambda are locked before viewing the four new transfer outcomes.',
        cost_scope='Include saved W_fixed reference and W_growth prefix costs; existing C3/T4 outcomes do not make transfer scenes wholly unseen.')
    # Validate all existing sources before creating the new suite.
    (suite/'configs').mkdir(parents=True, exist_ok=True)
    existing = {e['id']: e for e in previous['experiments']} if previous else {}
    for spec in _innovation_specs():
        scene, name = spec['scene'], spec['condition']
        if scene not in states:
            continue
        if f'{scene}_v6_{name}' in existing:
            manifest['experiments'].append(existing[f'{scene}_v6_{name}'])
            continue
        state = states[scene]
        locked = (anchor_lambda if name in ('I_external_dynamic', 'I_shifted', 'I_locked') else
                  state['expected_setup']['coefficient'] if name == 'I_calibrated' else None)
        cfg = dict(state['template'], tv_comparison=spec['settings'])
        path = suite/'configs'/f'{scene}_v6_{name}_s2027.yaml'
        config_text = yaml.safe_dump(cfg, sort_keys=False)
        if path.exists() and path.read_text(encoding='utf-8') != config_text:
            raise ValueError('Refuse to overwrite an existing innovation config: '+str(path))
        if not path.exists():
            path.write_text(config_text, encoding='utf-8')
        exp = dict(spec, id=f'{scene}_v6_{name}', views=6, seed=2027, repeat=1, expected_steps=15000,
            config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path),
            locked_lambda=locked, **state['fork'], **state['reference'])
        # An exactly equal transferred lambda is the same objective, not another experiment.
        if name == 'I_locked' and locked == state['expected_setup']['coefficient']:
            exp['alias_of'] = f'{scene}_v6_I_calibrated'
        manifest['experiments'].append(exp)
    # A new input snapshot + atomic manifest commit keep the old suite valid if an
    # extension is interrupted. Completed configs, logs and snapshots stay untouched.
    inputs_name = 'prepared_inputs_'+'_'.join(prepared)+'.json' if previous else 'prepared_inputs.json'
    arch.dump_json(suite/inputs_name, dict(states=states, anchor_coefficient=anchor_lambda))
    manifest['prepared_inputs_file'] = inputs_name
    manifest['prepared_inputs_sha256'] = arch.digest(suite/inputs_name)
    if not previous:
        (suite/'operator_source.txt').write_bytes(_innovation_operator_source().encode())
    arch.dump_json(suite/'manifest.pending.json', manifest)
    os.replace(suite/'manifest.pending.json', suite/'manifest.json')
    pending = [s for s in INNOVATION_SCENES if s not in prepared]
    print('Prepared scenes: '+', '.join(prepared)+'; pending sources: '+str(pending)+
          '. Completed controls reused; equal-lambda aliases skipped.', flush=True)
    return suite, verify_innovation_ablation(suite)


def verify_innovation_ablation(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    scenes = manifest.get('scenes', [])
    if (manifest.get('kind') != 'v2_awtv_innovation_v1' or 'abdomen' not in scenes
            or scenes != [s for s in INNOVATION_SCENES if s in scenes]
            or set(manifest.get('states', {})) != set(scenes)):
        raise ValueError('Expected a prepared subset of the five-scene innovation study; pelvis is excluded')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('Innovation source changed: '+path)
    inputs_name = manifest.get('prepared_inputs_file', 'prepared_inputs.json')
    if inputs_name != Path(inputs_name).name or not inputs_name.startswith('prepared_inputs') or not inputs_name.endswith('.json'):
        raise ValueError('Invalid prepared inputs snapshot path')
    if (hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest() != manifest['base_operator_sha256']
            or hashlib.sha256(_innovation_operator_source().encode()).hexdigest() != manifest['operator_sha256']
            or arch.digest(suite/'operator_source.txt') != manifest['operator_sha256']
            or arch.digest(suite/inputs_name) != manifest['prepared_inputs_sha256']):
        raise ValueError('Innovation operator or prepared inputs changed')
    inputs = json.loads((suite/inputs_name).read_text(encoding='utf-8'))
    if inputs != dict(states=manifest['states'], anchor_coefficient=manifest['anchor_coefficient']):
        raise ValueError('Innovation source state changed')
    specs = [s for s in _innovation_specs() if s['scene'] in scenes]
    if len(manifest['experiments']) != len(specs):
        raise ValueError('Innovation catalog changed')
    for exp, spec in zip(manifest['experiments'], specs):
        state, name = manifest['states'][spec['scene']], spec['condition']
        locked = (manifest['anchor_coefficient'] if name in ('I_external_dynamic', 'I_shifted', 'I_locked') else
                  state['expected_setup']['coefficient'] if name == 'I_calibrated' else None)
        alias = f'{spec["scene"]}_v6_I_calibrated' if name == 'I_locked' and locked == state['expected_setup']['coefficient'] else None
        if (any(exp.get(k) != v for k, v in dict(spec, **state['fork'], **state['reference']).items())
                or exp.get('locked_lambda') != locked or exp.get('alias_of') != alias
                or exp.get('seed') != 2027 or exp.get('repeat') != 1 or exp.get('expected_steps') != 15000
                or capacity.read_config(suite, exp) != dict(state['template'], tv_comparison=spec['settings'])):
            raise ValueError('Innovation settings/fork/coefficient changed: '+exp['id'])
    return manifest


def _innovation_worker(argv):
    import random
    import time
    parser = argparse.ArgumentParser()
    for flag in ('innovation-suite', 'entry', 'config'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.innovation_suite.resolve()
    manifest = verify_innovation_ablation(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if exp.get('alias_of') or args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Only new branches may run in the pinned trainer')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)
    state = manifest['states'][exp['scene']]
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()))
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)
    def setup(cfg, opts, resume, start):
        runtime, declared = copy.deepcopy(cfg), capacity.read_config(suite, exp)
        # The pinned trainer converts img_size to a tuple and records the verified fork.
        recorded_fork = runtime.pop('fork_checkpoint_sha256', exp['resume_sha256'])
        for value in (runtime, declared):
            if isinstance(value.get('img_size'), tuple):
                value['img_size'] = list(value['img_size'])
        if (resume is None or start != 5000 or opts.fork_step != 5000
                or Path(opts.resume).resolve() != Path(exp['resume_checkpoint']).resolve()
                or opts.resume_sha256 != exp['resume_sha256'] or recorded_fork != exp['resume_sha256']
                or runtime != declared
                or Path(opts.frozen_volume_prior).resolve() != Path(exp['frozen_volume_prior']).resolve()
                or opts.frozen_volume_prior_sha256 != exp['frozen_volume_prior_sha256']):
            raise ValueError('Innovation worker checkpoint/config/reference mismatch')
        guard = FrozenVolumeRegularizer(exp['frozen_volume_prior'], exp['frozen_volume_prior_sha256'],
            exp['prior_reference_checkpoint_sha256'], 300000, 'structure', 5000, 200)
        if (guard.evidence.get('component_variant') != 'gradient_edge'
                or guard.evidence.get('projection_loss_normalization') != 'voxel'
                or guard.evidence.get('acquisition_protocol') != manifest['acquisition_protocol']):
            raise ValueError('Expected the scene-specific saved voxel-calibrated v2 reference')
        bundle = torch.load(exp['frozen_volume_prior'], map_location='cpu', weights_only=True)
        reference = bundle['features']['normalized_reference'].clone()
        if exp['settings']['reference'] == 'fbp':
            norm = bundle['metadata']['normalization']
            reference = (namespace['fbp_recon'][0, ..., 0].detach().cpu()-norm['lower'])/norm['scale']
        reg = InnovationTV(bundle, exp['settings'], reference, log, exp['shifted'], exp['locked_lambda'])
        expected = state['expected_setup']
        keys = ['normalization', 'calibration_reference_sha256']
        if exp['settings']['reference'] == 'external':
            keys += ['reference_sha256']
            if reg.evidence['aligned_weight_sha256'] != expected['initial_weight_sha256']:
                raise ValueError('External initial weights differ from the prepared common map')
        if any(reg.evidence[k] != expected[k] for k in keys):
            raise ValueError('Worker reference/calibration differs from prepared inputs')
        snapshot = Path(namespace['train_log_path']).parent/'innovation_initial.pt'
        torch.save(dict(reference=reference, weights=[w.cpu() for w in reg.weights],
                        normalization=reg.normalization, coefficient=reg.coefficient), snapshot)
        reg.evidence.update(operator_sha256=manifest['operator_sha256'],
            prior_sha256=exp['frozen_volume_prior_sha256'], checkpoint_sha256=exp['resume_sha256'],
            initial_artifact=snapshot.name, initial_artifact_sha256=arch.digest(snapshot))
        return reg
    namespace['_comparison_setup'] = setup
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    started = time.perf_counter()
    try:
        exec(compile(_instrument_tv_comparison(args.entry.read_text(encoding='utf-8')),
                     str(args.entry), 'exec'), namespace)
        log(dict(event='tv_comparison_cost', seconds=time.perf_counter()-started,
                 scope='branch_only_shared_prefix_and_auxiliary_reference_excluded'))
    finally:
        sys.argv = previous


def _innovation_row(suite, manifest, exp):
    if exp.get('alias_of'):
        original, = [e for e in manifest['experiments'] if e['id'] == exp['alias_of']]
        row = _innovation_row(suite, manifest, original)
        return dict(row, condition=exp['condition'], id=exp['id'], alias_of=exp['alias_of'])
    view = dict(manifest, reference=manifest['states'][exp['scene']]['reference'])
    row = _tv_comparison_row(suite, view, exp)
    if row['status'] == 'complete':
        import math
        import torch
        from med_guidance.regional_allocation import volume_digest
        setup = row['setup']
        snapshot = Path(row['directory'])/setup.get('initial_artifact', 'missing')
        valid = snapshot.is_file() and arch.digest(snapshot) == setup.get('initial_artifact_sha256')
        expected = manifest['states'][exp['scene']]['expected_setup']
        valid = valid and all(setup.get(k) == expected[k] for k in ('normalization', 'calibration_reference_sha256'))
        if exp['settings']['reference'] == 'external':
            valid = (valid and setup.get('reference_sha256') == expected['reference_sha256']
                     and setup.get('aligned_weight_sha256') == expected['initial_weight_sha256'])
        if exp['locked_lambda'] is not None:
            valid = valid and setup.get('coefficient') == exp['locked_lambda']
        if exp['settings']['coefficient'] == 'matched':
            fraction = setup.get('actual_reference_gradient_fraction')
            valid = valid and arch.finite(fraction) and math.isclose(fraction, .03, rel_tol=1e-6)
        if valid:
            saved = torch.load(snapshot, map_location='cpu', weights_only=True)
            valid = (volume_digest(saved['reference']) == setup.get('reference_sha256')
                     and [volume_digest(w) for w in saved['weights']] == setup.get('initial_weight_sha256')
                     and saved['coefficient'] == setup.get('coefficient')
                     and saved['normalization'] == setup.get('normalization'))
            shifts = [n//2 for n in saved['reference'].shape] if exp['shifted'] else [0, 0, 0]
            valid = valid and setup.get('weight_shift_zyx') == shifts
            if exp['shifted']:
                aligned = [torch.roll(w, [-n for n in shifts], (0, 1, 2)) for w in saved['weights']]
                valid = valid and [volume_digest(w) for w in aligned] == setup.get('aligned_weight_sha256')
        if not valid:
            row.setdefault('audit_errors', []).append('innovation_initial_artifact_or_lambda_mismatch')
            row['status'] = 'invalid'
    return row


def report_innovation_ablation(suite):
    import math
    manifest = verify_innovation_ablation(suite)
    rows = [_innovation_control_row(p) for p in manifest['controls']]
    rows += [_innovation_row(suite, manifest, exp) for exp in manifest['experiments']]
    indexed = {(r['scene'], r['condition']): r for r in rows}
    contrasts = []
    pairs = [('abdomen', 'AW_frozen_external_003', parent, factor) for parent, factor in (
        ('I_fbp', 'reference'), ('I_external_dynamic', 'freeze'), ('I_shifted', 'spatial_alignment'),
        ('AW_frozen_self_003', 'reference'), ('U_uniform_iso_0', 'spatial_weighting'),
        ('C3_growth_full', 'regularization_package'), ('T4_growth_edge', 'regularizer_recipe'),
        ('AW_dynamic_002', 'recipe_comparison'))]
    pairs += [(scene, 'I_calibrated', parent, factor) for scene in manifest['scenes'][1:]
              for parent, factor in (('I_locked', 'calibration_transfer'), ('C3_growth_full', 'regularization_package'),
                                     ('T4_growth_edge', 'regularizer_recipe'))]
    for scene, child, parent, factor in pairs:
        a, b = indexed[scene, child], indexed[scene, parent]
        if a['status'] != 'complete' or b['status'] != 'complete':
            continue
        c = _timing_contrast(a, b, 5001)
        sa, sb = a.get('setup', {}), b.get('setup', {})
        checks = dict(exact_shared_checkpoint=c['exact_shared_checkpoint'])
        if factor not in ('regularization_package', 'regularizer_recipe'):
            for key in ('normalization', 'prior_sha256', 'calibration_reference_sha256'):
                checks[key] = sa.get(key) is not None and sa.get(key) == sb.get(key)
        if factor in ('freeze', 'calibration_transfer'):
            for key in ('reference_sha256', 'initial_weight_sha256'):
                checks[key] = sa.get(key) is not None and sa.get(key) == sb.get(key)
        if factor in ('freeze', 'spatial_alignment'):
            checks['same_coefficient'] = sa.get('coefficient') is not None and sa.get('coefficient') == sb.get('coefficient')
        if factor == 'spatial_alignment':
            checks['same_unshifted_weights'] = sa.get('initial_weight_sha256') == sb.get('aligned_weight_sha256')
        if factor == 'calibration_transfer':
            checks['locked_abdomen_lambda'] = sb.get('coefficient') == manifest['anchor_coefficient']
            checks['matched_eta'] = math.isclose(sa.get('actual_reference_gradient_fraction', -1), .03, rel_tol=1e-6)
        c.update(scene=scene, label=child+' - '+parent, factor=factor,
                 required_pair_checks=checks, failed_pair_checks=[k for k, v in checks.items() if not v],
                 paired_inputs_valid=all(checks.values()),
                 effect_scope='One factor' if factor in ('reference', 'freeze', 'spatial_alignment', 'calibration_transfer') else 'Bundled recipe comparison')
        contrasts.append(c)
    transfer_pairs = [c for c in contrasts if c['factor'] == 'calibration_transfer']
    complete_transfer = len(transfer_pairs) == 4 and all(c['paired_inputs_valid'] for c in transfer_pairs)
    aggregate = dict(complete=complete_transfer, scenes_required=list(INNOVATION_SCENES[1:]))
    for key in ('final', 'late_mean'):
        aggregate['mean_delta_'+key] = ({metric: sum(c['delta_'+key][metric] for c in transfer_pairs)/4
                                       for metric in arch.METRICS} if complete_transfer else None)
    pending_sources = [s for s in INNOVATION_SCENES if s not in manifest['scenes']]
    prepared_complete = all(r['status'] == 'complete' for r in rows)
    report = dict(protocol=manifest['kind'], runs=rows, contrasts=contrasts, calibration_transfer=aggregate,
        prepared_scenes=manifest['scenes'], pending_source_scenes=pending_sources,
        prepared_complete=prepared_complete, all_complete=prepared_complete and not pending_sources,
        selection=manifest['selection'],
        primary='Step 15000 and all 11 evaluations at 14000..15000; one run per condition',
        limits='Transfer holds weights, normalization and calibration reference within each case fixed. '
               'This tests only lambda selection, not removal of auxiliary-reference cost or the G capacity recipe.',
        cost_scope=manifest['cost_scope'])
    arch.dump_json(suite/'innovation_report.json', report)
    _write_timing_summary(suite/'innovation_summary.csv',
                          [dict(r, condition=r['scene']+'/'+r['condition']) for r in rows])
    for c in contrasts:
        print(c['scene']+'/'+c['label']+': final delta='+str(c['delta_final'])+
              '; paired inputs valid='+str(c['paired_inputs_valid'])+'; failed='+str(c['failed_pair_checks']), flush=True)
    print('Calibration transfer aggregate: '+str(aggregate), flush=True)
    print('Prepared scenes complete: '+str(prepared_complete)+'; pending sources: '+str(pending_sources)+
          '; full study complete: '+str(report['all_complete']), flush=True)
    return report


def run_innovation_ablation(args):
    from unittest.mock import patch
    root = args.suite.expanduser().resolve()
    if args.innovation_report:
        if args.innovation_scenes or args.transfer_suites:
            raise ValueError('--innovation-scenes/--transfer-suites require --innovation-ablation; report audits all prepared scenes')
        return report_innovation_ablation(root/'innovation_ablation_v1')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Worker/thread counts must be positive')
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        selected = set(args.innovation_scenes or INNOVATION_SCENES)
        suite, manifest = prepare_innovation_ablation(root, args.transfer_suites, selected)
        with _consensus_exclusive(suite/'active_run.lock'):
            experiments = [e for e in manifest['experiments'] if e['scene'] in selected]
            check_attempts(suite, dict(manifest, experiments=experiments), args.retry_failed)
            training = training_args(args, suite, arch.resolve_gpus(args))
            training.dry_run = args.dry_run
            training.ids = [e['id'] for e in experiments if not e.get('alias_of')]
            original_command = arch.training_command
            def command(a, s, exp, attempt, gpu):
                entry, cmd = original_command(a, s, exp, attempt, gpu)
                return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                    '--innovation-worker', '--innovation-suite', str(s), *cmd[2:]]
            with patch.object(arch, 'training_command', command):
                arch.run(training)
            if args.dry_run:
                return manifest
            report = report_innovation_ablation(suite)
            invalid = [r['scene']+'/'+r['condition'] for r in report['runs']
                       if r['scene'] in selected and r['status'] != 'complete']
            if invalid:
                raise ValueError('Selected innovation conditions incomplete/invalid: '+', '.join(invalid))
            return report


def _module_config(native, regularizer):
    cfg = copy.deepcopy(native)
    cfg['early_stop_patience'] = 0
    cfg['module_ablation'] = dict(protocol='v2_GR_module_v1', regularizer=regularizer)
    return cfg


def _instrument_module_trainer(source):
    source = source.lstrip('\ufeff')
    replacements = [
        ('    guidance_manager = None\n',
         '    frozen_regularizer = _module_setup(frozen_regularizer, config, opts, resume_payload, start_iteration)\n'
         '    guidance_manager = None\n'),
        ('    # BEGIN GROWTH_COMPARISON_HOOK\n    if growth_comparison is not None:\n'
         "        append_jsonl(train_log_path, dict(growth_comparison.evidence(), global_step=iteration+1))\n",
         '        _module_checkpoint(gaussians, config, iteration+1, checkpoint_directory)\n\n'
         '    # BEGIN GROWTH_COMPARISON_HOOK\n    if growth_comparison is not None:\n'
         "        append_jsonl(train_log_path, dict(growth_comparison.evidence(), global_step=iteration+1))\n")]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError('Native module trainer anchor missing or ambiguous')
        source = source.replace(old, new)
    return source


def _module_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in
                       (_module_config, _instrument_module_trainer, _module_worker))


def _module_control_row(pointer):
    source = Path(pointer['suite'])
    if pointer.get('kind') == 'innovation':
        manifest = verify_innovation_ablation(source)
        exp, = [e for e in manifest['experiments']
                if e['scene'] == pointer['scene'] and e['condition'] == pointer['condition']]
        return _innovation_row(source, manifest, exp)
    return _innovation_control_row(pointer)


def prepare_module_case(root, innovation, scene):
    """Two missing native cells complete the 2x2 G/R table; reuse G and GR."""
    import hashlib
    import yaml
    suite = root/'module_ablation_v1'/scene
    if suite.exists():
        return suite, verify_module_case(suite)
    state = copy.deepcopy(innovation['states'][scene])
    source = root/'baseline' if scene == 'abdomen' else Path(state['source_suite'])
    baseline = transfer.verify(source)
    native_exp = capacity.unique(baseline, 'C0_native')
    native = capacity.read_config(source, native_exp)
    if (native.get('data') != scene or native.get('num_proj') != 6
            or native.get('ablation_seed') != 2027 or native.get('max_iter') != 15000
            or native.get('acquisition_protocol') != 'unified_ct_v2'
            or native.get('low_reso_stage') != 5000 or native.get('transition_iters') != 1000
            or native.get('num_gaussian') != 50000 or native.get('max_gaussians') != 300000
            or native.get('tv_weight') != 0 or not native.get('do_density_control')
            or native.get('freeze_densify_after_low_res') is not False
            or native.get('growth_comparison_initialization') or native.get('fixed_gaussian_count')
            or native.get('med_guidance', {}).get('enabled') or native.get('stop_after_step')):
        raise ValueError('Expected the unchanged v2 native 50k/300k variable-density C0: '+scene)
    pointers = {name: dict(scene=scene, suite=str(source), condition=name)
                for name in ('C0_native', 'C3_growth_full', 'W_growth_full')}
    for pointer in pointers.values():
        if _module_control_row(pointer)['status'] != 'complete':
            raise ValueError('Existing native/G controls and growth prefix must be complete; no repeats')
    full_control = (dict(scene=scene, suite=str(root/'awtv_refinement_v1'), condition='AW_frozen_external_003')
                    if scene == 'abdomen' else dict(scene=scene, suite=str(root/'innovation_ablation_v1'),
                        condition='I_calibrated', kind='innovation'))
    coefficient = innovation['anchor_coefficient'] if scene == 'abdomen' else state['expected_setup']['coefficient']
    settings = dict(method='awtv', reference='external', update_interval=0,
                    eta=.03, parameter=.03, coefficient='matched')
    external = copy.deepcopy(innovation['external_sha256'])
    external[str(source/'manifest.json')] = arch.digest(source/'manifest.json')
    for pointer in (*pointers.values(), full_control):
        old = arch.read_manifest(Path(pointer['suite']))
        exp, = [e for e in old['experiments'] if e['condition'] == pointer['condition']
                and e.get('scene', pointer['scene']) == scene]
        path = Path(pointer['suite'])/exp['config']
        external[str(path)] = arch.digest(path)
        if pointer != full_control:
            path = Path(_module_control_row(pointer)['directory'])/'train_log.jsonl'
            external[str(path)] = arch.digest(path)
    manifest = dict(kind='v2_GR_module_v1', scene=scene, views=6, seed=2027, steps=15000,
        repeats=1, created=utc_now(), uses_medgemma=False, native_config=native,
        controls=pointers, full_control=full_control, state=state, settings=settings,
        coefficient=coefficient, acquisition_protocol=innovation['acquisition_protocol'],
        source_sha256=copy.deepcopy(innovation['source_sha256']), datasets=copy.deepcopy(innovation['datasets']),
        external_sha256=external, experiments=[],
        base_operator_sha256=innovation['base_operator_sha256'],
        innovation_operator_sha256=innovation['operator_sha256'],
        operator_sha256=hashlib.sha256(_module_operator_source().encode()).hexdigest(),
        factors=dict(G='Full-FBP initialization + boundary capacity top-up/freeze; bundled backbone',
                     R='Reconstruction-reference frozen AwTV, delta=.03, matched external eta=.03'),
        primary='Maximum evaluated PSNR within 0..15000; SSIM/MSE from that same checkpoint',
        selection='GT-oracle best-checkpoint analysis, one run per condition; not a deployable stopping rule',
        cost_scope='Include the existing W_fixed reference cost in R; count each shared prefix once')
    growth = capacity.read_config(source, capacity.unique(baseline, 'C3_growth_full'))
    manifest['G_config_differences'] = [k for k in sorted(set(native) | set(growth))
                                       if native.get(k) != growth.get(k) and k != 'early_stop_patience']
    (suite/'configs').mkdir(parents=True)
    for name, enabled in (('B0_native_15k', False), ('B1_native_R', True)):
        path = suite/'configs'/f'{scene}_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(_module_config(native, enabled), sort_keys=False), encoding='utf-8')
        exp = dict(id=f'{scene}_v6_{name}', condition=name, scene=scene, views=6, seed=2027,
            repeat=1, expected_steps=15000, regularizer=enabled, config=path.relative_to(suite).as_posix(),
            config_sha256=arch.digest(path))
        if enabled:
            exp.update(state['reference'])
        manifest['experiments'].append(exp)
    arch.dump_json(suite/'input_contract.json', {k: manifest[k] for k in
        ('native_config', 'controls', 'full_control', 'state', 'settings', 'coefficient')})
    manifest['input_contract_sha256'] = arch.digest(suite/'input_contract.json')
    (suite/'operator_source.txt').write_bytes(_module_operator_source().encode())
    arch.dump_json(suite/'manifest.json', manifest)
    return suite, verify_module_case(suite)


def verify_module_case(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'v2_GR_module_v1' or manifest.get('scene') not in INNOVATION_SCENES:
        raise ValueError('Expected v2 native-based G/R module study; pelvis is excluded')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('Module source changed: '+path)
    if (hashlib.sha256(_module_operator_source().encode()).hexdigest() != manifest['operator_sha256']
            or arch.digest(suite/'operator_source.txt') != manifest['operator_sha256']
            or hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest() != manifest['base_operator_sha256']
            or hashlib.sha256(_innovation_operator_source().encode()).hexdigest() != manifest['innovation_operator_sha256']
            or arch.digest(suite/'input_contract.json') != manifest['input_contract_sha256']):
        raise ValueError('Module operator or input contract changed')
    contract = _consensus_read_json(suite/'input_contract.json')
    if any(manifest[k] != v for k, v in contract.items()):
        raise ValueError('Module input contract mismatch')
    expected = [('B0_native_15k', False), ('B1_native_R', True)]
    if [(e['condition'], e['regularizer']) for e in manifest['experiments']] != expected:
        raise ValueError('Module catalog changed')
    for exp in manifest['experiments']:
        if capacity.read_config(suite, exp) != _module_config(manifest['native_config'], exp['regularizer']):
            raise ValueError('Native module config changed beyond the declared early-stop/R switches')
        if (exp['seed'], exp['repeat'], exp['expected_steps']) != (2027, 1, 15000):
            raise ValueError('Module budget changed')
        if exp['regularizer']:
            if any(exp.get(k) != v for k, v in manifest['state']['reference'].items()):
                raise ValueError('Module R reference changed')
            if exp.get('resume_checkpoint') and (exp.get('fork_step') != 5000
                    or manifest['external_sha256'].get(exp['resume_checkpoint']) != exp['resume_sha256']):
                raise ValueError('Module native fork changed')
        elif exp.get('resume_checkpoint') or exp.get('frozen_volume_prior'):
            raise ValueError('Budget-matched native baseline must run without G or R')
    return manifest


def _module_worker(argv):
    import random
    import time
    parser = argparse.ArgumentParser()
    for flag in ('module-suite', 'entry', 'config'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.module_suite.resolve()
    manifest = verify_module_case(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Module worker requires the pinned trainer')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from med_guidance.checkpoint import save_training_checkpoint, training_state
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)
    namespace = dict(__name__='__main__', __file__=str(args.entry.resolve()))
    def log(event):
        namespace['append_jsonl'](namespace['train_log_path'], event)
    def setup(regularizer, cfg, opts, resume, start):
        runtime, declared = copy.deepcopy(cfg), capacity.read_config(suite, exp)
        recorded = runtime.pop('fork_checkpoint_sha256', exp.get('resume_sha256'))
        for value in (runtime, declared):
            if isinstance(value.get('img_size'), tuple):
                value['img_size'] = list(value['img_size'])
        if runtime != declared or regularizer is not None:
            raise ValueError('Module native runtime/config mismatch')
        if exp['regularizer']:
            if (resume is None or start != 5000 or opts.fork_step != 5000
                    or Path(opts.resume).resolve() != Path(exp['resume_checkpoint']).resolve()
                    or opts.resume_sha256 != exp['resume_sha256'] or recorded != exp['resume_sha256']
                    or Path(opts.frozen_volume_prior).resolve() != Path(exp['frozen_volume_prior']).resolve()
                    or opts.frozen_volume_prior_sha256 != exp['frozen_volume_prior_sha256']):
                raise ValueError('R must fork from this budget-matched native run at step 5000')
        elif resume is not None or start != 0 or opts.resume or opts.frozen_volume_prior:
            raise ValueError('Native budget control unexpectedly resumed or received a prior')
        log(dict(event='module_setup', global_step=start, regularizer=exp['regularizer'],
                 operator_sha256=manifest['operator_sha256'], early_stop_patience=0, growth=False))
        if not exp['regularizer']:
            return None
        ref = manifest['state']['reference']
        guard = FrozenVolumeRegularizer(ref['frozen_volume_prior'], ref['frozen_volume_prior_sha256'],
            ref['prior_reference_checkpoint_sha256'], 300000, 'structure', 5000, 200)
        if (guard.evidence.get('acquisition_protocol') != manifest['acquisition_protocol']
                or guard.evidence.get('projection_loss_normalization') != 'voxel'):
            raise ValueError('Module R must use the existing v2 external calibration reference')
        bundle = torch.load(ref['frozen_volume_prior'], map_location='cpu', weights_only=True)
        reference = bundle['features']['normalized_reference'].clone()
        reg = InnovationTV(bundle, manifest['settings'], reference, log, locked_lambda=manifest['coefficient'])
        expected = manifest['state']['expected_setup']
        if any(reg.evidence[k] != expected[k] for k in
               ('reference_sha256', 'initial_weight_sha256', 'normalization', 'calibration_reference_sha256')):
            raise ValueError('Native R weights differ from the existing G+R inputs')
        snapshot = Path(namespace['train_log_path']).parent/'module_initial.pt'
        torch.save(dict(reference=reference, weights=reg.weights, normalization=reg.normalization,
                        coefficient=reg.coefficient), snapshot)
        log(dict(reg.evidence, global_step=start, operator_sha256=manifest['operator_sha256'],
                 prior_sha256=ref['frozen_volume_prior_sha256'], initial_artifact=snapshot.name,
                 initial_artifact_sha256=arch.digest(snapshot)))
        return reg
    def checkpoint(model, cfg, step, directory):
        if exp['regularizer'] or step != 5000:
            return
        path = Path(directory)/'module_native_5000.pth'
        save_training_checkpoint(path, model, step, cfg, None, training_state(namespace))
        log(dict(event='module_native_export', global_step=step, checkpoint_sha256=arch.digest(path)))
    namespace.update(_module_setup=setup, _module_checkpoint=checkpoint)
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    started = time.perf_counter()
    try:
        exec(compile(_instrument_module_trainer(args.entry.read_text(encoding='utf-8')), str(args.entry), 'exec'), namespace)
        log(dict(event='module_cost', seconds=time.perf_counter()-started,
                 scope='native_full_run' if not exp['regularizer'] else 'R_branch_excludes_shared_prefix_and_reference'))
    finally:
        sys.argv = previous


def _module_row(suite, manifest, exp):
    row = dict(exp, status='not_run', evaluations={})
    receipt = arch.latest_receipt(suite, exp)
    if receipt:
        row['status'] = receipt['status']
        if receipt.get('run_directory'):
            directory = suite/receipt['run_directory']
            row.update(arch.collect_run(directory, 15000))
            if receipt['status'] != 'complete' or receipt.get('exit_code') != 0:
                row['status'] = receipt['status']
            elif row['status'] == 'complete':
                row.update(transfer.v2.audit_run(directory, capacity.read_config(suite, exp),
                                               manifest['acquisition_protocol'], 15000))
                records = arch.read_jsonl(directory/'train_log.jsonl')
                errors = row.setdefault('audit_errors', [])
                setup = [r for r in records if r.get('event') == 'module_setup']
                if (len(setup) != 1 or setup[0].get('regularizer') != exp['regularizer']
                        or setup[0].get('global_step') != (5000 if exp['regularizer'] else 0)
                        or setup[0].get('operator_sha256') != manifest['operator_sha256']
                        or setup[0].get('early_stop_patience') != 0 or setup[0].get('growth') is not False):
                    errors.append('module_setup_mismatch')
                if exp['regularizer']:
                    forks = [r for r in records if r.get('event') == 'fork_state']
                    if len(forks) != 1 or forks[0].get('checkpoint_sha256') != exp.get('resume_sha256') or forks[0].get('global_step') != 5000:
                        errors.append('module_fork_mismatch')
                    row['fork_evidence'] = forks[0] if len(forks) == 1 else {}
                    evidence = [r for r in records if r.get('event') == 'tv_comparison_setup']
                    ev = evidence[0] if len(evidence) == 1 else {}
                    expected = manifest['state']['expected_setup']
                    if (ev.get('coefficient') != manifest['coefficient'] or ev.get('settings') != manifest['settings']
                            or ev.get('prior_sha256') != exp['frozen_volume_prior_sha256']
                            or any(ev.get(k) != expected[k] for k in ('reference_sha256', 'initial_weight_sha256',
                                'normalization', 'calibration_reference_sha256'))):
                        errors.append('module_R_inputs_mismatch')
                    artifact = directory/'module_initial.pt'
                    if not artifact.is_file() or arch.digest(artifact) != ev.get('initial_artifact_sha256'):
                        errors.append('module_initial_artifact_mismatch')
                    else:
                        import torch
                        from med_guidance.regional_allocation import volume_digest
                        arrays = torch.load(artifact, map_location='cpu', weights_only=True)
                        if (volume_digest(arrays['reference']) != ev.get('reference_sha256')
                                or [volume_digest(w) for w in arrays['weights']] != ev.get('initial_weight_sha256')
                                or arrays['normalization'] != ev.get('normalization')
                                or arrays['coefficient'] != ev.get('coefficient')):
                            errors.append('module_initial_arrays_mismatch')
                    steps = [r for r in records if r.get('event') == 'tv_comparison_step']
                    if ({r['global_step'] for r in steps} != {5001, *range(5100, 15001, 100)}
                            or any(r.get('coefficient') != manifest['coefficient'] or r.get('updates') != 0
                                or not arch.finite(r.get('tv_loss')) or r['tv_loss'] < 0
                                or r.get('own_ramp') != min(1., (r['global_step']-5000)/200)
                                or r.get('blend') != min(1., (r['global_step']-5000)/1000) for r in steps)
                            or not any(r.get('tv_loss', 0) > 0 for r in steps)):
                        errors.append('module_R_schedule_mismatch')
                    row['setup'] = ev
                else:
                    checkpoint = directory/'checkpoints/module_native_5000.pth'
                    exports = [r for r in records if r.get('event') == 'module_native_export']
                    if (len(exports) != 1 or exports[0].get('global_step') != 5000 or not checkpoint.is_file()
                            or arch.digest(checkpoint) != exports[0].get('checkpoint_sha256')):
                        errors.append('module_native_export_mismatch')
                    row['fork_evidence'] = exports[0] if len(exports) == 1 else {}
                if _timing_summary(row)['final'] is None or _timing_summary(row)['late_mean'] is None:
                    errors.append('module_final_or_late_window_incomplete')
                if errors:
                    row['status'] = 'invalid'
    return row


def _bind_module_fork(suite, manifest):
    native = capacity.unique(manifest, 'B0_native_15k')
    row = _module_row(suite, manifest, native)
    if row['status'] != 'complete':
        raise ValueError('Complete/audit the new native budget control before its R branch')
    checkpoint = Path(row['directory'])/'checkpoints/module_native_5000.pth'
    import torch
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    saved_config = copy.deepcopy(payload.get('config', {}))
    if isinstance(saved_config.get('img_size'), tuple):
        saved_config['img_size'] = list(saved_config['img_size'])
    if (payload.get('iteration') != 5000 or not payload.get('rng_state') or 'model_args' not in payload
            or payload.get('acquisition_protocol') != manifest['acquisition_protocol']
            or saved_config != _module_config(manifest['native_config'], False)):
        raise ValueError('Native fork lacks the expected complete model/optimizer/RNG/protocol state')
    exp = capacity.unique(manifest, 'B1_native_R')
    fork = dict(resume_checkpoint=str(checkpoint), resume_sha256=arch.digest(checkpoint), fork_step=5000)
    if exp.get('resume_checkpoint'):
        if any(exp.get(k) != v for k, v in fork.items()):
            raise ValueError('Refuse replacement of the already bound native fork')
        return manifest
    exp.update(fork)
    manifest['external_sha256'][str(checkpoint)] = fork['resume_sha256']
    log = Path(row['directory'])/'train_log.jsonl'
    manifest['external_sha256'][str(log)] = arch.digest(log)
    arch.dump_json(suite/'manifest.pending.json', manifest)
    os.replace(suite/'manifest.pending.json', suite/'manifest.json')
    return verify_module_case(suite)


def _module_best(row, prefix=None):
    row = copy.deepcopy(row)
    if not row.get('evaluations') and row['status'] != 'complete':
        prefix = None
    values = dict(prefix.get('evaluations', {})) if prefix else {}
    if prefix:
        values = {k: v for k, v in values.items() if int(k) <= 5000}
    values.update(row.get('evaluations', {}))
    row['evaluations'] = {k: v for k, v in values.items() if 0 <= int(k) <= 15000}
    valid = [(int(step), v) for step, v in row['evaluations'].items()
             if all(arch.finite(v.get(k)) for k in arch.METRICS)]
    best = max(valid, key=lambda item: (item[1][arch.METRICS[0]], -item[0])) if valid else None
    row['paper_best'] = dict(step=best[0], **{k: best[1][k] for k in arch.METRICS}) if best else None
    row['summary'] = _timing_summary(row)
    return row


def report_module_case(suite):
    manifest = verify_module_case(suite)
    native = _module_row(suite, manifest, capacity.unique(manifest, 'B0_native_15k'))
    regularized = _module_row(suite, manifest, capacity.unique(manifest, 'B1_native_R'))
    prefix = _module_control_row(manifest['controls']['W_growth_full'])
    if prefix['status'] != 'complete' or '5000' not in prefix.get('evaluations', {}):
        raise ValueError('Full-budget best metrics require the existing G prefix evaluations through step 5000')
    growth = _module_control_row(manifest['controls']['C3_growth_full'])
    full_row = _module_control_row(manifest['full_control'])
    rows = [_module_best(native), _module_best(growth, prefix),
            _module_best(regularized, native), _module_best(full_row, prefix)]
    for row, label, g, r in zip(rows, ('B', 'B+G', 'B+R', 'B+G+R'), (False, True, False, True), (False, False, True, True)):
        row.update(module_label=label, G=g, R=r)
    # No best-only result is treated as complete without the full 15000-step budget.
    for row in rows:
        if row['status'] == 'complete' and (row['summary']['final'] is None or row['summary']['late_mean'] is None):
            row['status'] = 'invalid'
    ready = all(row['status'] == 'complete' and row['paper_best'] for row in rows)
    pairs = []
    for child, parent, factor in ((1, 0, 'G'), (2, 0, 'R'), (3, 1, 'R'), (3, 2, 'G'), (3, 0, 'G+R')):
        a, b = rows[child], rows[parent]
        if a['status'] != 'complete' or b['status'] != 'complete' or not a['paper_best'] or not b['paper_best']:
            continue
        left_fork, right_fork = a.get('fork_evidence', {}), b.get('fork_evidence', {})
        exact = bool(left_fork.get('checkpoint_sha256') and
                     left_fork.get('checkpoint_sha256') == right_fork.get('checkpoint_sha256')
                     and left_fork.get('global_step') == right_fork.get('global_step') == 5000)
        pairs.append(dict(label=a['module_label']+' - '+b['module_label'], factor=factor,
            delta_best={k: a['paper_best'][k]-b['paper_best'][k] for k in arch.METRICS},
            delta_final={k: a['summary']['final'][k]-b['summary']['final'][k] for k in arch.METRICS},
            exact_prefix_pair=exact, paired_inputs_valid=exact if factor == 'R' else True,
            inference='Single run; G changes initialization and capacity as a package'))
    shared_R = None
    if rows[2]['status'] == rows[3]['status'] == 'complete':
        left, right = rows[2].get('setup', {}), rows[3].get('setup', {})
        shared_R = {k: left.get(k) is not None and left.get(k) == right.get(k) for k in
                    ('reference_sha256', 'initial_weight_sha256', 'normalization', 'calibration_reference_sha256', 'coefficient')}
    pairs_valid = len(pairs) == 5 and all(p['paired_inputs_valid'] for p in pairs)
    interaction = ({k: rows[3]['paper_best'][k]-rows[1]['paper_best'][k]
                      -rows[2]['paper_best'][k]+rows[0]['paper_best'][k] for k in arch.METRICS}
                   if ready and pairs_valid and shared_R and all(shared_R.values()) else None)
    historical = _module_best(_module_control_row(manifest['controls']['C0_native']))
    report = dict(protocol=manifest['kind'], scene=manifest['scene'], rows=rows, contrasts=pairs,
        historical_C0=historical, shared_R_checks=shared_R, best_metric_interaction=interaction,
        all_complete=bool(ready and pairs_valid and shared_R and all(shared_R.values())),
        primary=manifest['primary'], selection=manifest['selection'], cost_scope=manifest['cost_scope'],
        limits='Historical early-stopped C0 is separate. G is bundled. Best PSNR selects its SSIM/MSE checkpoint; '
               'interaction refers to best-achieved metrics, not a common training iterate or statistical significance.')
    # Keep mechanism probes as a separate supporting table on the same best-point
    # convention. They are not additional independent modules in the 2x2 table.
    report['mechanism_rows'] = []
    if manifest['scene'] == 'abdomen':
        root = suite.parent.parent
        for name, folder, kind in (
                ('AW_frozen_external_003', 'awtv_refinement_v1', None),
                ('U_uniform_iso_0', 'tv_comparison_v1', None),
                ('AW_frozen_self_003', 'awtv_refinement_v1', None),
                ('I_fbp', 'innovation_ablation_v1', 'innovation'),
                ('I_external_dynamic', 'innovation_ablation_v1', 'innovation'),
                ('I_shifted', 'innovation_ablation_v1', 'innovation')):
            pointer = dict(scene='abdomen', suite=str(root/folder), condition=name, kind=kind)
            row = _module_best(_module_control_row(pointer), prefix)
            full_row_best = rows[3]['paper_best']
            row['delta_best_to_full'] = ({k: full_row_best[k]-row['paper_best'][k] for k in arch.METRICS}
                if row['status'] == 'complete' and row['paper_best'] and full_row_best else None)
            report['mechanism_rows'].append(row)
    arch.dump_json(suite/'module_report.json', report)
    lines = ['| Method | G | R | Status | Best PSNR | SSIM at best PSNR | MSE at best PSNR | Step |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        best = row['paper_best'] or {}
        lines.append('| '+' | '.join(map(str, (row['module_label'], int(row['G']), int(row['R']), row['status'],
            *(best.get(k, '-') for k in arch.METRICS), best.get('step', '-'))))+' |')
    appendix = '\n\nHistorical early-stopped C0 (separate budget): '+str(historical['paper_best'])+'\n'
    if report['mechanism_rows']:
        appendix += '\n| Supporting R probe | Status | Best PSNR | SSIM at best PSNR | Step |\n|---|---|---:|---:|---:|\n'
        for row in report['mechanism_rows']:
            best = row['paper_best'] or {}
            appendix += '| '+' | '.join(map(str, (row['condition'], row['status'],
                best.get(arch.METRICS[0], '-'), best.get(arch.METRICS[1], '-'), best.get('step', '-'))))+' |\n'
    (suite/'module_table.md').write_text('\n'.join(lines)+appendix+'\n'+report['selection']+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print('Historical C0 (separate stopping budget): '+str(historical['paper_best']), flush=True)
    print('Best-metric G x R interaction: '+str(interaction)+'; shared R inputs: '+str(shared_R), flush=True)
    return report


FRESH_MODULE_DEFAULT = ROOT/'results/3dgr_module_sart_abdomen6_fresh_20261126'


def _fresh_module_templates(dataset):
    import yaml
    templates = {k: _full_method_config(v, 'abdomen', 6, dataset)
                 for k, v in _sart_full_method_templates().items()}
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    base.update(early_stop_patience=20, freeze_densify_after_low_res=False,
        num_gaussian=50000, max_gaussians=300000, max_iter=15000, low_reso_stage=5000, densify_until_iter=15000)
    native = transfer.v2.make_configs(base, seed=2027, save_images=True)['V0_3dgr']
    native = _full_method_config(native, 'abdomen', 6, dataset)
    templates['B0_native_15k'] = _module_config(native, False)
    templates['B1_native_R'] = _module_config(native, True)
    no_r = copy.deepcopy(templates['Full'])
    no_r.pop('tv_comparison')
    no_r['frozen_regularization_mode'] = 'none'
    templates['G_sart_no_R'] = no_r
    return native, templates


def _fresh_module_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (
        _fresh_module_templates, _fresh_module_view, _fresh_module_worker,
        _fresh_module_prefix_images, _fresh_module_no_r, _bind_fresh_module, _fresh_module_row))


def _fresh_module_fingerprints():
    import hashlib
    return {name: hashlib.sha256(globals()[name]().encode()).hexdigest() for name in (
        '_fresh_module_operator_source', '_module_operator_source', '_tv_comparison_operator_source',
        '_innovation_operator_source', '_full_method_operator_source', '_sart_full_method_operator_source')}


def prepare_fresh_module(suite, data_dir):
    import yaml
    import ct_protocol
    suite = Path(suite).expanduser().resolve()
    if (suite/'manifest.json').exists():
        manifest = verify_fresh_module(suite)
        if data_dir is not None and Path(manifest['dataset']) != Path(data_dir).expanduser().resolve()/'abdomen.npz':
            raise ValueError('Cannot change the dataset of this prepared fresh ablation')
        return suite, manifest
    if suite.exists() and any(p.name != 'active_fresh_module.lock' for p in suite.iterdir()):
        raise ValueError('Use a new empty --suite for the standalone ablation; old reuse manifests are unsupported')
    dataset = _full_method_dataset('abdomen', _sart_full_method_templates()['Full'], data_dir)
    native, templates = _fresh_module_templates(dataset)
    fingerprint = _fresh_module_fingerprints()
    manifest = dict(kind='v2_fresh_sart_GR_module_v1', created=utc_now(), scene='abdomen', views=6,
        seed=2027, repeats=1, steps=15000, fork_step=5000, gradient_fraction=.1,
        uses_medgemma=False, uses_consensus=False, fresh_all_conditions=True,
        dataset=str(dataset), dataset_sha256=arch.digest(dataset), native_config=native,
        acquisition_protocol=transfer.v2.protocol_record(), source_sha256=arch.source_hashes(),
        external_sha256={}, fingerprints=fingerprint, operator_sha256=fingerprint['_fresh_module_operator_source'],
        base_operator_sha256=fingerprint['_tv_comparison_operator_source'],
        cells=[], states={}, experiments=[])
    protocol = Path(ct_protocol.__file__).resolve().parent
    paths = [ROOT/'configs/abdomen_6.yaml', ROOT/'tools/v2_tv_common.py', ROOT/'tools/ablate_v2.py',
        ROOT/'tools/ablate_v2_capacity_tv.py', ROOT/'consensus_prior/prior.py', ROOT/'consensus_prior/comparison.py',
        *protocol.glob('*.py'), *protocol.glob('*.json')]
    manifest['external_sha256'] = {str(p): arch.digest(p) for p in paths}
    (suite/'configs').mkdir(parents=True, exist_ok=True)
    for name, cfg in templates.items():
        path = suite/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp = dict(id=f'abdomen_v6_{name}', condition=name, scene='abdomen', views=6,
            cell='abdomen_v6', seed=2027, repeat=1, expected_steps=5000 if name.startswith('W_') else 15000,
            config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
        if name == 'Full':
            exp.update(settings=_full_method_settings(), shifted=False, locked_lambda=None)
            manifest['cells'].append(dict(key='abdomen_v6', scene='abdomen', views=6,
                                          config=exp['config'], config_sha256=exp['config_sha256']))
        if name.startswith('B'):
            exp['regularizer'] = name == 'B1_native_R'
        manifest['experiments'].append(exp)
    _save_full_method(suite, manifest)
    return suite, verify_fresh_module(suite)


def verify_fresh_module(suite):
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'v2_fresh_sart_GR_module_v1' or not manifest.get('fresh_all_conditions')
            or manifest.get('fingerprints') != _fresh_module_fingerprints()
            or manifest['operator_sha256'] != manifest['fingerprints']['_fresh_module_operator_source']
            or manifest['acquisition_protocol'] != transfer.v2.protocol_record()):
        raise ValueError('Fresh module operator/protocol changed or this is a historical reuse suite')
    arch.verify_suite(suite, manifest)
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('Fresh module input changed: '+path)
    native, templates = _fresh_module_templates(manifest['dataset'])
    if (manifest['native_config'] != native or len(manifest['experiments']) != 6
            or set(e['condition'] for e in manifest['experiments']) != set(templates)
            or manifest['scene'] != 'abdomen' or manifest['views'] != 6 or manifest['seed'] != 2027
            or manifest['steps'] != 15000 or manifest['fork_step'] != 5000):
        raise ValueError('Fresh module catalog or native baseline changed')
    state = manifest['states'].get('abdomen_v6')
    for exp in manifest['experiments']:
        name = exp['condition']
        expected = copy.deepcopy(templates[name])
        if name == 'Full' and state:
            expected['shared_prior_checkpoint_sha256'] = state['reference']['prior_reference_checkpoint_sha256']
        if (capacity.read_config(suite, exp) != expected or exp.get('reused_directory') or exp.get('source')
                or exp.get('alias_of') or exp['scene'] != 'abdomen' or exp['views'] != 6
                or exp['seed'] != 2027 or exp['repeat'] != 1
                or exp['expected_steps'] != (5000 if name.startswith('W_') else 15000)):
            raise ValueError('Fresh module treatment differs from the local recipe: '+name)
        if name.startswith('B') and exp.get('regularizer') != (name == 'B1_native_R'):
            raise ValueError('Native R flag changed')
        if name == 'Full' and (exp.get('settings') != _full_method_settings() or exp.get('shifted') is not False):
            raise ValueError('Full R recipe changed')
        for field, digest_field in (('resume_checkpoint', 'resume_sha256'), ('frozen_volume_prior', 'frozen_volume_prior_sha256')):
            if exp.get(field):
                path = Path(exp[field]).resolve()
                if (suite.resolve() not in path.parents or manifest['external_sha256'].get(str(path)) != exp[digest_field]
                        or name in ('W_fixed', 'W_growth_full', 'B0_native_15k')):
                    raise ValueError('Only this fresh suite may supply its forks/reference')
        if exp.get('resume_checkpoint') and exp.get('fork_step') != 5000:
            raise ValueError('Fresh module fork must be at step 5000')
        if state and name == 'Full':
            if (any(exp.get(k) != v for group in ('fork', 'reference') for k, v in state[group].items())
                    or exp.get('locked_lambda') != state['expected_setup']['coefficient']):
                raise ValueError('Full method R/fork binding changed')
        if state and name == 'G_sart_no_R' and exp.get('resume_checkpoint'):
            if any(exp.get(k) != v for k, v in state['fork'].items()) or exp.get('frozen_volume_prior'):
                raise ValueError('G must share the GR prefix and have no R input')
        if state and name == 'B1_native_R' and exp.get('resume_checkpoint'):
            if any(exp.get(k) != v for k, v in state['reference'].items()):
                raise ValueError('Native R must share the GR reference')
    return manifest


def _fresh_module_view(manifest):
    view = dict(manifest, settings=_full_method_settings())
    state = manifest['states'].get('abdomen_v6')
    if state:
        view.update(state=state, coefficient=state['expected_setup']['coefficient'])
    return view


def _fresh_module_prefix_images(namespace):
    """Keep B's best pre-R image even if B improves again after the fork."""
    if namespace['iteration']+1 != 5000 or namespace['config']['module_ablation']['regularizer']:
        return
    directory = Path(namespace['output_directory'])
    shutil.copytree(directory/'images/best', directory/'prefix_outputs/images/best', dirs_exist_ok=True)


def _fresh_module_no_r(config, opts, resume, start):
    # The legacy growth loader requires a prior even in mode=none. This branch
    # instead validates its own exact boundary and installs no regularizer.
    if (resume is None or start != 5000 or opts.fork_step != 5000 or not opts.resume_sha256
            or arch.digest(opts.resume) != opts.resume_sha256 or opts.frozen_volume_prior
            or config.get('frozen_regularization_mode') != 'none' or config.get('tv_comparison')
            or config.get('growth_comparison_initialization') != 'full'
            or resume.get('iteration') != 5000):
        raise ValueError('No-R branch requires its own verified SART boundary and no prior')
    return None


def _fresh_module_worker(argv):
    from unittest.mock import patch
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--fresh-module-suite', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    suite = args.fresh_module_suite.resolve()
    manifest = verify_fresh_module(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if exp['condition'] in ('B1_native_R', 'G_sart_no_R', 'Full') and not exp.get('resume_checkpoint'):
        raise ValueError('Fresh branch is not yet bound to its own prefix/reference')
    if exp['condition'].startswith('B'):
        instrument = _instrument_module_trainer
        def images(source):
            source = _instrument_full_method_images(instrument(source))
            anchor = '        _module_checkpoint(gaussians, config, iteration+1, checkpoint_directory)\n'
            if source.count(anchor) != 1:
                raise ValueError('Native prefix snapshot anchor changed')
            return source.replace(anchor, anchor+
                '        from tools.run_v2_full_parallel import _fresh_module_prefix_images\n'
                '        _fresh_module_prefix_images(locals())\n')
        with patch(__name__+'.verify_module_case', return_value=_fresh_module_view(manifest)), patch(
                __name__+'._instrument_module_trainer', side_effect=images):
            return _module_worker(['--module-suite', str(suite), '--config', str(args.config), *rest])
    with patch(__name__+'.verify_full_method', return_value=dict(manifest, kind=SART_FULL_METHOD_KIND)):
        command = ['--innovation-suite', str(suite), '--config', str(args.config), *rest]
        if exp['condition'] != 'G_sart_no_R':
            return _sart_full_method_worker(command)
        instrument = _instrument_full_method_sart
        def no_r(source):
            source = instrument(source)
            anchor = '        frozen_regularizer = load_shared_regularizer(config, opts, resume_payload, start_iteration)\n'
            if source.count(anchor) != 1:
                raise ValueError('G-only regularizer anchor changed')
            return source.replace(anchor,
                '        from tools.run_v2_full_parallel import _fresh_module_no_r\n'
                '        frozen_regularizer = _fresh_module_no_r(config, opts, resume_payload, start_iteration)\n')
        with patch(__name__+'._instrument_full_method_sart', side_effect=no_r):
            return _sart_full_method_worker(command)


def _fresh_module_row(suite, manifest, exp):
    with _full_method_audit_compat():
        if exp['condition'].startswith('B'):
            return _module_row(suite, _fresh_module_view(manifest), exp)
        if exp['condition'] == 'Full':
            if 'abdomen_v6' not in manifest['states']:
                return dict(exp, status='not_run', evaluations={})
            return _innovation_row(suite, dict(manifest, states={'abdomen': manifest['states']['abdomen_v6']}), exp)
        row = capacity.load_row(suite, manifest, exp)
    if row['status'] == 'complete' and exp['condition'] == 'G_sart_no_R':
        records = arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
        forks = [r for r in records if r.get('event') == 'fork_state']
        if (len(forks) != 1 or forks[0].get('checkpoint_sha256') != exp['resume_sha256']
                or forks[0].get('global_step') != 5000
                or any(r.get('train/regularization_loss', 0) != 0 for r in records)):
            row['status'] = 'invalid'
            row.setdefault('audit_errors', []).append('G_fork_or_disabled_R_mismatch')
    return row


def _bind_fresh_module(suite, manifest):
    import torch
    from unittest.mock import patch
    # The existing reference calibration and SART-prefix checks run unchanged.
    with patch(__name__+'.verify_full_method', side_effect=verify_fresh_module):
        manifest = _bind_sart_full_method(suite, manifest)
    state = manifest['states'].get('abdomen_v6')
    if not state:
        return manifest
    growth = capacity.unique(manifest, 'G_sart_no_R')
    growth.update(state['fork'])
    native = _fresh_module_row(suite, manifest, capacity.unique(manifest, 'B0_native_15k'))
    branch = capacity.unique(manifest, 'B1_native_R')
    if native['status'] == 'complete' and not branch.get('resume_checkpoint'):
        checkpoint = Path(native['directory'])/'checkpoints/module_native_5000.pth'
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        config = copy.deepcopy(payload.get('config', {}))
        if isinstance(config.get('img_size'), tuple):
            config['img_size'] = list(config['img_size'])
        if (payload.get('iteration') != 5000 or not payload.get('rng_state') or 'model_args' not in payload
                or payload.get('acquisition_protocol') != manifest['acquisition_protocol']
                or config != _module_config(manifest['native_config'], False)):
            raise ValueError('Fresh native fork lacks its exact model/optimizer/RNG/config state')
        branch.update(state['reference'], resume_checkpoint=str(checkpoint), resume_sha256=arch.digest(checkpoint), fork_step=5000)
        for path in (checkpoint, Path(native['directory'])/'train_log.jsonl'):
            manifest['external_sha256'][str(path)] = arch.digest(path)
    _save_full_method(suite, manifest)
    return verify_fresh_module(suite)


def report_fresh_module(suite):
    manifest = verify_fresh_module(suite)
    raw = {e['condition']: _fresh_module_row(suite, manifest, e) for e in manifest['experiments']}
    prefix = raw['W_growth_full']
    rows = [_module_best(raw['B0_native_15k']), _module_best(raw['G_sart_no_R'], prefix),
            _module_best(raw['B1_native_R'], raw['B0_native_15k']), _module_best(raw['Full'], prefix)]
    for row, label, g, r in zip(rows, ('B', 'B+G_sart', 'B+R', 'B+G_sart+R'), (0, 1, 0, 1), (0, 0, 1, 1)):
        row.update(module_label=label, G=g, R=r)
        if row['status'] != 'complete':
            continue
        try:
            if row['paper_best'] is None or row['summary']['final'] is None:
                raise ValueError('Incomplete full-budget metrics')
            image_prefix = row
            if g:
                if prefix['status'] != 'complete':
                    raise ValueError('SART prefix incomplete')
                cfg = capacity.read_config(suite, capacity.unique(manifest, row['condition']))
                a = _audit_sart_initialization(prefix['directory'], cfg, False)
                b = _audit_sart_initialization(row['directory'], cfg, True)
                if any(a[k] != b[k] for k in ('volume_sha256', 'observed_sha256', 'fbp_sha256', 'settings')):
                    raise ValueError('Different SART initialization after fork')
                image_prefix = prefix
            elif r:
                image_prefix = dict(raw['B0_native_15k'], directory=str(Path(raw['B0_native_15k']['directory'])/'prefix_outputs'))
            row['images'] = _full_method_publish_images(suite, dict(key=row['module_label']), row, image_prefix)
        except (OSError, ValueError, KeyError) as exc:
            row.update(status='invalid', audit_errors=[str(exc)])
    keys = ('reference_sha256', 'initial_weight_sha256', 'normalization', 'calibration_reference_sha256', 'coefficient')
    ready_r = rows[2]['status'] == rows[3]['status'] == 'complete'
    shared = {k: rows[2].get('setup', {}).get(k) is not None and
              rows[2]['setup'][k] == rows[3].get('setup', {}).get(k) for k in keys} if ready_r else {}
    entries = {e['condition']: e for e in manifest['experiments']}
    native_sha = raw['B0_native_15k'].get('fork_evidence', {}).get('checkpoint_sha256')
    growth_sha = entries['G_sart_no_R'].get('resume_sha256')
    paired = dict(native=bool(native_sha and native_sha == raw['B1_native_R'].get('fork_evidence', {}).get('checkpoint_sha256')),
                  growth=bool(growth_sha and growth_sha == entries['Full'].get('resume_sha256')))
    contrasts = []
    for child, parent, factor in ((1, 0, 'G'), (2, 0, 'R'), (3, 1, 'R'), (3, 2, 'G'), (3, 0, 'G+R')):
        a, b = rows[child], rows[parent]
        if a['status'] == b['status'] == 'complete':
            contrasts.append(dict(label=a['module_label']+' - '+b['module_label'], factor=factor,
                delta_best={k: a['paper_best'][k]-b['paper_best'][k] for k in arch.METRICS},
                exact_prefix_pair=paired['native' if child == 2 else 'growth'] if factor == 'R' else False))
    complete = all(r['status'] == 'complete' for r in rows) and bool(shared) and all(shared.values()) and all(paired.values())
    report = dict(protocol=manifest['kind'], rows=rows, contrasts=contrasts, shared_R_checks=shared,
        shared_prefix_checks=paired,
        all_complete=complete, stage_status={k: r['status'] for k, r in raw.items()},
        primary='Best PSNR over 0..15000 including the own shared prefix; SSIM/MSE/images at that same step.',
        limits='One abdomen/6 seed, GT-oracle selection. G bundles SART-TV initialization and capacity scheduling.',
        cost_scope='All new: one 5000-step auxiliary reference, native B 15000, SART prefix 5000, three 10000-step branches.')
    lines = ['| Method | G | R | Status | Best PSNR | SSIM at best PSNR | MSE at best PSNR | Step |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        best = row.get('paper_best') or {}
        lines.append('| '+' | '.join(map(str, (row['module_label'], row['G'], row['R'], row['status'],
            *(best.get(k, '-') for k in arch.METRICS), best.get('step', '-'))))+' |')
    arch.dump_json(suite/'module_report.json', report)
    (suite/'module_table.md').write_text('\n'.join(lines)+'\n\n'+report['primary']+'\n'+report['limits']+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return report


def run_fresh_module(args):
    from unittest.mock import patch
    if args.gr_pair_suite or args.transfer_suites or (args.innovation_scenes and args.innovation_scenes != ['abdomen']):
        raise ValueError('Fresh abdomen/6 module study does not consume historical suites or transfer scenes')
    suite = args.suite.expanduser().resolve()
    if args.module_report:
        return report_fresh_module(suite)
    suite.mkdir(parents=True, exist_ok=True)
    with _consensus_exclusive(suite/'active_fresh_module.lock'):
        suite, manifest = prepare_fresh_module(suite, args.data_dir)
        check_attempts(suite, manifest, args.retry_failed)
        training = training_args(args, suite, arch.resolve_gpus(args))
        training.dry_run = args.dry_run
        original = arch.training_command
        def command(a, s, exp, attempt, gpu):
            _, cmd = original(a, s, exp, attempt, gpu)
            return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                '--fresh-module-worker', '--fresh-module-suite', str(s), *cmd[2:]]
        with patch.object(arch, 'training_command', command):
            training.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in ('W_fixed', 'W_growth_full', 'B0_native_15k')]
            arch.run(training)
            manifest = _bind_fresh_module(suite, manifest)
            branches = [e for e in manifest['experiments'] if e['condition'] in ('G_sart_no_R', 'B1_native_R', 'Full')]
            training.ids = [e['id'] for e in branches if e.get('resume_checkpoint')]
            if training.ids:
                arch.run(training)
        if args.dry_run:
            print('Fresh abdomen/6: B, B+G_sart, B+R, B+G_sart+R; 15000 steps each. '
                  'New fixed-300k reference and own 5000-step forks; no historical files. '
                  'Dependent branches start only after their prerequisites pass audit.', flush=True)
        report = report_fresh_module(suite)
        if not args.dry_run and not report['all_complete']:
            raise ValueError('Fresh module runs/images incomplete; inspect '+str(suite/'module_report.json'))
        return report


def _sart_module_inputs(root, pair):
    """Read completed controls only; never resume or rewrite a historical suite."""
    import yaml
    from consensus_prior import comparison as c
    pair = Path(pair).resolve()
    saved = _consensus_read_json(pair/'gr_manifest.json')
    if (saved.get('kind') != 'abdomen6_gr_initialization_v1'
            or set(saved['runs']) != {'fbp', 'sart_tv'} or saved.get('main_steps') != 15000):
        raise ValueError('Need the completed abdomen/6 FBP versus SART-TV G+R pair')
    changes = []
    for name, expected in saved['pins'].items():
        path = Path(name).resolve()
        actual = arch.digest(path)
        if actual != expected:
            # This large entry gained orchestration after the pair completed.
            # Its scientific R operators are verified against the source suite
            # below. All separate trainer/model/solver/data/config pins stay strict.
            if path != Path(__file__).resolve():
                raise ValueError('Completed G+R input changed: '+str(path))
            changes.append(dict(path=str(path), recorded_sha256=expected, current_sha256=actual))
    source, original, exp, cfg, source_row = c._gr_source(saved['source_suite'])
    if arch.digest(source/'manifest.json') != saved['source_manifest_sha256']:
        raise ValueError('Completed G+R source manifest changed')
    binding = saved['binding']
    keys = ('reference_sha256', 'initial_weight_sha256', 'normalization',
            'calibration_reference_sha256', 'coefficient')
    if (any(binding[k] != source_row['setup'][k] for k in keys)
            or binding['settings'] != _full_method_settings()
            or binding['dataset_sha256'] != arch.digest((ROOT/cfg['img_path']).resolve())
            or binding['acquisition_protocol'] != transfer.v2.protocol_record()
            or arch.digest(pair/'shared_r.pt') != binding['artifact_sha256']):
        raise ValueError('Completed G+R shared R or dataset differs from its audited source')
    module = root/'module_ablation_v1/abdomen'
    with c._gr_saved_reference_audit():
        manifest = verify_module_case(module)
        native = _module_row(module, manifest, capacity.unique(manifest, 'B0_native_15k'))
        regularized = _module_row(module, manifest, capacity.unique(manifest, 'B1_native_R'))
    if (any(not row.get('evaluations') for row in (native, regularized))
            or any(_timing_summary(row)['final'] is None for row in (native, regularized))):
        raise ValueError('Completed native controls lack full-budget evaluation histories')
    if (native['status'] != 'complete' or regularized['status'] != 'complete'
            or manifest['scene'] != 'abdomen' or manifest['views'] != 6
            or manifest['seed'] != 2027 or manifest['steps'] != 15000
            or any(regularized.get('setup', {}).get(k) != binding[k] for k in keys)
            or arch.digest((ROOT/manifest['native_config']['img_path']).resolve()) != binding['dataset_sha256']):
        raise ValueError('Need completed, budget-matched native B/B+R with the same dataset and exact R inputs')
    pins = c._gr_sources()
    for name in saved['pins']:
        pins[name] = arch.digest(name)
    paths = [pair/'gr_manifest.json', pair/'shared_r.pt', source/'manifest.json',
             module/'manifest.json', module/'input_contract.json']
    controls = {}
    for method, spec in saved['runs'].items():
        receipt_path = Path(spec['output'])/'receipt.json'
        receipt = _consensus_read_json(receipt_path)
        if receipt.get('status') != 'complete':
            raise ValueError('G+R control must already be complete: '+method)
        directory = Path(receipt['run_directory'])
        run = c._gr_completed_run(saved, method, directory)
        records = arch.read_jsonl(directory/'train_log.jsonl')
        controls['GR_'+method] = _module_best(dict(condition='GR_'+method, status='complete',
            directory=str(directory), evaluations={str(r['global_step']): r for r in records if r.get('event') == 'test'}))
        controls['GR_'+method]['initialization'] = run['initialization']
        paths += [receipt_path, directory/'train_summary.json', directory/'train_log.jsonl',
                  directory/'initialization.json', directory/'initial_volume.npy']
    controls['B'] = _module_best(native)
    controls['B+R'] = _module_best(regularized, native)
    for row in (native, regularized):
        paths += [Path(row['directory'])/'train_log.jsonl']
    for path in paths:
        pins[str(path.resolve())] = arch.digest(path)
    pins.update(manifest['external_sha256'])
    full_config = yaml.safe_load(Path(saved['runs']['sart_tv']['config']).read_text(encoding='utf-8'))
    fbp_config = yaml.safe_load(Path(saved['runs']['fbp']['config']).read_text(encoding='utf-8'))
    if {k for k in set(full_config) | set(fbp_config) if full_config.get(k) != fbp_config.get(k)} != {'initialization_method'}:
        raise ValueError('Completed initialization controls differ beyond the initializer')
    if (full_config.get('shared_regularizer') != binding or full_config.get('consensus_enabled') is not False
            or full_config.get('initialization_method') != 'sart_tv'
            or full_config.get('growth_comparison_initialization') != 'full'
            or full_config.get('early_stop_patience') != 0 or full_config.get('max_iter') != 15000
            or 'med_guidance' in full_config):
        raise ValueError('Unexpected full SART-TV G+R configuration')
    config = copy.deepcopy(full_config)
    config.pop('shared_regularizer')
    if c.growth_initialization_config(config) != config:
        raise ValueError('G-only training would change settings beyond removing R')
    # Pin the matching cached SART volume so the new no-R arm cannot silently
    # recompute a different initializer before spending 15000 training steps.
    import numpy as np
    initial_hash = controls['GR_sart_tv']['initialization']['initial_sha256']
    matched_cache = []
    for path in Path(config['reference_cache']).glob('*.npz'):
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload['metadata'].item()))
            if metadata.get('sha256') == initial_hash:
                if c.array_digest(payload['reference']) != initial_hash:
                    raise ValueError('SART initializer cache changed: '+str(path))
                matched_cache.append(path)
    if not matched_cache:
        raise ValueError('Keep the completed pair initializer_cache for exact SART initialization reuse')
    for path in matched_cache:
        pins[str(path.resolve())] = arch.digest(path)
    return dict(controls=controls, config=config, binding=binding, pins=pins,
        gr_pair_suite=str(pair), completed_import_audit=dict(orchestration_changes=changes,
            R_operators_verified=True, scope='completed controls only; no old worker is resumed'))


def prepare_sart_module(root, pair):
    import yaml
    suite = root/'sart_module_ablation_v1/abdomen'
    if (suite/'manifest.json').exists():
        manifest = verify_sart_module(suite)
        if Path(manifest['gr_pair_suite']) != Path(pair).resolve():
            raise ValueError('Cannot replace the completed G+R pair in an existing ablation')
        return suite, manifest
    if suite.exists() and any(suite.iterdir()):
        raise ValueError('Unprepared SART module output is not empty: '+str(suite))
    manifest = _sart_module_inputs(root, pair)
    suite.mkdir(parents=True, exist_ok=True)
    path = suite/'abdomen_v6_G_sart_no_R_s2027.yaml'
    path.write_text(yaml.safe_dump(manifest['config'], sort_keys=False), encoding='utf-8')
    manifest['pins'][str(path)] = arch.digest(path)
    manifest.update(kind='v2_sart_GR_module_v1', created=utc_now(), config_path=str(path),
        factors=dict(G='SART-TV full-resolution initialization + 50k-to-300k top-up/freeze package',
                     R='Same saved frozen external AwTV reference, weights and numeric lambda'),
        primary='Best evaluated PSNR in 0..15000, with SSIM/MSE at that same step',
        new_conditions=['G_sart_no_R'], uses_medgemma=False, uses_consensus=False)
    arch.dump_json(suite/'manifest.json', manifest)
    return suite, verify_sart_module(suite)


def verify_sart_module(suite):
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'v2_sart_GR_module_v1' or manifest.get('new_conditions') != ['G_sart_no_R']:
        raise ValueError('Expected the abdomen/6 SART G/R completion study')
    for name, sha in manifest['pins'].items():
        if arch.digest(name) != sha:
            raise ValueError('SART module input changed: '+name)
    import yaml
    if yaml.safe_load(Path(manifest['config_path']).read_text(encoding='utf-8')) != manifest['config']:
        raise ValueError('SART G-only configuration changed')
    return manifest


def _sart_module_completed(manifest, directory):
    """Audit the new no-R arm without pretending it shares an optimizer fork."""
    from consensus_prior import comparison as c
    run = _consensus_read_json(Path(directory)/'train_summary.json')
    if (run.get('config') != manifest['config'] or run.get('shared_regularizer')
            or run.get('status') != 'completed' or run.get('stop_reason') != 'max_iter'
            or run.get('stopped_iteration') != 15000 or run.get('max_iter') != 15000):
        raise ValueError('G-only run must complete exactly its prepared 15000-step treatment')
    initial, full = run['initialization'], manifest['controls']['GR_sart_tv']['initialization']
    initial_checks = {k: initial.get(k) is not None and initial[k] == full.get(k) for k in
        ('initial_sha256', 'gaussian_parameter_sha256', 'observed_sha256', 'data_sha256', 'scientific_sources')}
    if not all(initial_checks.values()):
        raise ValueError('G-only and completed G+R do not share their initial inputs: '+str(initial_checks))
    import numpy as np
    train_angles, val_angles = transfer.v2.angle_arrays(6)
    evaluation = run.get('eval_protocol', {})
    if run.get('acquisition_protocol') != manifest['binding']['acquisition_protocol']:
        raise ValueError('G-only runtime acquisition protocol changed')
    for key, expected in (('train_angles_rad', train_angles), ('val_angles_rad', val_angles)):
        actual = np.asarray(evaluation.get(key, []))
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-7):
            raise ValueError('G-only runtime evaluation angles changed: '+key)
    if c.array_digest(np.load(Path(directory)/'initial_volume.npy', allow_pickle=False)) != initial['initial_sha256']:
        raise ValueError('Saved G-only initialization differs from its evidence')
    records = arch.read_jsonl(Path(directory)/'train_log.jsonl')
    guards = [r for r in records if r.get('event') == 'growth_budget_verified']
    if len(guards) != 1 or any(guards[0].get(k) != v for k, v in
            dict(cap=300000, final_count=300000, observed_steps=15000, exact_checks=10001).items()):
        raise ValueError('G-only capacity schedule was not verified')
    if any(r.get('event') in ('gr_locked_setup', 'tv_comparison_setup', 'tv_comparison_step')
           or r.get('train/regularization_loss', 0) != 0 for r in records):
        raise ValueError('G-only run unexpectedly used R')
    tests = [r for r in records if r.get('event') == 'test']
    if (len(tests) != 151 or {r['global_step'] for r in tests} != {1, *range(100, 15001, 100)}
            or any(not arch.finite(r.get(k)) for r in tests for k in arch.METRICS)):
        raise ValueError('G-only evaluations do not cover the complete common horizon')
    row = _module_best(dict(condition='G_sart_no_R', status='complete', directory=str(directory),
        evaluations={str(r['global_step']): r for r in tests}, initial_input_checks=initial_checks))
    if (run['best_iteration'] != row['paper_best']['step']
            or any(run['test/best_'+k[5:]] != row['paper_best'][k]
                   or run['final_metrics'][k[5:]] != row['summary']['final'][k] for k in arch.METRICS)):
        raise ValueError('G-only summary is not the same-best-step/final measurement')
    for name in ('best_volume.npy', 'final_volume.npy', 'images/best.png', 'images/final.png'):
        if not (Path(directory)/name).is_file():
            raise ValueError('Missing G-only result artifact: '+name)
    return row


def report_sart_module(suite):
    manifest = verify_sart_module(suite)
    receipt_path = suite/'runs/G_sart_no_R/receipt.json'
    receipt = _consensus_read_json(receipt_path) if receipt_path.exists() else dict(status='not_run')
    growth = (_sart_module_completed(manifest, receipt['run_directory']) if receipt['status'] == 'complete'
              else dict(condition='G_sart_no_R', status=receipt['status'], paper_best=None))
    controls = manifest['controls']
    rows = [copy.deepcopy(controls['B']), growth, copy.deepcopy(controls['B+R']),
            copy.deepcopy(controls['GR_sart_tv'])]
    for row, label, g, r in zip(rows, ('B', 'B+G_sart', 'B+R', 'B+G_sart+R'), (0, 1, 0, 1), (0, 0, 1, 1)):
        row.update(module_label=label, G=g, R=r)
    contrasts = []
    for child, parent in ((1, 0), (2, 0), (3, 1), (3, 2), (3, 0)):
        a, b = rows[child], rows[parent]
        if a['status'] == b['status'] == 'complete':
            contrasts.append(dict(label=a['module_label']+' - '+b['module_label'],
                delta_best={k: a['paper_best'][k]-b['paper_best'][k] for k in arch.METRICS},
                delta_final={k: a['summary']['final'][k]-b['summary']['final'][k] for k in arch.METRICS}))
    initializer = {k: controls['GR_sart_tv']['paper_best'][k]-controls['GR_fbp']['paper_best'][k] for k in arch.METRICS}
    report = dict(protocol=manifest['kind'], rows=rows, contrasts=contrasts,
        initializer_contrast=dict(label='GR_sart_tv - GR_fbp', delta_best=initializer),
        shared_R_verified=True, all_complete=all(r['status'] == 'complete' for r in rows),
        primary=manifest['primary'], factors=manifest['factors'],
        limits='One abdomen/6 seed. G bundles initializer and capacity. SART G/R share initial inputs, '
               'not an exact optimizer checkpoint. Best metrics use GT-oracle selection; no significance claim.')
    lines = ['| Method | G | R | Status | Best PSNR | SSIM at best PSNR | MSE at best PSNR | Step |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        best = row.get('paper_best') or {}
        lines.append('| '+' | '.join(map(str, (row['module_label'], row['G'], row['R'], row['status'],
            *(best.get(k, '-') for k in arch.METRICS), best.get('step', '-'))))+' |')
    arch.dump_json(suite/'module_report.json', report)
    (suite/'module_table.md').write_text('\n'.join(lines)+'\n\n'+report['limits']+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print('Completed initializer-only contrast: '+str(initializer), flush=True)
    return report


def run_sart_module_ablation(args):
    import subprocess
    import time
    root = args.suite.expanduser().resolve()
    if args.innovation_scenes and args.innovation_scenes != ['abdomen']:
        raise ValueError('The completed SART initialization controls cover abdomen/6 only')
    if args.transfer_suites:
        raise ValueError('SART module completion uses the existing abdomen controls, not transfer suites')
    suite = root/'sart_module_ablation_v1/abdomen'
    if args.module_report:
        return report_sart_module(suite)
    pair = args.gr_pair_suite or ROOT/'consensus_prior/results/gr_initialization_abdomen6_20261124'
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        suite, manifest = prepare_sart_module(root, pair)
        with _consensus_exclusive(suite/'active_run.lock'):
            output = suite/'runs/G_sart_no_R'
            receipt_path = output/'receipt.json'
            old = _consensus_read_json(receipt_path) if receipt_path.exists() else None
            if old and old['status'] == 'complete':
                print('SKIP complete: G_sart_no_R; all other measured controls reused.', flush=True)
                return report_sart_module(suite)
            if old and (old['status'] != 'failed' or not old.get('finished') or not args.retry_failed):
                raise ValueError('Active/failed G-only attempt: '+str(receipt_path)+
                    '; inspect its recorded console log; only a finished failed attempt permits --retry-failed')
            if not old and output.exists() and any(output.iterdir()):
                raise ValueError('Unknown G-only output; refusing a duplicate run: '+str(output))
            gpus = arch.resolve_gpus(args)
            if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
                raise ValueError('Worker/thread counts must be positive')
            command = [sys.executable, str(ROOT/'consensus_prior/train_ct_recon.py'),
                '--growth-full', '--config', manifest['config_path'], '--output_path', str(output),
                '--gpu_ids', gpus[0], '--wandb_project', args.wandb_project, '--wandb_entity', args.wandb_entity]
            print('One new condition: abdomen/6 G_sart_no_R, seed=2027, 15000 steps. '
                  'B, B+R and both G+R initializer controls are reused. Formal batch untouched.', flush=True)
            print('The unchanged paired trainer saves W&B logs offline.', flush=True)
            print(subprocess.list2cmdline(command), flush=True)
            if args.dry_run:
                return manifest
            output.mkdir(parents=True, exist_ok=True)
            if old:
                receipt_path.rename(output/f'receipt_failed_{time.time_ns()}.json')
            previous = set((output/'outputs').glob('*/train_summary.json'))
            receipt = dict(status='running', command=command, started=utc_now())
            arch.dump_json(receipt_path, receipt)
            env = dict(os.environ, WANDB_MODE='offline', OMP_NUM_THREADS=str(args.cpu_threads_per_worker),
                       MKL_NUM_THREADS=str(args.cpu_threads_per_worker), PYTHONUNBUFFERED='1')
            log_path = output/f'console_{time.time_ns()}.log'
            print('Training log: '+str(log_path), flush=True)
            try:
                with log_path.open('w', encoding='utf-8') as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                summaries = set((output/'outputs').glob('*/train_summary.json'))-previous
                if len(summaries) != 1:
                    raise ValueError('Expected exactly one new G-only result')
                directory = summaries.pop().parent
                _sart_module_completed(manifest, directory)
                receipt.update(status='complete', run_directory=str(directory))
            except Exception as exc:
                receipt.update(status='failed', error=str(exc), console_log=str(log_path))
                raise
            finally:
                receipt['finished'] = utc_now()
                arch.dump_json(receipt_path, receipt)
            return report_sart_module(suite)


def run_module_ablation(args):
    from unittest.mock import patch
    root = args.suite.expanduser().resolve()
    selected = [s for s in INNOVATION_SCENES if s in (args.innovation_scenes or ['abdomen'])]
    if args.module_report:
        return [report_module_case(root/'module_ablation_v1'/s) for s in selected]
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Worker/thread counts must be positive')
    reports = []
    with _consensus_exclusive(root/'active_full_rerun.lock'):
        innovation_suite, innovation = prepare_innovation_ablation(root, args.transfer_suites, selected)
        cases = [prepare_module_case(root, innovation, s) for s in selected]
        for suite, manifest in cases:
            with _consensus_exclusive(suite/'active_run.lock'):
                check_attempts(suite, manifest, args.retry_failed)
                training = training_args(args, suite, arch.resolve_gpus(args))
                training.dry_run = args.dry_run
                original = arch.training_command
                def command(a, s, exp, attempt, gpu):
                    _, cmd = original(a, s, exp, attempt, gpu)
                    return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                        '--module-worker', '--module-suite', str(s), *cmd[2:]]
                with patch.object(arch, 'training_command', command):
                    training.ids = [capacity.unique(manifest, 'B0_native_15k')['id']]
                    arch.run(training)
                    if args.dry_run and _module_row(suite, manifest, manifest['experiments'][0])['status'] != 'complete':
                        print('Then B1_native_R resumes this new B0 step-5000 checkpoint; G/GR reused. No extra warmup.', flush=True)
                        continue
                    manifest = _bind_module_fork(suite, manifest)
                    training.ids = [capacity.unique(manifest, 'B1_native_R')['id']]
                    arch.run(training)
                # The four-scene calibrated arm is the same GR condition already
                # planned in the innovation suite; never make a second copy.
                if manifest['scene'] != 'abdomen':
                    exp, = [e for e in innovation['experiments'] if e['scene'] == manifest['scene'] and e['condition'] == 'I_calibrated']
                    check_attempts(innovation_suite, dict(innovation, experiments=[exp]), args.retry_failed)
                    full_args = training_args(args, innovation_suite, arch.resolve_gpus(args))
                    full_args.ids, full_args.dry_run = [exp['id']], args.dry_run
                    def full_command(a, s, e, attempt, gpu):
                        _, cmd = original(a, s, e, attempt, gpu)
                        return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                            '--innovation-worker', '--innovation-suite', str(s), *cmd[2:]]
                    with _consensus_exclusive(innovation_suite/'active_run.lock'), patch.object(arch, 'training_command', full_command):
                        arch.run(full_args)
                if not args.dry_run:
                    report = report_module_case(suite)
                    reports.append(report)
                    if not report['all_complete']:
                        raise ValueError('Module study incomplete/invalid; inspect '+str(suite/'module_report.json'))
    return reports


def _full_method_settings():
    return dict(method='awtv', reference='external', update_interval=0,
                eta=.03, parameter=.03, coefficient='matched')


FULL_METHOD_DEFAULT = ROOT/'results/3dgr_full_method_formal_20261028'
SART_FULL_METHOD_DEFAULT = ROOT/'results/3dgr_full_method_sart_formal_20261126'
SART_FULL_METHOD_KIND = 'v2_full_method_sart_v1'
ILV_FULL_METHOD_DEFAULT = ROOT/'results/3dgr_full_method_ilv_example_20261208'


def _ilv_example_converter():
    """Select this project's importer even when the workspace has a same-named script."""
    import importlib.util
    name = '_3dgr_ilv_example_converter'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT/'convert_nifti_to_npz.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def _full_method_cohort(manifest):
    """Extend scheduling to an explicit cohort without changing scientific operators."""
    if manifest.get('cohort') == 'ilv_example_v1':
        info = _ilv_example_converter().ilv_case_info()
        if manifest.get('case_info') != info:
            raise ValueError('ILV example cohort must contain all six cases from four sources')
        return tuple(info)
    if manifest.get('cohort') not in (None, 'anatomy'):
        raise ValueError('Unsupported full-method cohort')
    return INNOVATION_SCENES


def _sart_full_method_templates():
    templates = _full_method_templates()
    for name in ('W_growth_full', 'Full'):
        templates[name].update(initialization_method='sart_tv',
            sart_tv_initialization=dict(sweeps=2, relaxation=.5, tv_strength=.005, tv_steps=20))
    return templates


def _full_method_sart_initialization(namespace):
    """Replace only the main Gaussian initializer, using observed training rays."""
    import random
    import time
    import numpy as np
    import torch
    from consensus_prior.prior import sart_tv
    from consensus_prior.comparison import array_digest
    cfg, opts = namespace['config'], namespace['opts']
    if (cfg.get('initialization_method') != 'sart_tv'
            or cfg.get('growth_comparison_initialization') != 'full'
            or cfg.get('fixed_gaussian_count', 0)):
        raise ValueError('SART-TV is only the full-resolution main-trajectory initializer')
    fbp, observed = namespace['fbp_recon'], namespace['projs']
    identity = dict(method='sart_tv', settings=cfg['sart_tv_initialization'],
        observed_sha256=array_digest(observed.detach().cpu().numpy()),
        fbp_sha256=array_digest(fbp[..., 0].detach().cpu().numpy()),
        solver_sha256=arch.digest(ROOT/'consensus_prior/prior.py'))
    if opts.resume:
        prefix = Path(opts.resume).parent.parent
        record = json.loads((prefix/'initialization.json').read_text(encoding='utf-8'))
        if any(record.get(k) != v for k, v in identity.items()):
            raise ValueError('SART-TV prefix initialization inputs changed')
        initial = np.load(prefix/'initial_volume.npy', allow_pickle=False)
        if array_digest(initial) != record['volume_sha256']:
            raise ValueError('SART-TV prefix initialization volume changed')
        _audit_sart_initialization(prefix, cfg, False)
        volume = torch.from_numpy(initial).to(fbp).unsqueeze(-1)
        record = dict(record, reused_prefix_initialization=True)
    else:
        started = time.perf_counter()
        value = sart_tv(namespace['ct_projector'], observed, fbp.transpose(1, 4).squeeze(1),
                        **identity['settings'])
        volume = value.unsqueeze(1).transpose(1, 4)
        initial = volume[..., 0].detach().cpu().numpy()
        record = dict(identity, volume_sha256=array_digest(initial),
                      seconds=time.perf_counter()-started, reused_prefix_initialization=False)
    if volume.shape != fbp.shape or not torch.isfinite(volume).all():
        raise ValueError('Invalid SART-TV initialization lattice or values')
    output = Path(namespace['output_directory'])
    np.save(output/'initial_volume.npy', initial)
    arch.dump_json(output/'initialization.json', record)
    namespace['append_jsonl'](namespace['train_log_path'], dict(event='main_initialization', **record))
    # Same post-initialization RNG reset as the validated GR_sart_tv pair.
    seed = int(cfg['ablation_seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return volume.clone()


def _instrument_full_method_sart(source):
    anchor = '    gaussians.create_from_fbp(fbp_recon_low_reso, '
    if source.count(anchor) != 1:
        raise ValueError('Main Gaussian initialization anchor missing or ambiguous')
    source = source.replace(anchor,
        '    from tools.run_v2_full_parallel import _full_method_sart_initialization\n'
        '    fbp_recon_low_reso = _full_method_sart_initialization(locals())\n'+anchor)
    resume = '        resume_payload = load_training_checkpoint(opts.resume, gaussians, op)\n'
    if source.count(resume) != 1:
        raise ValueError('SART-TV resume anchor missing or ambiguous')
    return source.replace(resume, resume+
        '        for key in ("initialization_method", "sart_tv_initialization"):\n'
        '            if resume_payload["config"].get(key) != config[key]:\n'
        '                raise ValueError("SART-TV prefix config mismatch: " + key)\n')


def _sart_full_method_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (_sart_full_method_templates,
        _full_method_sart_initialization, _instrument_full_method_sart, _sart_full_method_worker,
        _audit_sart_initialization, _bind_sart_full_method))


def _audit_sart_initialization(directory, cfg, resumed):
    import numpy as np
    from consensus_prior.comparison import array_digest
    directory = Path(directory)
    record = json.loads((directory/'initialization.json').read_text(encoding='utf-8'))
    initial = np.load(directory/'initial_volume.npy', allow_pickle=False)
    events = [r for r in arch.read_jsonl(directory/'train_log.jsonl') if r.get('event') == 'main_initialization']
    if (record.get('method') != 'sart_tv' or record.get('settings') != cfg['sart_tv_initialization']
            or record.get('solver_sha256') != arch.digest(ROOT/'consensus_prior/prior.py')
            or record.get('reused_prefix_initialization') is not resumed
            or record.get('volume_sha256') != array_digest(initial)
            or initial.shape != (1, *cfg['img_size']) or not np.isfinite(initial).all()
            or events != [dict(event='main_initialization', **record)]):
        raise ValueError('SART-TV initialization evidence does not match the prepared method')
    return record


def _bind_sart_full_method(suite, manifest):
    """Audit the main prefix before allowing its checkpoint into the full method."""
    import torch
    with _full_method_audit_compat():
        for exp in manifest['experiments']:
            if exp['condition'] != 'W_growth_full' or exp['cell'] in manifest['states']:
                continue
            row = capacity.load_row(suite, manifest, exp)
            if row['status'] != 'complete':
                continue
            cfg = capacity.read_config(suite, exp)
            _audit_sart_initialization(row['directory'], cfg, False)
            checkpoint = torch.load(Path(row['directory'])/'checkpoints/last_model.pth',
                                    map_location='cpu', weights_only=False)
            if any(checkpoint['config'].get(k) != cfg[k]
                   for k in ('initialization_method', 'sart_tv_initialization')):
                raise ValueError('Cannot use an FBP checkpoint as a SART-TV main prefix')
            del checkpoint
    return _bind_full_method(suite, manifest)


def _sart_full_method_worker(argv):
    """Use the unchanged auxiliary reference and R; instrument only main initialization."""
    from unittest.mock import patch
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--innovation-suite', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.innovation_suite.resolve()
    manifest = verify_full_method(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if manifest['kind'] != SART_FULL_METHOD_KIND or args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Expected a prepared SART-TV full-method worker')
    if exp['condition'] == 'W_fixed':
        return _full_method_worker(argv)
    if exp['condition'] == 'Full':
        if exp['cell'] not in manifest['states']:
            raise ValueError('SART-TV full method requires its own prefix/reference')
        view = dict(manifest, experiments=[exp], states={exp['scene']: manifest['states'][exp['cell']]})
        instrument = _instrument_tv_comparison
        with patch(__name__+'.verify_innovation_ablation', return_value=view), patch(
                __name__+'._instrument_tv_comparison', side_effect=lambda s:
                    _instrument_full_method_sart(_instrument_full_method_images(instrument(s)))):
            return _innovation_worker(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import random
    import numpy as np
    import torch
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    try:
        source = _instrument_full_method_sart(_instrument_full_method_images(args.entry.read_text(encoding='utf-8')))
        exec(compile(source, str(args.entry), 'exec'), dict(__name__='__main__', __file__=str(args.entry)))
    finally:
        sys.argv = previous


def _full_method_templates():
    """Materialize the winning recipe from local v2 settings, without old results."""
    import yaml
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    base.update(early_stop_patience=20, freeze_densify_after_low_res=False,
                num_gaussian=50000, max_gaussians=300000, max_iter=15000,
                low_reso_stage=5000, densify_until_iter=15000)
    native = transfer.v2.make_configs(base, seed=2027, save_images=True)['V0_3dgr']
    available = capacity.make_configs(native)
    templates = {name: available[name] for name in ('W_fixed', 'W_growth_full')}
    templates['Full'] = dict(available['T4_growth_edge'], tv_comparison=_full_method_settings())
    for cfg in templates.values():
        cfg.pop('med_guidance', None)
        cfg.update(save_result_images=True, image_save_iter=1000)
    return templates


def _full_method_config(template, scene, views, dataset):
    """One clean full-method config; image saving is part of this fresh run."""
    cfg = copy.deepcopy(template)
    cfg.update(data=scene, num_proj=views, val_proj_num=views, img_path=str(dataset),
               display_image_num=views, shared_prior_checkpoint_sha256='')
    cfg.pop('fork_checkpoint_sha256', None)
    cfg.pop('med_guidance', None)
    cfg.update(save_result_images=True, image_save_iter=1000)
    return cfg


def _full_method_dataset(scene, template, data_dir=None):
    import numpy as np
    import yaml
    if data_dir is not None:
        path = Path(data_dir).expanduser().resolve()/(scene+'.npz')
    else:
        declared = yaml.safe_load((ROOT/'configs'/f'{scene}_6.yaml').read_text(encoding='utf-8-sig'))
        candidates = [ROOT/declared['img_path'],
            ROOT/'data/strict_comparison_128x128x128'/f'{scene}.npz',
            ROOT.parent/'3DGR-CT/data/strict_comparison_128x128x128'/f'{scene}.npz',
            ROOT.parent/'data/strict_comparison_128x128x128'/f'{scene}.npz']
        if scene == 'abdomen':
            candidates.insert(0, ROOT/template['img_path'])
        found = {p.resolve() for p in candidates if p.is_file()}
        if len(found) != 1:
            raise ValueError(f'{scene}: need one dataset, found {sorted(map(str, found))}; '
                             'pass --data-dir DIR containing the five scene.npz files')
        path = found.pop()
    with np.load(path, allow_pickle=False) as archive:
        volume = archive['data']
        if (volume.dtype.kind not in 'fiu' or tuple(volume.shape) != tuple(template['img_size'])
                or not np.isfinite(volume).all() or volume.max() <= volume.min()):
            raise ValueError(f'{path}: expected finite, nonconstant data with shape {template["img_size"]}')
    return path


def _full_method_operator_source():
    import inspect
    return '\n\n'.join(inspect.getsource(f) for f in (
        _full_method_settings, _full_method_templates, _full_method_config,
        _bind_full_method, _full_method_worker, _instrument_full_method_images, _full_method_save_outputs))


@contextmanager
def _full_method_audit_compat():
    """Legacy audit-only defaults; neither YAML nor training sees MedGemma fields."""
    from unittest.mock import patch
    original = transfer.v2.audit_run
    def audit(directory, cfg, protocol, steps):
        clean = copy.deepcopy(cfg)
        if 'med_guidance' in clean:
            raise ValueError('Fresh full-method configs must omit med_guidance')
        clean['med_guidance'] = dict(enabled=False, semantic_enabled=False, semantic_update_iters=[15001])
        return original(directory, clean, protocol, steps)
    with patch.object(transfer.v2, 'audit_run', audit):
        yield


def _save_full_method(suite, manifest):
    arch.dump_json(suite/'manifest.pending.json', manifest)
    os.replace(suite/'manifest.pending.json', suite/'manifest.json')


def _full_method_protocol_contract(manifest):
    """Persist exact inputs/metric conventions; missing peer evidence is not a match."""
    import hashlib
    import numpy as np
    import importlib.metadata
    datasets, splits = {}, {}
    for scene, record in manifest['scene_data'].items():
        with np.load(record['path'], allow_pickle=False) as archive:
            volume = np.asarray(archive['data'], dtype=np.float32)
        lo, hi = float(volume.min()), float(volume.max())
        canonical = np.ascontiguousarray((volume-lo)/(hi-lo), dtype='<f4')
        datasets[scene] = dict(record, shape_zyx=list(volume.shape), raw_range=[lo, hi],
            normalized_float32_zyx_sha256=hashlib.sha256(canonical.tobytes()).hexdigest())
    for views in (6, 8, 10):
        train, val = transfer.v2.angle_arrays(views)
        splits[str(views)] = dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist(),
            train_angles_deg=np.rad2deg(train).tolist(), val_angles_deg=np.rad2deg(val).tolist())
    peers = {}
    for label, candidates in {
            '3dgr': [ROOT.parent, ROOT.parent/'3DGR-CT'],
            'saga': [ROOT.parent/'SAGA-CT'], 'sax_nerf': [ROOT.parent/'SAX-NeRF']}.items():
        entry = {'3dgr': 'train_ct_recon.py', 'saga': 'scripts/train_saga_sax_independent.py',
                 'sax_nerf': 'train.py'}[label]
        found = next((p for p in candidates if (p/entry).is_file()), None)
        peers[label] = dict(status='source_available' if found else 'unavailable',
            entry=str(found/entry) if found else None,
            entry_sha256=arch.digest(found/entry) if found else None,
            server_execution_verified=False)
    sidecars = {}
    for scene in manifest['scene_data']:
        for views in (6, 8, 10):
            path = ROOT.parent/'SAX-NeRF/data/unified_ct_v2'/f'{scene}_{views}.json'
            item = dict(path=str(path), status='unavailable')
            if path.is_file():
                saved = json.loads(path.read_text(encoding='utf-8'))
                checks = dict(source_volume_sha256=saved.get('source_volume_sha256') == datasets[scene]['sha256'],
                    astra_backend=saved.get('projection_backend') == 'astra',
                    protocol=saved.get('acquisition_protocol') == manifest['acquisition_protocol'],
                    train_angles=saved.get('train_angles_deg') == splits[str(views)]['train_angles_deg'],
                    val_angles=saved.get('val_angles_deg') == splits[str(views)]['val_angles_deg'])
                item.update(status='metadata_match' if all(checks.values()) else 'metadata_mismatch',
                            checks=checks, sha256=arch.digest(path))
            sidecars[f'{scene}_v{views}'] = item
    versions = {}
    for package in ('torch', 'numpy', 'scipy', 'scikit-image', 'odl', 'astra-toolbox'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(protocol=manifest['acquisition_protocol'], datasets=datasets, splits=splits,
        package_versions=versions, peer_sources=peers, sax_sidecars=sidecars,
        scope='Local code/input evidence only; missing sources or SAX sidecars are UNVERIFIED, not aligned.',
        volume_metrics=dict(domain='entire 128x128x128 volume, no foreground/ROI mask',
            truth='per-volume float32 min-max [0,1]; ZYX on disk', prediction='clamp [0,1]',
            psnr='float64 whole-volume MSE, peak=1, identical arrays=100 dB',
            ssim='skimage 3D structural_similarity, data_range=1, mean of three axis permutations',
            mse='float32 whole-volume mean squared error'),
        projection_metrics=dict(domain='held-out midpoint views in metre units',
            psnr='prediction and GT independently min-max normalized, then MSE',
            ssim='shared pair min/max normalization; 11x11 Gaussian window'),
        selection=dict(primary='best test/psnr_3d; SSIM/MSE/images at SAME step; GT-oracle selection',
            horizon=15000, eval_interval=100, includes_prefix=True, seed=2027, repeats=1),
        costs=dict(main_steps=15000, auxiliary_fixed_reference_steps=5000),
        known_differences=[
            'SAX-NeRF predicts projections by neural ray integration; Gaussian methods project a voxel grid with ODL/ASTRA.',
            'Gaussian projection loss uses voxel-length scaling; SAX-NeRF uses direct ray MSE.',
            'SAX-NeRF evaluates by epochs; Gaussian evaluation cadence/configured budgets can differ.',
            'SAGA evaluation/postprocessing and stopping options must match the run config; code presence alone is insufficient.'])


def prepare_full_method(suite, data_dir=None, initialization='fbp', ilv_example=False):
    import hashlib
    import yaml
    import ct_protocol
    if initialization not in ('fbp', 'sart_tv'):
        raise ValueError('Full-method initialization must be fbp or sart_tv')
    suite = Path(suite).expanduser().resolve()
    if (suite/'manifest.json').exists():
        manifest = verify_full_method(suite)
        if ilv_example and manifest.get('cohort') != 'ilv_example_v1':
            raise ValueError('Cannot replace an anatomy suite with the ILV cohort; use a new --suite')
        if initialization != ('sart_tv' if manifest['kind'] == SART_FULL_METHOD_KIND else 'fbp'):
            raise ValueError('Cannot replace initialization inside an existing suite; use a new --suite')
        if data_dir is not None and any(
                (Path(data_dir).expanduser().resolve()/(s+'.npz')) != Path(d['path'])
                for s, d in manifest['scene_data'].items()):
            raise ValueError('Cannot change this run data paths; choose a new output directory')
        return suite, manifest
    if suite.exists() and any(p.name != 'active_full_method.lock' for p in suite.iterdir()):
        raise ValueError('Fresh full-method execution needs a new empty --suite directory; preserve old results')
    templates = _sart_full_method_templates() if initialization == 'sart_tv' else _full_method_templates()
    cohort = {}
    if ilv_example:
        if data_dir is None:
            raise ValueError('--ilv-example requires --data-dir containing the converted six-case import')
        converter = _ilv_example_converter()
        imported = converter.validate_ilv_example(data_dir)
        cohort = dict(cohort='ilv_example_v1', case_info=converter.ilv_case_info(), preprocessing=imported)
    scenes = _full_method_cohort(cohort)
    datasets = {s: _full_method_dataset(s, templates['Full'], data_dir) for s in scenes}
    manifest = dict(kind='v2_full_method_fresh_v1', created=utc_now(), seed=2027, repeats=1,
        steps=15000, fork_step=5000, gradient_fraction=.1, fresh_all_conditions=True,
        uses_medgemma=False, acquisition_protocol=transfer.v2.protocol_record(),
        source_sha256=arch.source_hashes(), external_sha256={},
        scene_data={s: dict(path=str(p), sha256=arch.digest(p)) for s, p in datasets.items()},
        datasets=[dict(path=str(p), sha256=arch.digest(p)) for p in datasets.values()],
        base_operator_sha256=hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest(),
        innovation_operator_sha256=hashlib.sha256(_innovation_operator_source().encode()).hexdigest(),
        operator_sha256=hashlib.sha256(_full_method_operator_source().encode()).hexdigest(),
        cells=[], states={}, experiments=[], **cohort)
    if initialization == 'sart_tv':
        manifest.update(kind=SART_FULL_METHOD_KIND, main_initialization='sart_tv', auxiliary_initialization='fbp',
            initialization_operator_sha256=hashlib.sha256(_sart_full_method_operator_source().encode()).hexdigest())
    protocol_dir = Path(ct_protocol.__file__).resolve().parent
    pinned = [ROOT/'configs/abdomen_6.yaml', ROOT/'tools/v2_tv_common.py',
              ROOT/'tools/ablate_v2.py', ROOT/'tools/ablate_v2_capacity_tv.py',
              *protocol_dir.glob('*.py'), *protocol_dir.glob('*.json')]
    manifest['external_sha256'].update({str(p): arch.digest(p) for p in pinned})
    if ilv_example:
        paths = [ROOT/'convert_nifti_to_npz.py', Path(data_dir).expanduser().resolve()/'ilv_example_manifest.json',
                 *(p.with_suffix('.json') for p in datasets.values())]
        manifest['external_sha256'].update({str(p): arch.digest(p) for p in paths})
    if initialization == 'sart_tv':
        for name in ('prior.py', 'comparison.py'):
            path = ROOT/'consensus_prior'/name
            manifest['external_sha256'][str(path)] = arch.digest(path)
    (suite/'configs').mkdir(parents=True, exist_ok=True)
    (suite/'operator_source.txt').write_bytes(_full_method_operator_source().encode())
    if initialization == 'sart_tv':
        (suite/'initialization_operator_source.txt').write_bytes(_sart_full_method_operator_source().encode())
    for scene in scenes:
        for views in (6, 8, 10):
            key = f'{scene}_v{views}'
            cell = dict(key=key, scene=scene, views=views)
            for name, template in templates.items():
                cfg = _full_method_config(template, scene, views, datasets[scene])
                if name == 'Full' and not ilv_example:
                    supplied = ROOT/'configs/full_method_v2'/f'{scene}_{views}.yaml'
                    declared = yaml.safe_load(supplied.read_text(encoding='utf-8-sig'))
                    if initialization == 'sart_tv':
                        declared.update({k: copy.deepcopy(template[k]) for k in
                                         ('initialization_method', 'sart_tv_initialization')})
                    if _full_method_config(declared, scene, views, datasets[scene]) != cfg:
                        raise ValueError('Supplied full-method config differs from the locked best recipe: '+str(supplied))
                    manifest['external_sha256'][str(supplied)] = arch.digest(supplied)
                path = suite/'configs'/f'{key}_{name}_s2027.yaml'
                path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
                descriptor = dict(config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path))
                if name == 'Full':
                    cell.update(descriptor)
                exp = dict(id=f'{key}_{name}', condition=name, scene=scene, views=views,
                    cell=key, seed=2027, repeat=1, expected_steps=15000 if name == 'Full' else 5000,
                    **descriptor)
                if name == 'Full':
                    exp.update(settings=_full_method_settings(), shifted=False, locked_lambda=None)
                manifest['experiments'].append(exp)
            manifest['cells'].append(cell)
    arch.dump_json(suite/'protocol_contract.json', _full_method_protocol_contract(manifest))
    manifest['protocol_contract_sha256'] = arch.digest(suite/'protocol_contract.json')
    _save_full_method(suite, manifest)
    return suite, verify_full_method(suite)


def verify_full_method(suite):
    import hashlib
    manifest = arch.read_manifest(suite)
    scenes = _full_method_cohort(manifest)
    is_sart = manifest.get('kind') == SART_FULL_METHOD_KIND
    if (manifest.get('kind') not in ('v2_full_method_fresh_v1', SART_FULL_METHOD_KIND) or not manifest.get('fresh_all_conditions')
            or [(c['scene'], c['views']) for c in manifest['cells']] !=
               [(s, v) for s in scenes for v in (6, 8, 10)]
            or set(manifest['scene_data']) != set(scenes)
            or len(manifest['experiments']) != len(scenes)*9):
        raise ValueError('Use a NEW --suite for all fresh full-method runs; historical reuse suites are unsupported here')
    arch.verify_suite(suite, manifest)
    if arch.digest(suite/'protocol_contract.json') != manifest['protocol_contract_sha256']:
        raise ValueError('Full-method acquisition/evaluation contract changed')
    if (hashlib.sha256(_full_method_operator_source().encode()).hexdigest() != manifest['operator_sha256']
            or arch.digest(suite/'operator_source.txt') != manifest['operator_sha256']
            or hashlib.sha256(_tv_comparison_operator_source().encode()).hexdigest() != manifest['base_operator_sha256']
            or hashlib.sha256(_innovation_operator_source().encode()).hexdigest() != manifest['innovation_operator_sha256']
            or manifest['acquisition_protocol'] != transfer.v2.protocol_record()):
        raise ValueError('Full-method operator/protocol changed')
    for path, sha in manifest['external_sha256'].items():
        if arch.digest(path) != sha:
            raise ValueError('Full-method pinned input changed: '+path)
    if manifest.get('cohort') == 'ilv_example_v1':
        folders = {Path(d['path']).parent for d in manifest['scene_data'].values()}
        if len(folders) != 1:
            raise ValueError('ILV cohort preprocessing evidence changed')
        # NPZs and all sidecars were validated at prepare and are hash-pinned above.
        imported = json.loads((folders.pop()/'ilv_example_manifest.json').read_text(encoding='utf-8'))
        if (imported != manifest.get('preprocessing') or any(
                imported['cases'][key]['npz_sha256'] != manifest['scene_data'][key]['sha256'] for key in scenes)):
            raise ValueError('ILV cohort preprocessing evidence changed')
    if is_sart and (manifest.get('main_initialization') != 'sart_tv'
            or manifest.get('auxiliary_initialization') != 'fbp'
            or hashlib.sha256(_sart_full_method_operator_source().encode()).hexdigest() != manifest.get('initialization_operator_sha256')
            or arch.digest(suite/'initialization_operator_source.txt') != manifest.get('initialization_operator_sha256')):
        raise ValueError('SART-TV initialization operator or auxiliary recipe changed')
    templates = _sart_full_method_templates() if is_sart else _full_method_templates()
    for cell in manifest['cells']:
        if cell.get('source') or cell.get('reused_directory'):
            raise ValueError('Historical full-method result reuse is disabled')
        if arch.digest(suite/cell['config']) != cell['config_sha256']:
            raise ValueError('Full-method config changed: '+cell['key'])
        entries = [e for e in manifest['experiments'] if e['cell'] == cell['key']]
        if len(entries) != 3 or {e['condition'] for e in entries} != {'W_fixed', 'W_growth_full', 'Full'}:
            raise ValueError('Each case requires its own NEW reference, prefix and full-method continuation')
        for exp in entries:
            cfg = capacity.read_config(suite, exp)
            expected = _full_method_config(templates[exp['condition']], cell['scene'], cell['views'],
                                          manifest['scene_data'][cell['scene']]['path'])
            state = manifest['states'].get(cell['key'])
            if exp['condition'] == 'Full' and state:
                expected['shared_prior_checkpoint_sha256'] = state['reference']['prior_reference_checkpoint_sha256']
            if (cfg != expected or exp['seed'] != 2027 or exp['views'] != cell['views']
                    or exp.get('reused_directory') or exp.get('source') or exp.get('alias_of')):
                raise ValueError('Full-method clean config/data/views mismatch')
            if exp['condition'] == 'Full':
                if exp['settings'] != _full_method_settings():
                    raise ValueError('Full-method AwTV recipe changed')
                if state:
                    if (any(exp.get(k) != v for group in ('fork', 'reference') for k, v in state[group].items())
                            or exp['locked_lambda'] != state['expected_setup']['coefficient']):
                        raise ValueError('Full-method fork/reference binding changed')
                    for field in ('resume_checkpoint', 'frozen_volume_prior'):
                        if suite.resolve() not in Path(exp[field]).resolve().parents:
                            raise ValueError('Old checkpoints/priors cannot enter this fresh run')
    return manifest


def _bind_full_method(suite, manifest):
    import torch
    import yaml
    from med_guidance.frozen_volume_regularizer import save_bundle
    from med_guidance.regularization_components import derive_bundle
    from tools.v2_tv_common import calibrate_voxel_bundle
    for cell in manifest['cells']:
        key = cell['key']
        if key in manifest['states']:
            continue
        entries = {e['condition']: e for e in manifest['experiments'] if e['cell'] == key}
        with _full_method_audit_compat():
            warm = {name: capacity.load_row(suite, manifest, entries[name]) for name in ('W_fixed', 'W_growth_full')}
        if any(row['status'] != 'complete' for row in warm.values()):
            continue
        exp = entries['Full']
        if list((suite/'runs'/f'{exp["id"]}_s2027').glob('attempt_*')):
            raise ValueError('Unbound full-method branch already has attempts')
        checkpoints = {name: Path(row['directory'])/'checkpoints/last_model.pth' for name, row in warm.items()}
        fixed_sha = arch.digest(checkpoints['W_fixed'])
        raw = checkpoints['W_fixed'].with_name('frozen_volume_prior.pt')
        bundle = torch.load(raw, map_location='cpu', weights_only=True)
        meta = bundle['metadata']
        if (meta['checkpoint_sha256'] != fixed_sha or meta['checkpoint_step'] != 5000
                or meta['gaussian_count'] != 300000 or meta['gradient_fraction'] != .1):
            raise ValueError('Reference does not match this condition fixed-300k warmup: '+key)
        # Both checkpoints must belong to this scene/view acquisition.
        for name, checkpoint in checkpoints.items():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            cfg = capacity.read_config(suite, entries[name])
            if (saved['iteration'] != 5000 or saved.get('acquisition_protocol') != manifest['acquisition_protocol']
                    or any(saved['config'].get(k) != cfg.get(k) for k in
                           ('data', 'num_proj', 'val_proj_num', 'img_path', 'ablation_seed'))):
                raise ValueError('Cross-scene/view checkpoint reuse refused: '+key)
        cfg = capacity.read_config(suite, exp)
        bundle = calibrate_voxel_bundle(bundle, arch.digest(raw), cfg['img_size'])
        base, edge = suite/'priors'/f'{key}_voxel.pt', suite/'priors'/f'{key}_voxel_edge.pt'
        save_bundle(base, bundle)
        bundle = derive_bundle(bundle, arch.digest(base), 'gradient_edge')
        save_bundle(edge, bundle)
        reg = InnovationTV(bundle, _full_method_settings(), bundle['features']['normalized_reference'], lambda _: None)
        fork = dict(resume_checkpoint=str(checkpoints['W_growth_full']),
                    resume_sha256=arch.digest(checkpoints['W_growth_full']), fork_step=5000)
        reference = dict(frozen_volume_prior=str(edge), frozen_volume_prior_sha256=arch.digest(edge),
                         prior_reference_checkpoint_sha256=fixed_sha)
        manifest['states'][key] = dict(fork=fork, reference=reference, expected_setup=reg.evidence)
        exp.update(**fork, **reference, locked_lambda=reg.coefficient)
        cfg['shared_prior_checkpoint_sha256'] = fixed_sha
        (suite/exp['config']).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp['config_sha256'] = cell['config_sha256'] = arch.digest(suite/exp['config'])
        for path in (*checkpoints.values(), raw, base, edge,
                     *(Path(r['directory'])/'train_log.jsonl' for r in warm.values())):
            manifest['external_sha256'][str(path)] = arch.digest(path)
        _save_full_method(suite, manifest)
    return verify_full_method(suite)


def _full_method_worker(argv):
    """Fresh stages use the same scientific operator with deterministic output hooks."""
    import random
    from unittest.mock import patch
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--innovation-suite', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args, remaining = parser.parse_known_args(argv)
    suite = args.innovation_suite.resolve()
    manifest = verify_full_method(suite)
    exp, = [e for e in manifest['experiments'] if (suite/e['config']).resolve() == args.config.resolve()]
    if args.entry.resolve() != ROOT/'train_ct_recon.py':
        raise ValueError('Use the pinned reconstruction trainer')
    if exp['condition'] == 'Full':
        if exp['cell'] not in manifest['states']:
            raise ValueError('Full method needs its own new reference and prefix')
        view = dict(manifest, experiments=[exp], states={exp['scene']: manifest['states'][exp['cell']]})
        instrument = _instrument_tv_comparison
        with patch(__name__+'.verify_innovation_ablation', return_value=view), patch(
                __name__+'._instrument_tv_comparison', side_effect=lambda s: _instrument_full_method_images(instrument(s))):
            return _innovation_worker(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)
    previous = sys.argv
    sys.argv = [str(args.entry), '--config', str(args.config), '--gpu_ids', args.gpu, *remaining]
    try:
        exec(compile(_instrument_full_method_images(args.entry.read_text(encoding='utf-8')),
                     str(args.entry), 'exec'), dict(__name__='__main__', __file__=str(args.entry)))
    finally:
        sys.argv = previous


def _instrument_full_method_images(source):
    """Export already-evaluated tensors; never change optimization or RNG streams."""
    source = source.lstrip('\ufeff')
    best = '            if improved:\n'
    last = '            append_jsonl(train_log_path, test_log_payload)\n'
    if source.count(best) != 1 or source.count(last) != 1:
        raise ValueError('Trainer best/final output anchors missing or ambiguous')
    source = source.replace(best, best+
        '                from tools.run_v2_full_parallel import _full_method_save_outputs\n'
        '                _full_method_save_outputs(locals(), "best")\n')
    return source.replace(last, last+
        '            if iteration + 1 == run_until:\n'
        '                from tools.run_v2_full_parallel import _full_method_save_outputs\n'
        '                _full_method_save_outputs(locals(), "final")\n')


def _full_method_save_outputs(namespace, tag):
    import numpy as np
    from PIL import Image
    if tag not in ('best', 'final'):
        raise ValueError('Unknown output selection')
    output = Path(namespace['image_directory'])/tag
    output.mkdir(parents=True, exist_ok=True)
    volume, gt = namespace['test_output'], namespace['test_data'][1]
    projs, truth = namespace['test_proj_output'], namespace['val_projs']
    count = int(namespace['config']['display_image_num'])
    panels = {
        'reconstruction_xyz_gt_pred.png': namespace['make_reconstruction_xyz_gt_pred_panel'](volume, gt, count=count),
        'reconstruction_xyz_abs_error.png': namespace['make_reconstruction_xyz_error_panel'](volume, gt, count=count),
        'novel_view_synthesis_gt_pred.png': namespace['make_novel_view_gt_pred_panel'](projs, truth),
        'novel_view_synthesis_abs_error.png': namespace['make_novel_view_error_panel'](projs, truth)}
    for name, array in panels.items():
        Image.fromarray(array).save(output/name)
    np.savez_compressed(output/'reconstruction.npz', data=volume.detach().cpu().numpy().squeeze())
    record = dict(step=int(namespace['iteration'])+1, selection=tag,
        metrics={k: float(namespace['test_log_payload'][k]) for k in arch.METRICS},
        files={name: arch.digest(output/name) for name in (*panels, 'reconstruction.npz')})
    arch.dump_json(output/'metrics.json', record)


def _full_method_publish_images(suite, cell, row, prefix):
    """Choose the image source by the same best-PSNR step used in the main table."""
    best = row['paper_best']
    best_dir = Path(prefix['directory'] if best['step'] <= 5000 else row['directory'])
    copies = {}
    for tag, directory, step, metrics in (
            ('best', best_dir, best['step'], best),
            ('final', Path(row['directory']), 15000, row['summary']['final'])):
        source = directory/'images'/tag
        record = json.loads((source/'metrics.json').read_text(encoding='utf-8'))
        required = {'reconstruction_xyz_gt_pred.png', 'reconstruction_xyz_abs_error.png',
                    'novel_view_synthesis_gt_pred.png', 'novel_view_synthesis_abs_error.png', 'reconstruction.npz'}
        if (record['step'] != step or record['selection'] != tag or set(record['files']) != required
                or any(record['metrics'].get(k) != metrics[k] for k in arch.METRICS)
                or any(arch.digest(source/name) != sha for name, sha in record['files'].items())):
            raise ValueError('Image evidence differs from reported metrics: '+str(source))
        target = suite/'outputs'/cell['key']/tag
        target.mkdir(parents=True, exist_ok=True)
        for name in (*sorted(required), 'metrics.json'):
            shutil.copy2(source/name, target/name)
        copies[tag] = dict(directory=str(target), step=step, source_directory=str(source))
    return copies


def report_full_method(suite):
    manifest = verify_full_method(suite)
    rows = []
    for cell in manifest['cells']:
        entries = {e['condition']: e for e in manifest['experiments'] if e['cell'] == cell['key']}
        with _full_method_audit_compat():
            if cell['key'] not in manifest['states']:
                warm = {n: capacity.load_row(suite, manifest, entries[n])['status'] for n in ('W_fixed', 'W_growth_full')}
                row = dict(status='pending_warmups', warmups=warm, paper_best=None)
            else:
                view = dict(manifest, states={cell['scene']: manifest['states'][cell['key']]})
                row = _innovation_row(suite, view, entries['Full'])
                prefix = capacity.load_row(suite, manifest, entries['W_growth_full'])
                row = _module_best(row, prefix)
        is_sart = manifest['kind'] == SART_FULL_METHOD_KIND
        row.update(scene=cell['scene'], views=cell['views'], method='Full_SART_TV' if is_sart else 'Full',
                   initialization='sart_tv' if is_sart else 'fbp', fresh=True)
        if manifest.get('cohort') == 'ilv_example_v1':
            row.update(manifest['case_info'][cell['scene']])
        if row['status'] == 'complete':
            if (not row['paper_best'] or row['summary']['final'] is None
                    or prefix['status'] != 'complete' or '5000' not in prefix.get('evaluations', {})):
                row['status'] = 'invalid'
            else:
                try:
                    if is_sart:
                        prefix_init = _audit_sart_initialization(prefix['directory'],
                            capacity.read_config(suite, entries['W_growth_full']), False)
                        final_init = _audit_sart_initialization(row['directory'],
                            capacity.read_config(suite, entries['Full']), True)
                        if any(prefix_init[k] != final_init[k] for k in
                               ('volume_sha256', 'observed_sha256', 'fbp_sha256', 'settings')):
                            raise ValueError('Full trajectory used a different SART-TV initialization')
                        row['initialization_seconds'] = prefix_init['seconds']
                    row['images'] = _full_method_publish_images(suite, cell, row, prefix)
                except (OSError, ValueError, KeyError) as exc:
                    row['status'] = 'invalid'
                    row.setdefault('audit_errors', []).append('image_export: '+str(exc))
        rows.append(row)
    aggregates = {}
    for views in (6, 8, 10):
        selected = [r for r in rows if r['views'] == views]
        complete = bool(selected) and all(r['status'] == 'complete' for r in selected)
        aggregates[str(views)] = dict(complete=complete, case_count=len(selected), mean_best={
            k: sum(r['paper_best'][k] for r in selected)/len(selected) for k in arch.METRICS} if complete else None)
    report = dict(rows=rows, aggregates=aggregates, all_complete=all(r['status'] == 'complete' for r in rows),
        main_initialization='sart_tv' if manifest['kind'] == SART_FULL_METHOD_KIND else 'fbp',
        selection='Best PSNR over 0..15000, SSIM/MSE and images at that same step; GT-oracle selection, one seed.',
        cost_scope='All new: 5000-step fixed-300k auxiliary reference plus 5000+10000-step main optimization per case.')
    if manifest.get('cohort') == 'ilv_example_v1':
        sources = sorted({c['dataset'] for c in manifest['case_info'].values()})
        dataset_aggregates, macro = {}, {}
        for views in (6, 8, 10):
            by_source = {}
            for source in sources:
                selected = [r for r in rows if r['views'] == views and r['dataset'] == source]
                complete = bool(selected) and all(r['status'] == 'complete' for r in selected)
                by_source[source] = dict(complete=complete, case_count=len(selected), mean_best={
                    k: sum(r['paper_best'][k] for r in selected)/len(selected)
                    for k in arch.METRICS} if complete else None)
            dataset_aggregates[str(views)] = by_source
            complete = all(r['complete'] for r in by_source.values())
            macro[str(views)] = dict(complete=complete, dataset_count=len(sources), mean_best={
                k: sum(r['mean_best'][k] for r in by_source.values())/len(sources)
                for k in arch.METRICS} if complete else None)
        report.update(cohort=manifest['cohort'], dataset_aggregates=dataset_aggregates,
            macro_dataset_aggregates=macro,
            interpretation='External-source per-case reconstruction under a fixed recipe; each case is fitted to its own '
                'observed rays. This is not zero-shot inference or proof of population-level generalization. '
                'All six supplied examples are included; ATLAS has three cases, each other source one. '
                'Source-macro means give each of the four datasets equal weight; aggregates are case-weighted.')
    arch.dump_json(suite/'full_method_report.json', report)
    lines = ['| Scene | Views | Status | Best PSNR | SSIM at best PSNR | MSE at best PSNR | Step |',
             '|---|---:|---|---:|---:|---:|---:|']
    for r in rows:
        best = r.get('paper_best') or {}
        lines.append('| '+' | '.join(map(str, (r['scene'], r['views'], r['status'],
            *(best.get(k, '-') for k in arch.METRICS), best.get('step', '-'))))+' |')
    if manifest.get('cohort') == 'ilv_example_v1':
        lines += ['', '| Source | Views | Cases | Status | Mean best PSNR | Same-step SSIM | Same-step MSE |',
                  '|---|---:|---:|---|---:|---:|---:|']
        for views, groups in report['dataset_aggregates'].items():
            combined = dict(groups, macro_four_sources=report['macro_dataset_aggregates'][views])
            for source, group in combined.items():
                values = group['mean_best'] or {}
                lines.append('| '+' | '.join(map(str, (source, views, group.get('case_count', 6),
                    'complete' if group['complete'] else 'pending',
                    *(values.get(k, '-') for k in arch.METRICS))))+' |')
        lines += ['', report['interpretation']]
    (suite/'full_method_table.md').write_text('\n'.join(lines)+'\n\n'+report['selection']+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return report


def run_full_method(args):
    from unittest.mock import patch
    suite = args.suite.expanduser().resolve()
    ilv_example = getattr(args, 'ilv_example', False)
    if args.full_method_report:
        if ilv_example and arch.read_manifest(suite).get('cohort') != 'ilv_example_v1':
            raise ValueError('--ilv-example cannot report an anatomy suite')
        return report_full_method(suite)
    initialization = getattr(args, 'full_method_initialization', None)
    if (suite/'manifest.json').is_file():
        existing = 'sart_tv' if arch.read_manifest(suite).get('kind') == SART_FULL_METHOD_KIND else 'fbp'
        if initialization is not None and initialization != existing:
            raise ValueError('Cannot change initialization of a prepared suite; choose a new --suite')
        initialization = existing
    else:
        initialization = initialization or 'sart_tv'
    if args.transfer_suites or args.innovation_scenes or args.reference_suite:
        raise ValueError('Fresh full-method execution does not consume old result/transfer suites')
    if args.workers_per_gpu < 1 or args.cpu_threads_per_worker < 1:
        raise ValueError('Worker/thread counts must be positive')
    suite.mkdir(parents=True, exist_ok=True)
    with _consensus_exclusive(suite/'active_full_method.lock'):
        suite, manifest = prepare_full_method(suite, args.data_dir, initialization, ilv_example=ilv_example)
        training = training_args(args, suite, arch.resolve_gpus(args))
        training.dry_run = args.dry_run
        check_attempts(suite, manifest, args.retry_failed)
        original = arch.training_command
        def command(a, s, exp, attempt, gpu):
            _, cmd = original(a, s, exp, attempt, gpu)
            return Path(__file__).resolve(), [sys.executable, str(Path(__file__).resolve()),
                '--sart-full-method-worker' if initialization == 'sart_tv' else '--full-method-worker',
                '--innovation-suite', str(s), *cmd[2:]]
        with patch.object(arch, 'training_command', command):
            training.ids = [e['id'] for e in manifest['experiments'] if e['condition'] != 'Full']
            arch.run(training)
            manifest = (_bind_sart_full_method(suite, manifest) if initialization == 'sart_tv'
                        else _bind_full_method(suite, manifest))
            training.ids = [e['id'] for e in manifest['experiments']
                            if e['condition'] == 'Full' and e['cell'] in manifest['states']]
            if training.ids:
                arch.run(training)
            if args.dry_run:
                count = len(manifest['cells'])
                print(f'All {count} cases start fresh: {2*count} new reference/prefix stages, then {count} full-method '
                      'continuations to 15000. Best/final images enabled; no historical results or MedGemma.', flush=True)
        report = report_full_method(suite)
        if not args.dry_run and not report['all_complete']:
            raise ValueError('Full-method runs/images incomplete or invalid; inspect full_method_report.json')
        print('Fresh full-method results complete: '+str(report['all_complete']), flush=True)
        return report


def _tv_effect(bundle):
    """Full-ramp volume gradient at the saved calibration reference, on CPU."""
    import torch
    from med_guidance.semantic_regularizer import weighted_tv
    meta = bundle['metadata']
    coefficient = bundle['coefficients']['structure']
    weights = bundle['weights']['structure']
    with torch.enable_grad():
        reference = bundle['features']['normalized_reference'].detach().clone().requires_grad_(True)
        gradient, = torch.autograd.grad(weighted_tv(reference, weights), reference)
    effective = torch.cat([w.flatten().double() for w in weights]) * coefficient
    gradient = gradient.double() * (coefficient / meta['normalization']['scale'])
    if (not torch.isfinite(effective).all() or not (effective > 0).all()
            or not torch.isfinite(gradient).all() or gradient.norm() <= 0):
        raise ValueError('Invalid effective TV weights or reference gradient')
    return effective, gradient


def _compare_tv_effects(child, parent, data_norm):
    import torch
    cw, cg = child
    pw, pg = parent
    relative = (cw / pw - 1).abs()
    difference = cg - pg
    return dict(
        effective_weight_relative_l2=float((cw - pw).norm() / pw.norm()),
        effective_weight_abs_relative_change_p50_p95_max=[
            float(v) for v in torch.quantile(relative, relative.new_tensor([.5, .95, 1.]))],
        face_fraction_changed_over_one_percent=float((relative > .01).double().mean()),
        gradient_delta_over_parent=float(difference.norm() / pg.norm()),
        gradient_delta_over_data=float(difference.norm()) / data_norm,
        gradient_cosine=float((cg.flatten() @ pg.flatten()) / (cg.norm() * pg.norm())),
        child_gradient_over_data=float(cg.norm()) / data_norm)


def audit_semantic_effect(args):
    """Measure existing interventions; never derive/install priors or start jobs."""
    import numpy as np
    import torch
    import yaml
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.regional_allocation import volume_digest
    from med_guidance.tissue_prior import foreground_mask, LABELS
    from med_guidance.v2_medgemma_tv import reference_volume, tissue_support
    root = args.suite.expanduser().resolve()
    full.read_plan(root)
    manifest = full.verify_semantic(root)
    if not manifest.get('prior_binding_complete'):
        raise ValueError('Audit requires the existing bound M priors; no preparation is performed')
    suite = root / 'medgemma'
    edge_exp = capacity.unique(arch.read_manifest(root / 'baseline'), 'T4_growth_edge')
    experiments = [edge_exp, *manifest['experiments']]
    bundles, pins = {}, {}
    for exp in experiments:
        path = Path(exp['frozen_volume_prior'])
        digest = arch.digest(path)
        if digest != exp['frozen_volume_prior_sha256']:
            raise ValueError('Saved prior digest mismatch: ' + str(path))
        bundles[exp['condition']] = torch.load(path, map_location='cpu', weights_only=True)
        pins[str(path)] = digest
    edge = bundles['T4_growth_edge']
    reference = reference_volume(edge)
    data_norm = edge['metadata']['data_gradient_norm']
    cfg = yaml.safe_load((suite / manifest['inference_config']).read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    foreground = foreground_mask(reference, guidance)
    foreground_count = int(foreground.sum())
    predicted = torch.from_numpy(np.load(suite / 'localization/tissue_volume.npy', allow_pickle=False))
    effects = {name: _tv_effect(bundle) for name, bundle in bundles.items()}
    coverage, comparisons, local_effects = {}, {}, {}
    for exp in manifest['experiments']:
        name = exp['condition']
        bundle = bundles[name]
        meta = bundle['metadata']
        if (meta['edge_source_sha256'] != edge_exp['frozen_volume_prior_sha256']
                or meta['normalization'] != edge['metadata']['normalization']
                or not torch.equal(bundle['features']['normalized_reference'], edge['features']['normalized_reference'])):
            raise ValueError('Prior does not use the same T4 calibration reference: ' + name)
        support = tissue_support(edge, predicted, exp['semantic_variant'], guidance)
        if volume_digest(support) != meta['tissue_support_sha256']:
            raise ValueError('Reconstructed tissue support differs from the bound prior: ' + name)
        coverage[name], local_effects[name] = {}, {}
        difference = effects[name][1] - effects['T4_growth_edge'][1]
        for index, label in enumerate(LABELS):
            mask = support[index] > 0
            count = int(mask.sum())
            coverage[name][label] = dict(voxels=count, volume_fraction=count / reference.numel(),
                foreground_fraction=count / foreground_count,
                mean_confidence=float(support[index][mask].mean()))
            base_norm = float(effects['T4_growth_edge'][1][mask].norm())
            local_effects[name][label] = dict(
                gradient_delta_over_local_T4=float(difference[mask].norm()) / base_norm if base_norm else None,
                gradient_delta_over_global_data=float(difference[mask].norm()) / data_norm)
        comparisons[name + ' - T4_growth_edge'] = _compare_tv_effects(
            effects[name], effects['T4_growth_edge'], data_norm)
    for parent in ('M2_swapped', 'M3_intensity'):
        comparisons['M1_medgemma - ' + parent] = _compare_tv_effects(effects['M1_medgemma'], effects[parent], data_norm)
    report = dict(scope='saved fixed-300k step-5000 calibration volume, full ramp, CPU',
        limitation='Volume-space reference gradients only; not parameter updates or gradients along the growth training trajectory.',
        model_inference_started=False, training_started=False,
        sampling_protocol=manifest.get('inference_protocol', {}).get('id', 'original_sparse_sampling'),
        semantic_strength=manifest['semantic_strength'], foreground_voxels=foreground_count,
        volume_shape=list(reference.shape),
        prior_sha256=pins, tool_sha256=arch.digest(Path(__file__)),
        coefficients={name: b['coefficients']['structure'] for name, b in bundles.items()},
        coverage=coverage, comparisons=comparisons, local_effects=local_effects)
    output = suite / 'diagnostics/semantic_effect_report.json'
    if suite not in output.resolve().parents:
        raise ValueError('Diagnostic report path escapes the suite')
    output.parent.mkdir(exist_ok=True)
    arch.dump_json(output, report)
    summary_keys = ('gradient_delta_over_parent', 'gradient_delta_over_data', 'gradient_cosine')
    print(json.dumps(dict(scope=report['scope'], M1_coverage=coverage['M1_medgemma'],
        comparisons={name: {key: values[key] for key in summary_keys} for name, values in comparisons.items()},
        report=str(output)), ensure_ascii=False, indent=2))
    print(f'CPU audit: {output}. Existing priors and experiments unchanged.', flush=True)
    return report


CONSENSUS_PROTOCOL = "adjacent_anchor_consensus_v1"
CONSENSUS_DIRECTORY = "consensus_recovery_v1"


@contextmanager
def _consensus_exclusive(path):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def _consensus_read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _consensus_make_plan(results, reference, guidance, cfg):
    import torch
    from med_guidance.tissue_prior import LABELS, build_tissue_volume, foreground_mask
    from med_guidance.slice_sampler import sample_slices
    from med_guidance.tissue_patches import describe_cells
    from med_guidance.tissue_single import prepare_single_queries
    if guidance.tissue_query_mode != 'single_patch' or guidance.slice_stride <= 1:
        raise ValueError('Recovery requires the existing single_patch protocol with sparse axial centers')
    base = build_tissue_volume(results, tuple(reference.shape), guidance)
    foreground = foreground_mask(reference, guidance)
    base *= foreground.unsqueeze(0)
    missing = [label for index, label in enumerate(LABELS) if not bool((base[index] > 0).any())]
    if not missing:
        raise ValueError('Both classes already have support; no extra model queries are needed')
    anchors = [dict(z=result['metadata']['slice_index'], roi=copy.deepcopy(roi)) for result in results if result.get('status') == 'ok' for roi in result.get('rois', []) if roi['structure_name'] in missing]
    if not anchors:
        raise ValueError('No accepted candidate in the missing class; this recovery cannot invent a label')
    dense = sample_slices(reference, cfg['data'], cfg['num_proj'], replace(guidance, slice_stride=1))
    records = {record['metadata']['slice_index']: record for record in dense}
    previously_queried = {(result['metadata']['slice_index'], cell['cell_id']) for result in results for query in result.get('queries', []) for cell in query.get('targets', [])}
    jobs, omitted, queries = ({}, [], {})
    for anchor in anchors:
        cell = anchor['roi']['cell_id']
        for z in (anchor['z'] - 1, anchor['z'] + 1):
            if z not in records:
                omitted.append(dict(z=z, cell_id=cell, reason='outside_sampleable_volume'))
                continue
            if (z, cell) in previously_queried:
                raise ValueError('Target was already queried; refusing to repeat a model answer')
            key = f'z{z:04d}_c{cell:03d}'
            if key in jobs:
                jobs[key]['anchors'].append(anchor)
                continue
            record = copy.copy(records[z])
            target = next((c for c in describe_cells(record, guidance) if c['cell_id'] == cell))
            if target['foreground_fraction'] < guidance.tissue_patch_min_foreground:
                omitted.append(dict(z=z, cell_id=cell, reason='insufficient_foreground'))
                continue
            record['metadata'] = dict(record['metadata'], tissue_query_mode='single_patch', consensus_sampling_protocol=CONSENSUS_PROTOCOL)
            record['single_patch_cells'] = [dict(target, query_eligible=True)]
            query, = prepare_single_queries(record, guidance)
            jobs[key] = dict(id=key, z=z, cell_id=cell, anchors=[anchor], foreground_fraction=target['foreground_fraction'])
            queries[key] = query
    if not jobs or len(jobs) > 32:
        raise ValueError(f'Expected 1..32 unqueried neighboring patches; found {len(jobs)}')
    return (dict(protocol=CONSENSUS_PROTOCOL, missing_classes=missing, anchors=anchors, jobs=list(jobs.values()), omitted=omitted, policy='Query BOTH physical neighbors once; accept neither by default; never expand after answers', fusion='Original coarse consensus union confirmed same-cell z+-1 pairs; conflicts abstain'), queries)


def _consensus_verify_inputs(suite):
    import numpy as np
    import torch
    import yaml
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.slice_sampler import sample_slices
    from med_guidance.tissue_prior import build_tissue_volume
    from tools.offline_localize import reparse_tissue_results
    manifest = full.verify_semantic(suite.parent)
    if manifest['inference_status'] == 'complete' or manifest.get('prior_binding_complete') or (suite / 'priors').exists() or any((suite / 'runs').glob('*/attempt_*')):
        raise ValueError('Only a failed pre-training M inference can be supplemented')
    if _consensus_read_json(suite / 'inference_result.json').get('status') != 'failed':
        raise ValueError('Original inference must have a confirmed failed receipt')
    cfg = yaml.safe_load((suite / manifest['inference_config']).read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    reference = torch.from_numpy(np.load(suite / 'snapshot/intermediate_volume.npy', allow_pickle=False)).float()
    original = _consensus_read_json(suite / 'localization/medgemma_raw.json')
    results = reparse_tissue_results(original, guidance)
    expected = {r['metadata']['slice_index'] for r in sample_slices(reference, cfg['data'], cfg['num_proj'], guidance)}
    seen = set()
    for result in results:
        meta = result['metadata']
        z = meta['slice_index']
        if z in seen or z not in expected or meta['axis'] != 'axial' or (meta.get('case_name') != cfg['data']) or (meta.get('view_num') != cfg['num_proj']):
            raise ValueError('Saved answers do not match the original sampling protocol')
        seen.add(z)
    if seen != expected:
        raise ValueError('The original sampling must be complete before local consensus recovery')
    if not torch.equal(build_tissue_volume(original, tuple(reference.shape), guidance), build_tissue_volume(results, tuple(reference.shape), guidance)):
        raise ValueError('Saved and reparsed consensus differ; resolve parsing before changing sampling')
    return (manifest, cfg, guidance, reference, results)


def _consensus_prepare(suite):
    manifest, cfg, guidance, reference, results = _consensus_verify_inputs(suite)
    plan, queries = _consensus_make_plan(results, reference, guidance, cfg)
    inputs = [suite / 'manifest.json', suite / manifest['inference_config'], suite / 'snapshot/intermediate_volume.npy', suite / 'localization/medgemma_raw.json', suite / 'model_sha256.json', suite / 'inference_result.json']
    plan['input_sha256'] = {str(p.relative_to(suite)): arch.digest(p) for p in inputs}
    plan['tool_sha256'] = arch.digest(Path(__file__))
    directory = suite / CONSENSUS_DIRECTORY
    if suite not in directory.resolve().parents:
        raise ValueError('Recovery directory escapes suite')
    directory.mkdir(exist_ok=True)
    path = directory / 'plan.json'
    if path.exists():
        if _consensus_read_json(path) != plan:
            raise ValueError('Recovery plan or its input evidence changed; existing queries cannot be reused')
    else:
        arch.dump_json(path, plan)
    print(json.dumps(dict(protocol=CONSENSUS_PROTOCOL, missing_classes=plan['missing_classes'], anchor_count=len(plan['anchors']), new_queries=len(plan['jobs']), targets=[dict(z=j['z'], cell_id=j['cell_id']) for j in plan['jobs']], omitted=plan['omitted'], plan=str(path)), indent=2), flush=True)
    return (manifest, cfg, guidance, reference, results, plan, queries)


def _consensus_latest_query(directory, job):
    attempts = sorted((directory / 'queries' / job['id']).glob('attempt_*'))
    if not attempts:
        return (None, 0)
    receipt = attempts[-1] / 'result.json'
    if not receipt.is_file():
        raise RuntimeError(f'Unknown query attempt state: {attempts[-1]}')
    return (_consensus_read_json(receipt), len(attempts))


def _consensus_infer_queries(suite, guidance, plan, queries, retry_failed=False):
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    from med_guidance.tissue_single import parse_single_reply
    directory = suite / CONSENSUS_DIRECTORY
    pending = []
    for job in plan['jobs']:
        previous, count = _consensus_latest_query(directory, job)
        if previous and previous['status'] == 'complete':
            reply = previous['result']
            if (previous['job'] != job or reply['metadata']['slice_index'] != job['z']
                    or [cell['cell_id'] for cell in reply['targets']] != [job['cell_id']]):
                raise ValueError('Cached query does not match the fixed recovery plan')
            image = directory/'queries'/job['id']/f'attempt_{count:03d}'/'input.png'
            if arch.digest(image) != previous['input_sha256']:
                raise ValueError('Cached supplemental input image changed')
            try:
                _, accepted, _ = parse_single_reply(reply['raw'], reply['targets'], guidance)
            except (ValueError, TypeError, KeyError):
                if reply['status'] != 'skipped' or reply.get('rois'):
                    raise ValueError('Cached parsing-failure evidence changed')
            else:
                if reply['status'] != 'ok' or reply.get('rois') != accepted:
                    raise ValueError('Cached accepted labels differ from the saved final answer')
            continue
        if previous and (previous['status'] != 'failed' or not retry_failed):
            raise RuntimeError(f"Query {job['id']}: inspect its attempt; --retry-failed only retries failed generation")
        pending.append((job, count + 1))
    if not pending:
        return
    print('Checking model fingerprint against the original inference; no weight change allowed.', flush=True)
    if semantic.model_fingerprint(guidance.model_path) != _consensus_read_json(suite / 'model_sha256.json'):
        raise ValueError('MedGemma weights/processor differ from the original inference')
    localizer = MedGemmaLocalizer(guidance)
    try:
        localizer.load()
        for job, number in pending:
            query = queries[job['id']]
            attempt = directory / 'queries' / job['id'] / f'attempt_{number:03d}'
            attempt.mkdir(parents=True, exist_ok=False)
            query['image'].save(attempt / 'input.png')
            receipt = dict(status='running', started=utc_now(), job=job,
                           physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                           input_sha256=arch.digest(attempt / 'input.png'))
            arch.dump_json(attempt / 'result.json', receipt)
            print(f"NEW query {job['id']} (unchanged blind tissue prompt)", flush=True)
            raw = ''
            try:
                raw = localizer.predict_text(query)
                result = dict(metadata=query['metadata'], targets=query['patch_cells'], raw=raw, raw_with_special_tokens=query.get('raw_with_special_tokens'))
                try:
                    items, accepted, rejected = parse_single_reply(raw, query['patch_cells'], guidance)
                    result.update(status='ok', raw_rois=items, rois=accepted, rejected_rois=rejected)
                except (ValueError, TypeError, KeyError) as exc:
                    result.update(status='skipped', raw_rois=[], rois=[], error_stage='parsing', error=str(exc))
                receipt.update(status='complete', result=result)
            except BaseException as exc:
                receipt.update(status='failed', raw=raw, error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                receipt['finished'] = utc_now()
                arch.dump_json(attempt / 'result.json', receipt)
    finally:
        localizer.release()


def _consensus_fuse_pairs(results, reference, guidance, jobs, replies):
    import torch
    from med_guidance.tissue_prior import build_tissue_volume, foreground_mask, LABELS
    base = build_tissue_volume(results, tuple(reference.shape), guidance)
    combined = base.clone()
    by_z = {r['metadata']['slice_index']: r for r in results}
    confirmations = []
    for job in jobs:
        reply = replies[job['id']]
        for anchor in job['anchors']:
            original = by_z[anchor['z']]
            first = dict(original, rois=[anchor['roi']])
            second = dict(metadata=reply['metadata'], status=reply['status'], rois=reply.get('rois', []))
            if abs(anchor['z'] - job['z']) != 1 or reply['metadata']['slice_index'] != job['z']:
                raise ValueError('Supplemental consensus must join two physically adjacent slices')
            pair = build_tissue_volume([first, second], tuple(reference.shape), replace(guidance, slice_stride=1))
            combined = torch.maximum(combined, pair)
            confirmations.append(dict(anchor=anchor, neighbor=job['z'], confirmed=bool((pair > 0).any())))
    conflicts = (combined > 0).sum(0) > 1
    combined[:, conflicts] = 0
    foreground = foreground_mask(reference, guidance)
    combined *= foreground.unsqueeze(0)
    counts = {label: int((combined[index] > 0).sum()) for index, label in enumerate(LABELS)}
    return (combined, dict(protocol=CONSENSUS_PROTOCOL, final_voxels=counts, confirmations=confirmations, conflict_voxels=int(conflicts.sum()), both_classes_retained=all(counts.values()), base_voxels={label: int(((base[index] > 0) & foreground).sum()) for index, label in enumerate(LABELS)}))


def _consensus_activate(suite, manifest, results, plan, replies, tissue, report):
    """Install validated evidence transactionally, preserving the failed original."""
    import numpy as np
    directory = suite / CONSENSUS_DIRECTORY
    stage = directory / 'install'
    if stage.exists():
        raise RuntimeError('Incomplete installation exists; inspect it before proceeding')
    (stage / 'localization').mkdir(parents=True)
    merged = copy.deepcopy(results)
    by_z = {result['metadata']['slice_index']: result for result in merged}
    for job in plan['jobs']:
        reply = replies[job['id']]
        z = job['z']
        result = by_z.setdefault(z, dict(metadata=reply['metadata'], queries=[], raw='', raw_rois=[], rois=[], rejected_rois=[], status='skipped'))
        result.setdefault('queries', []).append(reply)
        result['raw'] += '\n\n' + reply['raw']
        for name in ('raw_rois', 'rois', 'rejected_rois'):
            result.setdefault(name, []).extend(reply.get(name, []))
        if reply['status'] == 'ok':
            result['status'] = 'ok'
    arch.dump_json(stage / 'localization/medgemma_raw.json', [by_z[z] for z in sorted(by_z)])
    arch.dump_json(stage / 'localization/consensus_protocol.json', dict(plan=plan, report=report, note='Fuse original coarse support plus confirmed planned pairs, not all merged rows as a uniform sweep'))
    np.save(stage / 'localization/tissue_volume.npy', tissue.numpy(), allow_pickle=False)
    for name in ('semantic_volume.npy', 'importance_volume.npy'):
        np.save(stage / 'localization' / name, tissue.max(0).values.numpy(), allow_pickle=False)
    shutil.copyfile(suite / 'model_sha256.json', stage / 'model_sha256.json')
    arch.dump_json(stage / 'inference_result.json', dict(status='complete', protocol=CONSENSUS_PROTOCOL, original_inference_status='failed', original_receipt_sha256=plan['input_sha256']['inference_result.json'], supplemental_queries=len(plan['jobs']), original_queries_repeated=0, recovery_plan=str((directory / 'plan.json').relative_to(suite))))
    updated = copy.deepcopy(manifest)
    updated.update(inference_status='complete', inference_protocol=dict(id=CONSENSUS_PROTOCOL, plan=f'{CONSENSUS_DIRECTORY}/plan.json', report=f'{CONSENSUS_DIRECTORY}/support_report.json'))
    updated['experiment_identity']['sampling_protocol'] = CONSENSUS_PROTOCOL
    shutil.copyfile(Path(__file__), directory / 'recovery_source.py.txt')
    for path in sorted(stage.rglob('*')):
        if path.is_file():
            updated['artifact_sha256'][path.relative_to(stage).as_posix()] = arch.digest(path)
    for path in sorted(directory.rglob('*')):
        if path.is_file() and stage not in path.parents:
            updated['artifact_sha256'][path.relative_to(suite).as_posix()] = arch.digest(path)
    names = ('localization', 'model_sha256.json', 'inference_result.json')
    for path in [stage / name for name in names] + [suite / name for name in names]:
        if suite.resolve() not in path.resolve().parents:
            raise ValueError('Installation path escapes suite')
    archived = archive_failed_inference(suite, manifest)
    updated['inference_protocol']['original_archive'] = str(archived.relative_to(suite))
    installed = []
    try:
        for name in names:
            (stage / name).rename(suite / name)
            installed.append(name)
        temporary = stage / 'manifest_ready.json'
        arch.dump_json(temporary, updated)
        temporary.replace(suite / 'manifest.json')
    except BaseException:
        for name in reversed(installed):
            (suite / name).rename(stage / name)
        for path in archived.iterdir():
            if path.name in (*names, 'inference_console.log'):
                path.rename(suite / path.name)
        raise
    semantic.verify(suite)
    print('Validated supplemental prior installed; original failed evidence preserved. No training started.', flush=True)


def _consensus_run(args):
    gpu = arch.resolve_gpus(SimpleNamespace(gpus=[args.gpu]))[0]
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    root = args.suite.expanduser().resolve()
    full.read_plan(root)
    suite = root / 'medgemma'
    with _consensus_exclusive(root / 'active_full_rerun.lock'), _consensus_exclusive(suite / 'active_run.lock'):
        existing = full.verify_semantic(root)
        if existing.get('inference_protocol', {}).get('id') == CONSENSUS_PROTOCOL and existing['inference_status'] == 'complete':
            print('SKIP: validated adjacent-consensus recovery is already installed; no queries repeated.')
            return
        manifest, cfg, guidance, reference, results, plan, queries = _consensus_prepare(suite)
        if args.dry_run:
            print('Prepared fixed supplemental query plan only; no model loaded and no training started.')
            return
        guidance = replace(guidance, medgemma_device='cuda:0')
        _consensus_infer_queries(suite, guidance, plan, queries, args.retry_failed)
        replies = {job['id']: _consensus_latest_query(suite / CONSENSUS_DIRECTORY, job)[0]['result'] for job in plan['jobs']}
        tissue, report = _consensus_fuse_pairs(results, reference, guidance, plan['jobs'], replies)
        arch.dump_json(suite / CONSENSUS_DIRECTORY / 'support_report.json', report)
        print(json.dumps(report, indent=2), flush=True)
        if not report['both_classes_retained']:
            raise ValueError('Supplemental evidence still lacks two-class support. Saved answers retained; no wider search, relabeling, or M training was performed.')
        from med_guidance.v2_medgemma_tv import tissue_support
        import torch
        source = arch.read_manifest(root / 'baseline')
        edge = full.capacity.unique(source, 'T4_growth_edge')
        prior = torch.load(edge['frozen_volume_prior'], map_location='cpu', weights_only=True)
        tissue_support(prior, tissue, 'medgemma', guidance)
        _consensus_activate(suite, manifest, results, plan, replies, tissue, report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--all-ablation-report', action='store_true',
                        help='Collect all saved sub-suite reports/logs into all_ablation_results.csv; no training or source verification')
    action.add_argument('--cross-dataset-baselines', action='store_true',
                        help='External ILV example cohort: native 3DGR, R2-Gaussian and per-case ILV, 18 conditions each')
    action.add_argument('--baseline-prepare-data', action='store_true',
                        help='Generate or verify the shared six-case 6/8/10-view ODL/ASTRA acquisitions')
    action.add_argument('--baseline-report', action='store_true',
                        help='Audit cross-dataset baseline results and source-balanced summaries; no GPU')
    action.add_argument('--baseline-check-r2-init', action='store_true',
                        help='Check native TIGRE FDK in isolated CUDA/torch processes; no training or result changes')
    parser.add_argument('--baseline-methods', nargs='+', choices=('3dgr', 'r2-gaussian', 'ilv'),
                        default=['3dgr', 'r2-gaussian', 'ilv'],
                        help='Selected baselines; run each separately in its own installed GPU environment if needed')
    parser.add_argument('--baseline-projection-dir', type=Path,
                        help='Shared generated acquisitions for cross-dataset baselines')
    action.add_argument('--full-method', action='store_true',
                        help='Fresh full method for five scenes x 6/8/10; new suites default to SART-TV main initialization')
    action.add_argument('--full-method-report', action='store_true',
                        help='15-condition best-PSNR table; SSIM/MSE at the same step, no training')
    parser.add_argument('--ilv-example', action='store_true',
                        help='With --full-method: six external ILV example cases from four datasets x 6/8/10 views')
    parser.add_argument('--data-dir', type=Path,
                        help='Dataset folder: --full-method requires five scenes; --fresh-module requires only abdomen.npz')
    parser.add_argument('--full-method-initialization', choices=('sart_tv', 'fbp'),
                        help='New full-method default: sart_tv. Existing suites retain their declared initializer.')
    action.add_argument('--module-ablation', action='store_true',
                        help='Paper 2x2 native-v2 G/R ablation: two missing native cells, reuse G/GR; default abdomen')
    action.add_argument('--module-report', action='store_true',
                        help='Paper best-PSNR module table, same-checkpoint SSIM/MSE; no training')
    parser.add_argument('--module-initialization', choices=('fbp', 'sart_tv'), default='fbp',
                        help='With module study: sart_tv adds only the missing abdomen/6 G-only arm and reuses completed controls')
    parser.add_argument('--fresh-module', action='store_true',
                        help='With module study and sart_tv: independently train all four abdomen/6 cells and a new R reference')
    parser.add_argument('--gr-pair-suite', type=Path,
                        help='Completed abdomen/6 G+R initialization pair for the SART module study')
    action.add_argument('--innovation-ablation', action='store_true',
                        help='Reuse controls; run abdomen mechanisms and four-scene lambda transfer')
    action.add_argument('--innovation-report', action='store_true',
                        help='Only audit/summarize the saved innovation ablation study')
    parser.add_argument('--transfer-suites', nargs='+', type=Path,
                        help='Existing transfer suite directories or batch roots; default: discover under results')
    parser.add_argument('--innovation-scenes', nargs='+', choices=INNOVATION_SCENES,
                        help='Scenes for innovation or module study; defaults: innovation all five, module abdomen')
    action.add_argument('--awtv-refinement', action='store_true',
                        help='Four new AwTV strength/frozen-reference arms; reuse completed TV controls')
    action.add_argument('--awtv-refinement-report', action='store_true',
                        help='Report the four AwTV follow-up arms and reused controls without training')
    action.add_argument('--tv-comparison', action='store_true',
                        help='All uniform/reference/dynamic/coefficient/EPTV/AwTV comparisons; reuse C3/T4')
    action.add_argument('--tv-comparison-report', action='store_true',
                        help='Audit and summarize the TV comparisons without training')
    parser.add_argument('--tv-groups', nargs='+',
                        choices=('uniform', 'reference', 'dynamic', 'coefficient', 'literature'),
                        help='Optional subset; default runs all five comparison groups')
    action.add_argument('--timing-interaction', action='store_true',
                        help='Add full-resolution-from-start TV at 0/5000; reuse completed timing controls')
    action.add_argument('--timing-interaction-report', action='store_true',
                        help='Report the 2x2 TV timing/supervision interaction without training')
    action.add_argument('--timing-ablation', action='store_true',
                        help='Phase A: six new TV/resolution timing arms; reuse completed C3/T4')
    action.add_argument('--timing-ablation-report', action='store_true',
                        help='Report timing final-step/late metrics and prefix audits without training')
    parser.add_argument('--timing-conditions', nargs='+',
                        choices=[s[0] for s in _timing_specs() if s[3] == 'measured'],
                        help='Optional subset of the six timing arms (default: all six)')
    action.add_argument('--login-wandb', action='store_true', help='Interactive W&B login only')
    action.add_argument('--diagnose-tissue', action='store_true', help='CPU tissue-support diagnosis only')
    action.add_argument('--audit-semantic-effect', action='store_true',
                        help='CPU audit of saved TV weights, tissue coverage and reference gradient differences')
    action.add_argument('--diagnose-body', action='store_true',
                        help='CPU body/background masks and overlay from the saved reconstruction only')
    action.add_argument('--plan-body-sampling', action='store_true',
                        help='Plan new unqueried positions using only the saved body mask and spatial coverage')
    action.add_argument('--infer-body-sampling', action='store_true',
                        help='MedGemma structure/artifact assessment at saved body sampling positions; resume per query')
    action.add_argument('--diagnose-body-assessment', action='store_true',
                        help='CPU diagnosis of saved assessment failures and eligible token-limited replies')
    action.add_argument('--body-guided-reconstruction', action='store_true',
                        help='Run one new T4 fork with body-sampled count-preserving reallocation, without MedGemma')
    action.add_argument('--sampling-ablation', action='store_true',
                        help='C0-based newborn-position sampling / C3 package / edge-TV ablation; reuse completed controls')
    action.add_argument('--sampling-ablation-report', action='store_true',
                        help='Report the C0-based sampling ablation without training')
    action.add_argument('--report', action='store_true', help='Update the full suite report only')
    action.add_argument('--consensus-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--new-samples', type=int, default=64, help='Maximum new positions for --plan-body-sampling')
    parser.add_argument('--sampling-stride', type=int, default=8, help='Axial slice spacing for the sampling plan')
    parser.add_argument('--minimum-body-fraction', type=float, default=.5,
                        help='Minimum body-mask area fraction within a candidate cell')
    parser.add_argument('--wandb-host', help='Optional W&B server URL for --login-wandb')
    parser.add_argument('--recover-consensus', action='store_true',
        help='For M-only: confirm missing tissue anchors on z-1/z+1 slices, then continue training')
    parser.add_argument('--suite', type=Path,
                        help='Output directory; new full-method defaults to results/3dgr_full_method_sart_formal_20261126')
    parser.add_argument('--phase', choices=('all', 'medgemma'), default='all',
                        help='medgemma: only recover M1/M2/M3; baseline/warmups must already be complete')
    parser.add_argument('--reference-suite', type=Path, help='Optional historical config source')
    parser.add_argument('--base-config', type=Path, help='Local v2 abdomen/6 config for a new suite')
    parser.add_argument('--data-path', type=Path, help='Abdomen NPZ path for a new suite')
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--gpus', nargs='+', default=['0'], help='Unique physical GPU IDs, e.g. 0 1')
    parser.add_argument('--inference-gpu', help='Physical GPU for MedGemma inference (default: first training GPU)')
    parser.add_argument('--workers-per-gpu', type=int, default=1,
                        help='Maximum simultaneous training processes per GPU (default: 1)')
    parser.add_argument('--cpu-threads-per-worker', type=int, default=1)
    parser.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'), default='disabled')
    parser.add_argument('--wandb-project')
    parser.add_argument('--wandb-entity', default='3dgr')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Retry only finished failed attempts; preserve files and skip completed runs')
    parser.add_argument('--retry-truncated', action='store_true',
                        help='With --infer-body-sampling: recover only unfinished 256-token replies once at 1024 tokens')
    parser.add_argument('--retry-inference', action='store_true',
                        help='Archive a confirmed failed inference and try again, before any M training exists')
    parser.add_argument('--show-inference-log', action='store_true',
                        help='Only display the last 80 lines of the inference log; no experiment changes')
    parser.add_argument('--dry-run', action='store_true', help='Verify/prepare and print stages without training')
    args = parser.parse_args(argv)
    if len(args.baseline_methods) != len(set(args.baseline_methods)):
        parser.error('--baseline-methods must be unique')
    if args.ilv_example and not (args.full_method or args.full_method_report):
        parser.error('--ilv-example requires --full-method or --full-method-report')
    if args.suite is None:
        formal_default = FULL_METHOD_DEFAULT if args.full_method_initialization == 'fbp' else SART_FULL_METHOD_DEFAULT
        args.suite = (ROOT/'results/ilv_example_baselines_20261209' if
                      args.cross_dataset_baselines or args.baseline_prepare_data or args.baseline_report or args.baseline_check_r2_init else
                      ILV_FULL_METHOD_DEFAULT if args.ilv_example else
                      FRESH_MODULE_DEFAULT if args.fresh_module else
                      formal_default if args.full_method or args.full_method_report else full.DEFAULT_SUITE)
    if args.wandb_project is None:
        args.wandb_project = ('3dgr-v2-sart-module-fresh' if args.fresh_module else
                              '3dgr-v2-full-method-formal' if args.full_method or args.full_method_report
                              else '3dgr-v2-abdomen6-full-rerun')
    return args


if __name__ == '__main__':
    if sys.argv[1:2] == ['--r2-fdk-check-worker']:
        status = _r2_fdk_check_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--cross-baseline-worker']:
        status = run_cross_baseline_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--fresh-module-worker']:
        status = _fresh_module_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--sart-full-method-worker']:
        status = _sart_full_method_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--full-method-worker']:
        status = _full_method_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--module-worker']:
        status = _module_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--innovation-worker']:
        status = _innovation_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--tv-comparison-worker']:
        status = _tv_comparison_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--timing-training-worker']:
        status = _timing_training_worker(sys.argv[2:])
    elif sys.argv[1:2] == ['--sampling-training-worker']:
        status = _sampling_training_worker(sys.argv[2:])
    else:
        status = _body_training_worker(sys.argv[2:]) if sys.argv[1:2] == ['--body-training-worker'] else run(parse_args())
    raise SystemExit(status if isinstance(status, int) else 0)
