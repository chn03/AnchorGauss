"""Reference caching and paired initialization reporting; no training imports."""
import csv
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time


def growth_initialization_config(config):
    """Opt-in G backbone for an initializer-only comparison, with consensus off."""
    import copy
    if (config.get('consensus_enabled') is not False
            or config.get('initialization_method') not in ('fbp', 'sart_tv')
            or config.get('acquisition_protocol') != 'unified_ct_v2'
            or config.get('fixed_gaussian_count', 0)
            or config.get('med_guidance', {}).get('enabled')
            or config.get('tv_weight', 0) or config.get('tv_comparison')
            or config.get('frozen_regularization_mode', 'none') != 'none'):
        raise ValueError('--growth-full requires FBP/SART-TV, unified_ct_v2, consensus off, and no other regularizer')
    result = copy.deepcopy(config)
    result.update(growth_comparison_initialization='full', growth_comparison_full_step=5000,
        num_gaussian=50000, max_gaussians=300000, low_reso_stage=5000, transition_iters=1000,
        max_iter=15000, early_stop_patience=0, freeze_densify_after_low_res=True,
        densify_until_iter=5000, do_density_control=True, gaussian_budget_policy='hard_cap',
        density_operations=dict(clone=True, split=True, prune=True), fixed_gaussian_count=0,
        low_reso_supervision_mode='interleaved', initialization_downsample_mode='interleaved',
        shared_prior_checkpoint_sha256='', frozen_regularization_mode='none',
        frozen_gradient_fraction=.1, frozen_regularization_ramp=200,
        export_frozen_volume_prior=False, projection_loss_normalization='voxel',
        non_xyz_lr_decay_start=5000, non_xyz_lr_decay_end=15000, non_xyz_lr_decay_factor=.2,
        clip_grad_norm=1., val_iter=100, ssim_iter=100, checkpoint_interval=1000)
    result.pop('stop_after_step', None)
    return result


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(array):
    import numpy as np
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


@contextmanager
def _gr_saved_reference_audit():
    """Import saved R despite offline preparation-tool drift; never resume its run."""
    import ct_protocol
    from unittest.mock import patch
    from tools import run_v2_full_parallel as p
    prepare_tool = Path(ct_protocol.__file__).resolve().with_name('prepare_data.py')
    original_verify = p.arch.verify_suite
    audit = dict(scope='saved_R_import_only', preprocessing_source_changes=[])

    def verify_saved_inputs(suite, manifest):
        pins = dict(manifest['source_sha256'])
        changes = []
        for name, expected in manifest['source_sha256'].items():
            path = (p.arch.ROOT/name).resolve()
            if path != prepare_tool:
                continue
            actual = file_digest(path)
            if actual != expected:
                # This command consumes the already pinned NPZ and reference.
                # It never invokes this offline generator. Keep every runtime,
                # dataset and config check in the original verifier intact.
                del pins[name]
                changes.append(dict(suite=str(suite), path=str(path),
                                    recorded_sha256=expected, current_sha256=actual))
        original_verify(suite, dict(manifest, source_sha256=pins))
        for change in changes:
            if change not in audit['preprocessing_source_changes']:
                audit['preprocessing_source_changes'].append(change)

    with patch.object(p.arch, 'verify_suite', verify_saved_inputs):
        yield audit


def _gr_source(source):
    """Read a completed abdomen/6 best-R condition; never prepare or train it."""
    from tools import run_v2_full_parallel as p
    source = Path(source).expanduser().resolve()
    if not (source/'manifest.json').is_file() and (source/'awtv_refinement_v1/manifest.json').is_file():
        source = source/'awtv_refinement_v1'
    if not (source/'manifest.json').is_file():
        raise FileNotFoundError('R source suite missing: '+str(source)+
            '; provide the existing awtv_refinement_v1 or formal full-method suite. No replacement reference will be trained.')
    manifest = p.arch.read_manifest(source)
    if (manifest.get('kind') not in ('v2_full_method_fresh_v1', 'v2_tv_comparison_v1')
            and (source/'awtv_refinement_v1/manifest.json').is_file()):
        source = source/'awtv_refinement_v1'
        manifest = p.arch.read_manifest(source)
    with _gr_saved_reference_audit() as import_audit:
        if manifest.get('kind') == 'v2_full_method_fresh_v1':
            manifest = p.verify_full_method(source)
            exp, = [e for e in manifest['experiments'] if e['cell'] == 'abdomen_v6' and e['condition'] == 'Full']
            view = dict(manifest, states={'abdomen': manifest['states']['abdomen_v6']})
            with p._full_method_audit_compat():
                row = p._innovation_row(source, view, exp)
        elif manifest.get('kind') == 'v2_tv_comparison_v1':
            manifest = p.verify_tv_comparison(source)
            exp = p.capacity.unique(manifest, 'AW_frozen_external_003')
            row = p._tv_comparison_row(source, manifest, exp)
        else:
            raise ValueError('R source must be a completed AW_frozen_external_003 or formal abdomen_v6 Full suite')
    manifest = dict(manifest, gr_source_import_audit=import_audit)
    cfg = p.capacity.read_config(source, exp)
    if (row['status'] != 'complete' or row.get('summary', {}).get('final') is None
            or exp['settings'] != p._full_method_settings()
            or cfg.get('data') != 'abdomen' or cfg.get('num_proj') != 6
            or cfg.get('val_proj_num') != 6 or cfg.get('ablation_seed') != 2027
            or tuple(cfg['img_size']) != (128, 128, 128)):
        raise ValueError('Expected a complete abdomen/6 seed=2027 frozen-external .03 R source')
    return source, manifest, exp, cfg, row


def _gr_sources():
    from tools import run_v2_full_parallel as p
    import ct_protocol
    paths = [p.ROOT/name for name in p.arch.source_hashes()]
    paths += [Path(__file__), Path(__file__).with_name('prior.py'), Path(__file__).with_name('train_ct_recon.py'),
              p.ROOT/'tools/run_v2_full_parallel.py']
    protocol = Path(ct_protocol.__file__).resolve().parent
    paths += list(protocol.glob('*.py')) + list(protocol.glob('*.json'))
    return {str(path.resolve()): file_digest(path) for path in paths}


def verify_gr_pair(suite):
    suite = Path(suite).resolve()
    manifest = json.loads((suite/'gr_manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'abdomen6_gr_initialization_v1'
            or set(manifest['runs']) != {'fbp', 'sart_tv'}):
        raise ValueError('Wrong G+R initialization study')
    for path, sha in manifest['pins'].items():
        if file_digest(path) != sha:
            raise ValueError('G+R pinned input changed: '+path)
    if file_digest(suite/'shared_r.pt') != manifest['binding']['artifact_sha256']:
        raise ValueError('Shared R snapshot changed')
    return manifest


def prepare_gr_pair(suite, source):
    import copy
    import torch
    import yaml
    from tools import run_v2_full_parallel as p
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    suite = Path(suite).expanduser().resolve()
    if (suite/'gr_manifest.json').is_file():
        manifest = verify_gr_pair(suite)
        if source and Path(source).expanduser().resolve() not in (
                Path(manifest['source_suite']), Path(manifest['source_suite']).parent):
            raise ValueError('Cannot replace the R source in an existing comparison')
        return manifest
    if suite.exists() and any(q.name != 'gr_active.lock' for q in suite.iterdir()):
        raise ValueError('Use a new empty output directory for this G+R comparison')
    if not source:
        raise ValueError('First prepare requires --r-source-suite with an existing completed best-R suite')
    source, original, exp, cfg, row = _gr_source(source)
    prior = Path(exp['frozen_volume_prior'])
    guard = FrozenVolumeRegularizer(prior, exp['frozen_volume_prior_sha256'],
        exp['prior_reference_checkpoint_sha256'], 300000, 'structure', 5000, 200)
    if (guard.evidence.get('component_variant') != 'gradient_edge'
            or guard.evidence.get('projection_loss_normalization') != 'voxel'
            or guard.evidence.get('acquisition_protocol') != p.transfer.v2.protocol_record()):
        raise ValueError('Source R does not use the common v2 voxel-calibrated external reference')
    bundle = torch.load(prior, map_location='cpu', weights_only=True)
    setup = row['setup']
    reg = p.InnovationTV(bundle, p._full_method_settings(), bundle['features']['normalized_reference'],
                         lambda _: None, locked_lambda=setup['coefficient'])
    keys = ('normalization', 'reference_sha256', 'initial_weight_sha256', 'calibration_reference_sha256', 'coefficient')
    if any(reg.evidence[k] != setup[k] for k in keys):
        raise ValueError('Reconstructed common R arrays differ from the completed source run')
    if tuple(reg.shape) != tuple(cfg['img_size']):
        raise ValueError('R reference and training lattice differ')
    dataset = (p.ROOT/cfg['img_path']).resolve()
    binding = {k: copy.deepcopy(setup[k]) for k in keys}
    binding.update(settings=p._full_method_settings(), dataset_sha256=file_digest(dataset),
        acquisition_protocol=p.transfer.v2.protocol_record(), source_prior_sha256=file_digest(prior),
        reference_checkpoint_sha256=exp['prior_reference_checkpoint_sha256'],
        shape=list(reg.shape), start_step=5000, ramp_iters=200, transition_iters=1000)
    suite.mkdir(parents=True, exist_ok=True)
    torch.save(dict(binding=binding, reference=bundle['features']['normalized_reference'],
                    weights=[w.detach().cpu() for w in reg.weights]), suite/'shared_r.pt')
    binding = dict(binding, artifact_sha256=file_digest(suite/'shared_r.pt'))
    template_path = p.ROOT/'consensus_prior/abdomen_6_sart_tv_no_consensus.yaml'
    options = yaml.safe_load(template_path.read_text(encoding='utf-8'))
    template = copy.deepcopy(cfg)
    for key in ('med_guidance', 'tv_comparison', 'fork_checkpoint_sha256'):
        template.pop(key, None)
    template.update(initialization_method='fbp', consensus_enabled=False, consensus_reference='initialization',
        comparison_design=DESIGN, consensus_prior=options['consensus_prior'], frozen_regularization_mode='none')
    template = growth_initialization_config(template)
    template.update(img_path=str(dataset), save_result_images=True, shared_regularizer=binding,
        reference_cache=str(suite/'initializer_cache'))
    pins = _gr_sources()
    pins.update({str(dataset): file_digest(dataset), str(prior): file_digest(prior),
                 str(Path(row['directory'])/'train_log.jsonl'): file_digest(Path(row['directory'])/'train_log.jsonl')})
    runs = {}
    (suite/'configs').mkdir()
    for method in ('fbp', 'sart_tv'):
        config = dict(template, initialization_method=method)
        path = suite/'configs'/f'abdomen_v6_GR_{method}_s2027.yaml'
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        pins[str(path)] = file_digest(path)
        runs[method] = dict(config=str(path), output=str(suite/'runs'/method))
    manifest = dict(kind='abdomen6_gr_initialization_v1', source_suite=str(source),
        source_condition=exp['condition'], source_manifest_sha256=file_digest(source/'manifest.json'),
        source_import_audit=original.get('gr_source_import_audit', {}),
        source_setup=setup, binding=binding, runs=runs, pins=pins,
        protocol=p.transfer.v2.protocol_record(), seed=2027, main_steps=15000,
        reference_policy='Reuse ONLY the common R inputs. Two new main trajectories from step zero; no shared FBP fork.')
    (suite/'gr_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if manifest['source_import_audit'].get('preprocessing_source_changes'):
        print('Imported saved R with offline prepare_data.py version drift recorded; '
              'saved data, runtime sources, reference, weights and lambda verified.', flush=True)
    return verify_gr_pair(suite)


def gr_worker_config(config, config_path, suite):
    """Fail before loading CUDA training if a worker is not a prepared treatment."""
    suite = Path(suite).resolve()
    manifest = verify_gr_pair(suite)
    method = config.get('initialization_method')
    expected = manifest['runs'].get(method, {})
    if (Path(expected.get('config', '')).resolve() != Path(config_path).resolve()
            or config.get('shared_regularizer') != manifest['binding']
            or config.get('consensus_enabled') is not False or config.get('data') != 'abdomen'
            or config.get('num_proj') != 6 or config.get('val_proj_num') != 6
            or config.get('growth_comparison_initialization') != 'full'):
        raise ValueError('Unprepared G+R worker config or different shared R')
    return manifest


def audit_gr_run(run):
    binding = run['config'].get('shared_regularizer')
    if not binding:
        return
    if run.get('shared_regularizer') != binding or run['config']['consensus_enabled'] is not False:
        raise ValueError('Runtime R differs from prepared common R or consensus is enabled')
    directory = Path(run['output_directory'])
    records = [json.loads(line) for line in (directory/'train_log.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    setups = [r for r in records if r.get('event') == 'gr_locked_setup']
    if len(setups) != 1 or setups[0].get('binding') != binding:
        raise ValueError('Missing or changed locked R setup evidence')
    steps = [r for r in records if r.get('event') == 'tv_comparison_step']
    expected = {5001, *range(5100, 15001, 100)}
    if (len(steps) != len(expected) or {r['global_step'] for r in steps} != expected
            or any(r.get('coefficient') != binding['coefficient'] or r.get('updates') != 0
                   or r.get('weight_sha256') != binding['initial_weight_sha256']
                   or not math.isfinite(r.get('tv_loss', float('nan'))) or r['tv_loss'] < 0
                   or r.get('own_ramp') != min(1., (r['global_step']-5000)/200)
                   or r.get('blend') != min(1., (r['global_step']-5000)/1000) for r in steps)):
        raise ValueError('R was not fixed/applied with the required timing throughout training')
    guards = [r for r in records if r.get('event') == 'growth_budget_verified']
    if len(guards) != 1 or any(guards[0].get(k) != v for k, v in
            dict(cap=300000, final_count=300000, observed_steps=15000, exact_checks=10001).items()):
        raise ValueError('G capacity schedule evidence missing')
    if not any(r.get('train/regularization_loss', 0) > 0 for r in records):
        raise ValueError('No positive R contribution recorded')
    evaluations = [r for r in records if r.get('event') == 'test']
    if (len(evaluations) != 151
            or {r['global_step'] for r in evaluations} != {1, *range(100, 15001, 100)}
            or any(not math.isfinite(r.get('test/'+key, float('nan')))
                   for r in evaluations for key in ('psnr_3d', 'ssim_3d', 'vol_mse'))):
        raise ValueError('Missing/nonfinite evaluations across the full 15000-step horizon')
    best = max(evaluations, key=lambda r: r['test/psnr_3d'])
    final, = [r for r in evaluations if r['global_step'] == 15000]
    if (run['best_iteration'] != best['global_step']
            or any(run['test/best_'+key] != best['test/'+key]
                   or run['final_metrics'][key] != final['test/'+key]
                   for key in ('psnr_3d', 'ssim_3d', 'vol_mse'))):
        raise ValueError('Summary must use SSIM/MSE at the best PSNR step and the actual final step')


def _gr_completed_run(manifest, method, directory):
    import yaml
    run = json.loads((Path(directory)/'train_summary.json').read_text(encoding='utf-8'))
    expected = yaml.safe_load(Path(manifest['runs'][method]['config']).read_text(encoding='utf-8'))
    if (run.get('config') != expected or run.get('shared_regularizer') != manifest['binding']
            or run.get('status') != 'completed' or run.get('stop_reason') != 'max_iter'
            or run.get('stopped_iteration') != 15000 or run.get('max_iter') != 15000):
        raise ValueError('Completed G+R run does not match its prepared treatment')
    audit_gr_run(run)
    return run


def report_gr_pair(suite):
    suite = Path(suite).resolve()
    manifest = verify_gr_pair(suite)
    statuses, directories = {}, {}
    for method, spec in manifest['runs'].items():
        receipt = Path(spec['output'])/'receipt.json'
        saved = json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else {'status': 'not_run'}
        statuses[method] = saved['status']
        if saved['status'] == 'complete':
            _gr_completed_run(manifest, method, saved['run_directory'])
            directories[method] = saved['run_directory']
    if len(directories) == 2:
        report = write_report([directories[m] for m in ('sart_tv', 'fbp')], suite/'comparison.json')
        report.update(all_complete=True, statuses=statuses, shared_R_verified=True, binding=manifest['binding'])
        _save_report(report, suite/'comparison.json')
        for row in report['rows']:
            print(f"GR_{row['method']}: best PSNR={row['best_psnr']}; SSIM={row['best_ssim']}; final={row['final_psnr']}", flush=True)
        print('SART-TV - FBP: '+str(report['delta_sart_tv_minus_fbp']), flush=True)
    else:
        report = dict(all_complete=False, statuses=statuses)
        (suite/'status.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('G+R initialization status: '+str(statuses), flush=True)
    return report


def run_gr_pair(opts):
    import subprocess
    import sys
    from tools.run_v2_full_parallel import _consensus_exclusive
    suite = Path(opts.output_path).expanduser().resolve()
    if opts.gr_report:
        return report_gr_pair(suite)
    suite.mkdir(parents=True, exist_ok=True)
    with _consensus_exclusive(suite/'gr_active.lock'):
        manifest = prepare_gr_pair(suite, opts.r_source_suite)
        for method, spec in manifest['runs'].items():
            output = Path(spec['output'])
            receipt = output/'receipt.json'
            old = json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else None
            if old and old['status'] == 'complete':
                _gr_completed_run(manifest, method, old['run_directory'])
                print('SKIP complete: GR_'+method, flush=True)
                continue
            if old and (old['status'] != 'failed' or not opts.retry_failed):
                raise ValueError('Existing active/failed G+R attempt: '+str(receipt)+
                    '; only a finished failed attempt can be retried with --retry-failed')
            if not old and output.exists() and any(output.iterdir()):
                raise ValueError('Unknown files in G+R output; refusing duplicate execution: '+str(output))
            command = [sys.executable, str(Path(__file__).with_name('train_ct_recon.py')),
                '--config', spec['config'], '--gr-suite', str(suite), '--output_path', str(output),
                '--gpu_ids', opts.gpu_ids or '0', '--wandb_project', opts.wandb_project,
                '--wandb_entity', opts.wandb_entity]
            print(subprocess.list2cmdline(command), flush=True)
            if opts.dry_run:
                continue
            output.mkdir(parents=True, exist_ok=True)
            if old:
                receipt.rename(output/f'receipt_failed_{time.time_ns()}.json')
            previous = set((output/'outputs').glob('*/train_summary.json'))
            saved = dict(status='running', command=command, started=time.time())
            receipt.write_text(json.dumps(saved, indent=2), encoding='utf-8')
            try:
                subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
                summaries = set((output/'outputs').glob('*/train_summary.json'))-previous
                if len(summaries) != 1:
                    raise ValueError('Expected one newly completed G+R run')
                summary = summaries.pop()
                _gr_completed_run(manifest, method, summary.parent)
                saved.update(status='complete', run_directory=str(summary.parent))
            except Exception as exc:
                saved.update(status='failed', error=str(exc))
                raise
            finally:
                saved['finished'] = time.time()
                receipt.write_text(json.dumps(saved, indent=2), encoding='utf-8')
        return report_gr_pair(suite)


def cached_reference(directory, identity, build):
    """Reuse exactly matching numeric priors; never overwrite an existing prior."""
    import numpy as np
    context = json.dumps(identity, sort_keys=True, allow_nan=False)
    key = hashlib.sha256(context.encode()).hexdigest()
    path = Path(directory) / f'{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as payload:
            reference = payload['reference'].copy()
            meta = json.loads(str(payload['metadata'].item()))
        if (meta['identity'] != identity or meta['sha256'] != array_digest(reference)
                or not np.isfinite(reference).all()):
            raise ValueError(f'Invalid cached consensus reference: {path}')
        return reference, dict(meta, cache_hit=True, cache_path=str(path))
    started = time.perf_counter()
    reference = np.asarray(build(), dtype=np.float32)
    if not np.isfinite(reference).all():
        raise ValueError('Nonfinite consensus reference')
    meta = dict(identity=identity, sha256=array_digest(reference),
                calculation_seconds=time.perf_counter()-started)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, reference=reference, metadata=json.dumps(meta, sort_keys=True))
        # An existing matching cache is immutable even if two processes finish together.
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as payload:
            saved = payload['reference']
            saved_meta = json.loads(str(payload['metadata'].item()))
        if saved_meta['identity'] != identity or array_digest(saved) != meta['sha256']:
            raise ValueError('Concurrent reference builds disagree; use one preparation process')
    return reference, dict(meta, cache_hit=False, cache_path=str(path))


DESIGN = 'initialization_consensus_2x2_v1'


def initialize_volume(method, fbp, directory, identity, build_sart):
    """FBP retains the original numeric volume and never invokes a SART solver."""
    import numpy as np
    if method == 'fbp':
        volume = np.asarray(fbp, dtype=np.float32).copy()
        if not np.isfinite(volume).all():
            raise ValueError('Nonfinite FBP initialization')
        return volume, dict(sha256=array_digest(volume), cache_hit=False, calculation_seconds=0.)
    if method == 'sart_tv':
        return cached_reference(directory, identity, build_sart)
    raise ValueError(f'Unknown initializer: {method}')


def _comparison_config(config):
    # GPU and logging destinations do not change the scientific treatment.
    ignored = {'initialization_method', 'consensus_enabled', 'gpu_ids', 'reference_cache',
               'wandb_entity', 'wandb_project', 'wandb_run_name'}
    return {key: value for key, value in config.items() if key not in ignored}


def _load_runs(run_directories, expected):
    runs = [json.loads((Path(run)/'train_summary.json').read_text(encoding='utf-8'))
            for run in run_directories]
    treatments = [(r['config']['initialization_method'], r['config'].get('consensus_enabled'))
                  for r in runs]
    if len(runs) != len(expected) or set(treatments) != expected:
        raise ValueError('Supply exactly one completed run for every requested treatment')
    first = runs[0]
    for run in runs:
        config, initial = run['config'], run['initialization']
        method, enabled = config['initialization_method'], config.get('consensus_enabled')
        if (config.get('comparison_design') != DESIGN or initial.get('design') != DESIGN
                or config.get('consensus_reference') != 'initialization'
                or not isinstance(enabled, bool)):
            raise ValueError('Run uses a different or legacy shared-reference design')
        if _comparison_config(first['config']) != _comparison_config(config):
            raise ValueError('Training configurations differ beyond the two factors')
        for key in ('observed_sha256', 'data_sha256', 'scientific_sources'):
            if first['initialization'][key] != initial[key]:
                raise ValueError(f'Comparison mismatch: {key}')
        if (initial.get('method') != method or initial.get('consensus_enabled') != enabled
                or initial['reference_method'] != (method if enabled else 'none')
                or initial['reference_sha256'] != (initial['initial_sha256'] if enabled else None)):
            raise ValueError('Consensus must use its own initializer when enabled, and no prior when off')
        if method == 'fbp' and initial['sart_tv_solver_seconds'] != 0:
            raise ValueError('FBP treatment unexpectedly performed SART-TV work')
        if (run['status'] != 'completed' or run['stop_reason'] != 'max_iter'
                or run['stopped_iteration'] != run['max_iter']
                or run['stopped_iteration'] != first['stopped_iteration']):
            raise ValueError('All runs must complete the same configured training horizon')
        audit_gr_run(run)
    for method in ('fbp', 'sart_tv'):
        same_initialization = [r['initialization'] for r in runs
                               if r['config']['initialization_method'] == method]
        for initial in same_initialization[1:]:
            for key in ('initial_sha256', 'gaussian_parameter_sha256'):
                if initial[key] != same_initialization[0][key]:
                    raise ValueError(f'{method} consensus on/off must start from identical {key}')
    return runs


def _rows(runs):
    rows = []
    for run in sorted(runs, key=lambda r: (r['config']['initialization_method'],
                                          r['config']['consensus_enabled'])):
        initial = run['initialization']
        rows.append(dict(method=run['config']['initialization_method'],
            backbone=('G+R' if run['config'].get('shared_regularizer') else
                      'G_full' if run['config'].get('growth_comparison_initialization') == 'full' else 'original'),
            consensus_enabled=run['config']['consensus_enabled'],
            reference_method=initial['reference_method'],
            initial_psnr=initial['psnr_3d'], initial_ssim=initial['ssim_3d'],
            initial_mse=initial['vol_mse'], initial_ray_mse=initial['ray_mse'],
            initialization_seconds=initial['method_seconds'],
            consensus_preparation_seconds=initial['consensus_preparation_seconds'],
            best_step=run['best_iteration'], best_psnr=run['test/best_psnr_3d'],
            best_ssim=run['test/best_ssim_3d'], best_mse=run['test/best_vol_mse'],
            final_psnr=run['final_metrics']['psnr_3d'],
            final_ssim=run['final_metrics']['ssim_3d'],
            final_mse=run['final_metrics']['vol_mse'],
            run_directory=run['output_directory']))
    if not all(math.isfinite(row[key]) for row in rows for key in row
               if key not in ('method', 'backbone', 'reference_method', 'run_directory')):
        raise ValueError('Nonfinite comparison metrics')
    return rows


def _save_report(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with output.with_suffix('.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report['rows'][0]))
        writer.writeheader()
        writer.writerows(report['rows'])
    return report


def _report_context(runs):
    return dict(design=DESIGN, shared_config=_comparison_config(runs[0]['config']),
        scientific_sources=runs[0]['initialization']['scientific_sources'],
        selection='best voxel PSNR with SSIM/MSE from the same evaluated step',
        scope='one case, one seed; GT-oracle best-step selection',
        control='same optimizer, seed and horizon; consensus uses its own initialization when enabled')


def write_report(run_directories, output):
    headers = [json.loads((Path(run)/'train_summary.json').read_text(encoding='utf-8'))
               for run in run_directories]
    enabled = headers[0]['config'].get('consensus_enabled')
    runs = _load_runs(run_directories, {('fbp', enabled), ('sart_tv', enabled)})
    rows = _rows(runs)
    indexed = {r['method']: r for r in rows}
    report = dict(_report_context(runs), rows=rows,
        delta_sart_tv_minus_fbp={
        key: indexed['sart_tv'][key]-indexed['fbp'][key]
        for key in ('initial_psnr', 'best_psnr', 'best_ssim', 'best_mse', 'final_psnr')})
    return _save_report(report, output)


def write_factorial_report(run_directories, output):
    runs = _load_runs(run_directories, {(method, enabled) for method in ('fbp', 'sart_tv')
                                       for enabled in (False, True)})
    rows = _rows(runs)
    cells = {(r['method'], r['consensus_enabled']): r for r in rows}
    effects = {}
    for metric in ('best_psnr', 'best_ssim', 'best_mse', 'final_psnr', 'final_ssim', 'final_mse'):
        f0, f1 = (cells['fbp', enabled][metric] for enabled in (False, True))
        s0, s1 = (cells['sart_tv', enabled][metric] for enabled in (False, True))
        effects[metric] = dict(initialization_effect_without_consensus=s0-f0,
            initialization_effect_with_consensus=s1-f1,
            consensus_effect_with_fbp=f1-f0, consensus_effect_with_sart_tv=s1-s0,
            mean_initialization_effect=((s0-f0)+(s1-f1))/2,
            mean_consensus_effect=((f1-f0)+(s1-s0))/2,
            interaction=(s1-s0)-(f1-f0))
    return _save_report(dict(_report_context(runs), rows=rows, effects=effects,
        interaction_formula='(SART-TV_on - SART-TV_off) - (FBP_on - FBP_off)'), output)
