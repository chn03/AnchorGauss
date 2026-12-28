"""Add three tissue-TV continuations to a completed v2 C3/T4 suite, once each.

Only new priors/configurations are created; all existing training code is reused.
No warmup, C0, C3, T4 or pelvis experiment is scheduled.
"""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as capacity
from tools import ablate_v2_transfer as transfer

KIND = 'v2_medgemma_edge_tv'
SCENES = ('abdomen', 'chest', 'foot', 'head', 'jaw')
ARMS = dict(M1_medgemma='medgemma', M2_swapped='swapped', M3_intensity='intensity')
DEFAULT_SOURCE = ROOT/'results/medgemma_v2_capacity_tv_s2027'
DEFAULT_SUITE = ROOT/'results/medgemma_v2_medgemma_tv_abdomen6_s2027'


def source_context(source):
    source = Path(source).resolve()
    kind = arch.read_manifest(source).get('kind')
    if kind == 'v2_capacity_tv':
        original = capacity.verify(source)
    elif kind == 'v2_growth_edge_transfer':
        original = transfer.verify(source)
    else:
        raise ValueError('Source must be a completed v2 capacity-TV or single-scene transfer suite')
    exps = {name: capacity.unique(original, name)
            for name in ('C3_growth_full', 'T4_growth_edge', 'W_fixed', 'W_growth_full')}
    edge_exp = exps['T4_growth_edge']
    if edge_exp['scene'] not in SCENES or edge_exp['views'] != 6 or edge_exp['repeat'] != 1:
        raise ValueError('Only single-run 6-view abdomen/chest/foot/head/jaw; pelvis is excluded')
    rows = {name: capacity.load_row(source, original, exp) for name, exp in exps.items()}
    for name, row in rows.items():
        if row['status'] != 'complete':
            raise ValueError(f'Source {name} must be complete and auditable: {row.get("audit_errors", row["status"])}')
    if (not edge_exp.get('resume_sha256') or edge_exp['resume_sha256'] != exps['C3_growth_full'].get('resume_sha256')
            or edge_exp.get('fork_step') != 5000):
        raise ValueError('C3 and T4 must share the exact 5000-step growth fork')
    cfg = capacity.read_config(source, edge_exp)
    if (cfg.get('early_stop_patience') != 0 or cfg.get('frozen_regularization_mode') != 'structure'
            or cfg.get('med_guidance', {}).get('enabled') or cfg.get('growth_comparison_initialization') != 'full'):
        raise ValueError('Expected completed full-FBP growth T4 with frozen edge TV only')
    return original, exps, rows, cfg


def inference_config(cfg, model_path):
    from med_guidance.guidance_config import GuidanceConfig
    result = copy.deepcopy(cfg)
    result['med_guidance'].update(enabled=True, semantic_enabled=True,
        model_path=str(Path(model_path).resolve()), medgemma_device='cuda:0',
        semantic_task='tissue_grid', semantic_fusion='tissue_grid',
        semantic_input_mode='relative_multicontrast', semantic_axis_mode='axial_context',
        semantic_context_radius=1, semantic_allowed_structures=['bone', 'soft_tissue'],
        semantic_min_adjacent_support=2, semantic_update_iters=[5000],
        tissue_grid_size=8, tissue_query_mode='single_patch', single_patch_display='full_range',
        tissue_patch_selection='tail_diverse', tissue_patch_max_cells=16,
        tissue_prior_use='regularization', regularization_mode='none',
        semantic_reference_cache='', roi_min_confidence=.6, max_new_tokens=1024,
        slice_stride=16, model_python='', model_lifecycle='load_on_demand')
    GuidanceConfig.from_dict(result['med_guidance'])
    return result


def reject_duplicate(target, identity):
    roots = {ROOT/'results', target.parent}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob('manifest.json'):
            if path.parent.resolve() == target:
                continue
            try:
                old = arch.read_manifest(path.parent)
            except (OSError, ValueError):
                continue
            if old.get('kind') == KIND and old.get('experiment_identity') == identity:
                raise ValueError(f'These conditions are already prepared in {path.parent}; use that suite, no duplicate')


def prepare(args):
    import numpy as np
    import torch
    from med_guidance.v2_medgemma_tv import reference_volume
    suite, source = args.suite.resolve(), args.source_suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use run/report for the existing suite: {suite}')
    original, exps, rows, cfg = source_context(source)
    edge = exps['T4_growth_edge']
    identity = dict(scene=edge['scene'], views=6, seed=edge['seed'], repeat=1,
        growth_checkpoint_sha256=edge['resume_sha256'], edge_prior_sha256=edge['frozen_volume_prior_sha256'],
        design_version=1, strength=.25)
    reject_duplicate(suite, identity)
    prior = torch.load(edge['frozen_volume_prior'], map_location='cpu', weights_only=True)
    reference = reference_volume(prior)
    if list(reference.shape) != list(cfg['img_size']):
        raise ValueError('Saved reference shape differs from T4 training grid')
    infer_cfg = inference_config(cfg, args.model_path)
    pins = dict(original['source_sha256'], **arch.source_hashes())
    for name in ('tools/ablate_v2_medgemma_tv.py', 'tools/offline_localize.py'):
        pins[name] = arch.digest(ROOT/name)
    external = dict(original['external_sha256'])
    for path in [source/'manifest.json'] + [source/e['config'] for e in exps.values()] + [
            Path(r['directory'])/'train_log.jsonl' for r in rows.values()]:
        external[str(path)] = arch.digest(path)
    manifest = dict(version=1, kind=KIND, source_suite=str(source), scene=edge['scene'],
        views=6, seed=edge['seed'], repeats=1, steps=cfg['max_iter'], fork_step=5000,
        gradient_fraction=original['gradient_fraction'], semantic_strength=.25,
        experiment_identity=identity, protocol_root=original['protocol_root'],
        acquisition_protocol=original['acquisition_protocol'], datasets=original['datasets'],
        source_sha256=pins, external_sha256=external, experiments=[],
        artifact_sha256={}, prior_binding_complete=False,
        inference_config='inference.yaml', inference_status='not_run')
    (suite/'configs').mkdir(parents=True)
    for name, variant in ARMS.items():
        path = suite/'configs'/f'{name}.yaml'
        # Exact T4 config: semantic intervention enters exclusively through a pinned prior.
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp = dict(id=f'{edge["scene"]}_v6_{name}', condition=name, semantic_variant=variant,
            scene=edge['scene'], views=6, seed=edge['seed'], repeat=1, parent='T4_growth_edge',
            config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path),
            expected_steps=cfg['max_iter'], fork_step=5000,
            resume_checkpoint=edge['resume_checkpoint'], resume_sha256=edge['resume_sha256'],
            prior_reference_checkpoint_sha256=edge['prior_reference_checkpoint_sha256'])
        manifest['experiments'].append(exp)
    infer_path = suite/manifest['inference_config']
    infer_path.write_text(yaml.safe_dump(infer_cfg, sort_keys=False), encoding='utf-8')
    snapshot = suite/'snapshot'
    snapshot.mkdir()
    np.save(snapshot/'intermediate_volume.npy', reference.numpy(), allow_pickle=False)
    arch.dump_json(snapshot/'snapshot.json', dict(source='current_gaussian_reconstruction',
        axis_order='zyx', shape=list(reference.shape), step=5000,
        reference_kind='existing_fixed_300k_T4_reference',
        checkpoint_sha256=edge['prior_reference_checkpoint_sha256'],
        edge_prior_sha256=edge['frozen_volume_prior_sha256'],
        reconstruction='inverse saved affine normalization of frozen float reference; no GT input'))
    for path in (infer_path, snapshot/'intermediate_volume.npy', snapshot/'snapshot.json'):
        manifest['artifact_sha256'][path.relative_to(suite).as_posix()] = arch.digest(path)
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {edge["scene"]}/6 seed={edge["seed"]}: three NEW continuations from step 5000.')
    print('Reuse C3/T4 and both existing warmups. One offline MedGemma inference pass; no training started.')


def verify(suite):
    suite = Path(suite).resolve()
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != KIND or manifest.get('scene') not in SCENES
            or manifest['acquisition_protocol'] != v2.protocol_record()
            or (ROOT/manifest['protocol_root']).resolve() != v2.PROTOCOL_ROOT):
        raise ValueError('Not a supported v2 MedGemma-TV suite (pelvis excluded)')
    arch.verify_suite(suite, manifest)
    for path, expected in manifest['external_sha256'].items():
        if arch.digest(path) != expected:
            raise ValueError(f'Source artifact changed: {path}')
    for path, expected in manifest['artifact_sha256'].items():
        if arch.digest(suite/path) != expected:
            raise ValueError(f'Prepared semantic evidence changed: {path}')
    if set(e['condition'] for e in manifest['experiments']) != set(ARMS) or len(manifest['experiments']) != 3:
        raise ValueError('This design has exactly three new conditions, each once')
    return manifest


def model_fingerprint(path):
    """Hash local weights and processor inputs once, using bounded memory."""
    from med_guidance.frozen_volume_regularizer import file_digest
    path = Path(path)
    if not (path/'config.json').is_file():
        raise FileNotFoundError(f'Local MedGemma config not found: {path}')
    files = sorted(p for p in path.rglob('*') if p.is_file() and '.cache' not in p.parts
                   and p.suffix in ('.json', '.safetensors', '.bin', '.model', '.txt', '.jinja', '.jinja2'))
    if not any(p.suffix in ('.safetensors', '.bin') for p in files):
        raise FileNotFoundError(f'Local MedGemma weights not found: {path}')
    return {p.relative_to(path).as_posix(): file_digest(p) for p in files}


def infer(suite, manifest, gpu):
    if manifest['inference_status'] == 'complete':
        return
    output, receipt_path = suite/'localization', suite/'inference_result.json'
    if receipt_path.exists() or output.exists():
        raise RuntimeError(f'Prior inference attempt exists: {receipt_path}. Inspect saved raw answers; automatic rerun is disabled.')
    config = yaml.safe_load((suite/manifest['inference_config']).read_text(encoding='utf-8'))
    print('Hashing local MedGemma weights; inference uses only the saved T4 reference.', flush=True)
    fingerprint = model_fingerprint(config['med_guidance']['model_path'])
    arch.dump_json(suite/'model_sha256.json', fingerprint)
    command = [sys.executable, str(ROOT/'tools/offline_localize.py'),
        '--snapshot-dir', str(suite/'snapshot'), '--config', str(suite/manifest['inference_config']),
        '--output', str(output), '--save-images']
    receipt = dict(status='running', command=command, physical_gpu=gpu)
    arch.dump_json(receipt_path, receipt)
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED=str(manifest['seed']),
                   PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (suite/'inference_console.log').open('w', encoding='utf-8') as log:
            print(f'MedGemma inference on GPU {gpu}; log: {suite / "inference_console.log"}', flush=True)
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        import numpy as np
        import torch
        from med_guidance.guidance_config import GuidanceConfig
        from med_guidance.v2_medgemma_tv import tissue_support
        original = arch.read_manifest(Path(manifest['source_suite']))
        edge = capacity.unique(original, 'T4_growth_edge')
        prior = torch.load(edge['frozen_volume_prior'], map_location='cpu', weights_only=True)
        tissue = torch.from_numpy(np.load(output/'tissue_volume.npy', allow_pickle=False))
        tissue_support(prior, tissue, 'medgemma', GuidanceConfig.from_dict(config['med_guidance']))
        receipt['status'] = 'complete'
        arch.dump_json(receipt_path, receipt)
        for path in [suite/'model_sha256.json', receipt_path] + sorted(p for p in output.rglob('*') if p.is_file()):
            manifest['artifact_sha256'][path.relative_to(suite).as_posix()] = arch.digest(path)
        manifest['inference_status'] = 'complete'
        arch.dump_json(suite/'manifest.json', manifest)
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        arch.dump_json(receipt_path, receipt)
        raise RuntimeError(f'MedGemma prior is not ready; no training was launched. Inspect {suite / "inference_console.log"}') from exc


def bind_priors(suite, manifest):
    if manifest['prior_binding_complete']:
        return
    if manifest['inference_status'] != 'complete':
        raise ValueError('Complete and validate offline inference first')
    import numpy as np
    import torch
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.frozen_volume_regularizer import save_bundle
    from med_guidance.v2_medgemma_tv import derive_bundle, tissue_support
    config = yaml.safe_load((suite/manifest['inference_config']).read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(config['med_guidance'])
    tissue_path = suite/'localization/tissue_volume.npy'
    predicted = torch.from_numpy(np.load(tissue_path, allow_pickle=False))
    source = arch.read_manifest(Path(manifest['source_suite']))
    edge = capacity.unique(source, 'T4_growth_edge')
    prior = torch.load(edge['frozen_volume_prior'], map_location='cpu', weights_only=True)
    provenance = dict(tissue_volume_sha256=arch.digest(tissue_path),
        raw_output_sha256=arch.digest(suite/'localization/medgemma_raw.json'),
        inference_config_sha256=arch.digest(suite/manifest['inference_config']),
        model_manifest_sha256=arch.digest(suite/'model_sha256.json'))
    for exp in manifest['experiments']:
        variant = exp['semantic_variant']
        support = tissue_support(prior, predicted, variant, guidance)
        bundle = derive_bundle(prior, edge['frozen_volume_prior_sha256'], support,
                               variant, manifest['semantic_strength'], provenance)
        path = suite/'priors'/f'{exp["condition"]}.pt'
        if path.exists():
            # Recover an interrupted *preparation* without repeating inference or training.
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['metadata'] != bundle['metadata'] or saved['calibration'] != bundle['calibration']:
                raise ValueError(f'Incomplete preparation contains a different prior: {path}')
            for a, b in zip(saved['weights']['structure'], bundle['weights']['structure']):
                if not torch.equal(a, b):
                    raise ValueError(f'Incomplete preparation contains different weights: {path}')
        else:
            save_bundle(path, bundle)
        exp.update(frozen_volume_prior=str(path), frozen_volume_prior_sha256=arch.digest(path),
                   tissue_support_sha256=bundle['metadata']['tissue_support_sha256'])
        manifest['artifact_sha256'][path.relative_to(suite).as_posix()] = arch.digest(path)
    manifest['prior_binding_complete'] = True
    arch.dump_json(suite/'manifest.json', manifest)


def load_row(suite, manifest, exp):
    row = capacity.load_row(suite, manifest, exp)
    if row['status'] != 'complete':
        return row
    evidence = row['evidence']
    expected = dict(prior_sha256=exp.get('frozen_volume_prior_sha256'),
        checkpoint_sha256=exp['prior_reference_checkpoint_sha256'], checkpoint_step=5000,
        training_fork_sha256=exp['resume_sha256'], projection_loss_normalization='voxel',
        acquisition_protocol=manifest['acquisition_protocol'], mode='structure',
        component_variant='medgemma_edge_' + exp['semantic_variant'],
        tissue_support_sha256=exp.get('tissue_support_sha256'), semantic_strength=manifest['semantic_strength'])
    for key, wanted in expected.items():
        if evidence.get(key) != wanted:
            row['audit_errors'].append('semantic_TV_evidence_mismatch:' + key)
    fraction = (evidence.get('calibration') or {}).get('actual_reference_gradient_fraction', float('nan'))
    if not math.isclose(fraction, manifest['gradient_fraction'], rel_tol=1e-6):
        row['audit_errors'].append('TV_gradient_fraction_mismatch')
    if not any(r.get('train/regularization_loss', 0) > 0
               for r in arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')):
        row['audit_errors'].append('TV_not_applied')
    if row['audit_errors']:
        row['status'] = 'invalid'
    return row


def report(suite):
    suite = Path(suite).resolve()
    manifest = verify(suite)
    _, _, old_rows, _ = source_context(Path(manifest['source_suite']))
    warmup = old_rows['W_growth_full']
    rows = [old_rows[name] for name in ('C3_growth_full', 'T4_growth_edge')]
    rows += [load_row(suite, manifest, exp) for exp in manifest['experiments']]
    for row in rows:
        row.update(capacity.history_metrics(row, warmup))
    index = {r['condition']: r for r in rows}
    comparisons = []
    for child, parent in [(name, 'T4_growth_edge') for name in ARMS] + [
            ('M1_medgemma', 'M2_swapped'), ('M1_medgemma', 'M3_intensity')]:
        if index[child]['status'] == index[parent]['status'] == 'complete':
            comparisons.append(capacity.compare_history(index[child], index[parent]))
    payload = dict(scene=manifest['scene'], views=6, seed=manifest['seed'], rows=rows,
        comparisons=comparisons, inference_status=manifest['inference_status'],
        shared_growth_checkpoint_sha256=manifest['experiment_identity']['growth_checkpoint_sha256'],
        selection_scope='GT-oracle PSNR-best on common evaluation steps; SSIM at that same selected step',
        repeated_runs=False, all_complete=all(r['status'] == 'complete' for r in rows))
    arch.dump_json(suite/'medgemma_tv_report.json', payload)
    summary = []
    for row in rows:
        best = row.get('whole_best') or {}
        summary.append(dict(condition=row['condition'], status=row['status'], best_step=best.get('step'),
            psnr=best.get(arch.METRICS[0]), ssim=best.get(arch.METRICS[1]), mse=best.get(arch.METRICS[2])))
    with (suite/'medgemma_tv_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(f'{row["condition"]}: {row["status"]}, PSNR={row["psnr"]}, SSIM={row["ssim"]}, step={row["best_step"]}')
    for pair in comparisons:
        delta = pair['delta_common_best'] or {}
        final = pair['delta_fixed_steps'].get(str(pair['common_end_step']), {})
        print(f'{pair["child"]} - {pair["parent"]}: common end={pair["common_end_step"]}, '
              f'best PSNR delta={delta.get(arch.METRICS[0])}, SSIM delta={delta.get(arch.METRICS[1])}, '
              f'final-step PSNR delta={final.get(arch.METRICS[0])}')
    return payload


def run(args):
    suite = args.suite.resolve()
    manifest = verify(suite)
    gpus = arch.resolve_gpus(args)
    if args.dry_run:
        print(f'Dry run: reuse {manifest["source_suite"]}; inference GPU={gpus[0]}; NEW conditions={list(ARMS)}')
        print('No model loaded, no inference, no training; completed conditions will be skipped.')
        return
    lock = suite/'active_run.lock'
    # A crash deliberately leaves the lock: inspect running processes before removing it.
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        infer(suite, manifest, gpus[0])
        bind_priors(suite, manifest)
        manifest = verify(suite)
        if args.phase == 'all':
            training = SimpleNamespace(**vars(args))
            training.original_root, training.defer_report, training.retry = None, True, False
            training.workers_per_gpu = 1
            training.ids = [e['id'] for e in manifest['experiments']]
            arch.run(training)
        report(suite)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--source-suite', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    p.add_argument('--model-path', type=Path, default=ROOT/'models/medgemma-1.5-4b-it')
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    r.add_argument('--gpus', nargs='+', default=['0'])
    r.add_argument('--phase', choices=('all', 'prior'), default='all')
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=('offline', 'disabled', 'online'), default='offline')
    r.add_argument('--wandb-project', default='3dgr-v2-medgemma-tv')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'report':
        report(args.suite)
    else:
        run(args)


if __name__ == '__main__':
    main()
