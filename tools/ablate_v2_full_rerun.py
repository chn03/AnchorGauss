"""User-authorized abdomen/6 full rerun: C0, C3, T4, M1, M2, M3.

One fresh execution per condition in a separate directory. Both warmups and
MedGemma inference are fresh. Reissuing run resumes the plan, skipping completed
conditions. Existing pinned experiment/training files are not modified.
Defaults to the local v2 config/data; historical results are optional.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as capacity
from tools import ablate_v2_transfer as transfer
from tools import ablate_v2_medgemma_tv as semantic

KIND = 'v2_abdomen6_authorized_full_rerun'
DEFAULT_SUITE = ROOT/'results/medgemma_v2_abdomen6_full_rerun_20261018'
BASE_NAMES = ('C0_native', 'W_fixed', 'W_growth_full', 'C3_growth_full', 'T4_growth_edge')
MEASURED = ('C0_native', 'C3_growth_full', 'T4_growth_edge', *semantic.ARMS)


def read_plan(root):
    root = Path(root).resolve()
    plan = json.loads((root/'rerun_manifest.json').read_text(encoding='utf-8'))
    if (plan.get('kind') != KIND or plan.get('scene') != 'abdomen' or plan.get('views') != 6
            or plan.get('seed') != 2027 or plan.get('conditions') != list(MEASURED)
            or plan.get('runner_sha256') != arch.digest(Path(__file__))):
        raise ValueError('Invalid abdomen/6 rerun plan or changed runner source')
    if plan.get('configuration_source', 'historical_suite') == 'historical_suite':
        if arch.digest(Path(plan['reference_suite'])/'manifest.json') != plan['reference_manifest_sha256']:
            raise ValueError('Historical configuration reference changed')
    elif plan['configuration_source'] == 'local_v2_config':
        if arch.digest(plan['base_config']) != plan['base_config_sha256']:
            raise ValueError('Local v2 input config changed since prepare')
    else:
        raise ValueError('Unknown rerun configuration source')
    return plan


def check_requested_inputs(args, plan):
    for key in ('reference_suite', 'base_config', 'data_path', 'model_path'):
        value = getattr(args, key, None)
        if value is not None and (not plan.get(key) or value.expanduser().resolve() != Path(plan[key])):
            raise ValueError(f'Existing rerun plan has a different {key}; use its recorded inputs')


def resolve_dataset(config, config_path, explicit=None):
    """Honor a valid declared path first; relocation must not choose ambiguous data."""
    if explicit is not None:
        dataset = explicit.expanduser().resolve()
        if not dataset.is_file():
            raise FileNotFoundError(f'--data-path does not exist: {dataset}')
        return dataset
    owner = next((p.parent for p in config_path.parents if p.name == 'configs'), config_path.parent)
    declared = Path(config['img_path']).expanduser()
    declared = (owner/declared).resolve()
    if declared.is_file():
        return declared
    relative = Path('data/strict_comparison_128x128x128/abdomen.npz')
    candidates = list(dict.fromkeys((p/relative).resolve() for p in (
        ROOT, ROOT.parent/'3DGR-CT', ROOT.parent)))
    found = [p for p in candidates if p.is_file()]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError('Multiple relocated abdomen datasets found; select --data-path explicitly:\n'
                         + '\n'.join(str(p) for p in found))
    raise FileNotFoundError('Abdomen data not found. Pass --data-path /actual/path/abdomen.npz. '
        'No old results/checkpoints are required. Checked:\n'
        + '\n'.join(str(p) for p in dict.fromkeys([declared, *candidates])))


def local_inputs(args, model_path):
    import numpy as np
    config_path = (getattr(args, 'base_config', None) or ROOT/'configs/abdomen_6.yaml').expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f'Local v2 config not found: {config_path}; pass --base-config /path/abdomen_6.yaml')
    base = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    if (not isinstance(base, dict) or base.get('data') != 'abdomen' or base.get('num_proj') != 6
            or base.get('acquisition_protocol') != 'unified_ct_v2'):
        raise ValueError('Local config must be abdomen/6 with acquisition_protocol=unified_ct_v2; pelvis excluded')
    dataset = resolve_dataset(base, config_path, getattr(args, 'data_path', None))
    with np.load(dataset, allow_pickle=False) as archive:
        if 'data' not in archive:
            raise ValueError(f'{dataset} needs a numeric 3D array named data')
        volume = archive['data']
        if (volume.dtype.kind not in 'fiu' or tuple(volume.shape) != tuple(base['img_size'])
                or not np.isfinite(volume).all() or volume.max() <= volume.min()):
            raise ValueError(f'{dataset}: expected finite, nonconstant data with shape {base["img_size"]}; '
                             f'got {volume.shape}, dtype={volume.dtype}')
    # The user supplied the historical V0 schedule explicitly: patience=20,
    # no density freeze at 5000. Preserve any EXPLICIT local config setting.
    defaults = {key: value for key, value in dict(early_stop_patience=20,
        freeze_densify_after_low_res=False).items() if key not in base}
    base.update(defaults)
    native = v2.make_configs(base, seed=2027, model_path=str(model_path), save_images=False)['V0_3dgr']
    native['img_path'] = v2.source_path(dataset)
    available = dict(C0_native=native, **capacity.make_configs(native))
    configs = {name: available[name] for name in BASE_NAMES}
    original = dict(source_sha256={}, external_sha256={str(config_path): arch.digest(config_path)},
        datasets=[dict(path=v2.source_path(dataset), sha256=arch.digest(dataset))],
        gradient_fraction=.1, protocol_root=v2.source_path(v2.PROTOCOL_ROOT),
        acquisition_protocol=v2.protocol_record())
    origin = dict(configuration_source='local_v2_config', reference_suite=None,
        base_config=str(config_path), base_config_sha256=arch.digest(config_path),
        data_path=str(dataset), defaulted_schedule=defaults)
    return original, configs, origin


def historical_inputs(reference):
    if not (reference/'manifest.json').is_file():
        raise FileNotFoundError(f'Explicit --reference-suite has no manifest: {reference}. '
            'On a new server, omit --reference-suite and use --base-config / --data-path instead.')
    original, _, _, _ = semantic.source_context(reference)
    configs = {}
    for name in BASE_NAMES:
        exp = capacity.unique(original, name)
        scope_check(exp)
        row = capacity.load_row(reference, original, exp)
        if row['status'] != 'complete':
            raise ValueError(f'Historical {name} is not complete and auditable')
        cfg = copy.deepcopy(capacity.read_config(reference, exp))
        if name in ('C3_growth_full', 'T4_growth_edge'):
            cfg['shared_prior_checkpoint_sha256'] = ''
        configs[name] = cfg
    origin = dict(configuration_source='historical_suite', reference_suite=str(reference),
        reference_manifest_sha256=arch.digest(reference/'manifest.json'))
    original = copy.deepcopy(original)
    original['external_sha256'][str(reference/'manifest.json')] = origin['reference_manifest_sha256']
    for name in BASE_NAMES:
        path = reference/capacity.unique(original, name)['config']
        original['external_sha256'][str(path)] = arch.digest(path)
    return original, configs, origin


def scope_check(exp):
    if (exp['scene'] != 'abdomen' or exp['views'] != 6 or exp['seed'] != 2027
            or exp['repeat'] != 1):
        raise ValueError('This authorized rerun is only abdomen/6, seed 2027, once per condition; pelvis excluded')


def verify_baseline(root):
    child = root/'baseline'
    manifest = transfer.verify(child)
    if (manifest.get('full_rerun_parent') != str(root)
            or len(manifest['experiments']) != len(BASE_NAMES)
            or {e['condition'] for e in manifest['experiments']} != set(BASE_NAMES)):
        raise ValueError('Baseline does not belong to this fresh rerun')
    for exp in manifest['experiments']:
        scope_check(exp)
        if exp.get('reused_directory'):
            raise ValueError('All baseline conditions must be new executions')
        for field in ('resume_checkpoint', 'frozen_volume_prior'):
            if exp.get(field) and child not in Path(exp[field]).resolve().parents:
                raise ValueError(f'Rerun must use its own new warmups/priors: {field}')
    return manifest


def prepare(args):
    root = args.suite.resolve()
    reference = getattr(args, 'reference_suite', None)
    if reference is not None and any(getattr(args, key, None) is not None for key in ('base_config', 'data_path')):
        raise ValueError('Use either --reference-suite or local --base-config/--data-path, not both')
    model_path = (args.model_path or ROOT/'models/medgemma-1.5-4b-it').expanduser().resolve()
    if root.exists():
        plan = read_plan(root)
        check_requested_inputs(args, plan)
        verify_baseline(root)
        print(f'SKIP prepared full rerun: {root}', flush=True)
        return plan
    original, configs, origin = (historical_inputs(reference.expanduser().resolve()) if reference is not None
                                 else local_inputs(args, model_path))
    plan = dict(version=1, kind=KIND, scene='abdomen', views=6, seed=2027,
        conditions=list(MEASURED), executions_per_condition=1,
        authorization='User explicitly requested all six conditions rerun on 2026-10-18',
        **origin,
        model_path=str(model_path), runner_sha256=arch.digest(Path(__file__)),
        fresh_warmups=True, fresh_medgemma_inference=True,
        c0_schedule={key: configs['C0_native'][key] for key in
                     ('early_stop_patience', 'freeze_densify_after_low_res', 'densify_until_iter', 'max_iter')},
        interpretation='Same seed, new execution; not an additional independent random seed')
    pins = dict(original['source_sha256'], **arch.source_hashes())
    for name in ('tools/ablate_v2_transfer.py', 'tools/ablate_v2_medgemma_tv.py',
                 'tools/offline_localize.py', 'tools/ablate_v2_full_rerun.py',
                 'tools/ablate_v2.py', 'tools/ablate_v2_capacity_tv.py', 'tools/v2_tv_common.py',
                 'models/gaussian_budget.py'):
        pins[name] = arch.digest(ROOT/name)
    for path in (*sorted(v2.PROTOCOL_ROOT.glob('*.py')), v2.PROTOCOL_ROOT/'unified_v2.json'):
        pins[v2.source_path(path)] = arch.digest(path)
    external = dict(original['external_sha256'])
    manifest = dict(version=1, kind='v2_growth_edge_transfer', scene='abdomen', views=6,
        seed=2027, repeats=1, steps=configs['C0_native']['max_iter'], fork_step=5000,
        gradient_fraction=original['gradient_fraction'], protocol_root=original['protocol_root'],
        acquisition_protocol=original['acquisition_protocol'], source_sha256=pins,
        datasets=copy.deepcopy(original['datasets']), external_sha256=external, experiments=[],
        full_rerun_parent=str(root), historical_configuration_reference=origin['reference_suite'],
        configuration_source=origin['configuration_source'],
        selection_scope='same_volume_gt_oracle_matched_evaluation_steps')
    child = root/'baseline'
    (child/'configs').mkdir(parents=True)
    for name, cfg in configs.items():
        path = child/'configs'/f'abdomen_v6_{name}_s2027.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        manifest['experiments'].append(dict(id=f'abdomen_v6_{name}', condition=name,
            scene='abdomen', views=6, seed=2027, repeat=1, parent=None,
            config=path.relative_to(child).as_posix(), config_sha256=arch.digest(path),
            expected_steps=5000 if name in transfer.WARMUPS else cfg['max_iter']))
    arch.dump_json(child/'manifest.json', manifest)
    arch.dump_json(root/'rerun_manifest.json', plan)
    print(f'Prepared fresh abdomen/6 rerun in {root}: six measured conditions, two new warmups.', flush=True)
    print('Historical results/checkpoints are not used as new results or training resumes.', flush=True)
    print(f'Config source: {origin["configuration_source"]}; data: {configs["C0_native"]["img_path"]}', flush=True)
    print(f'C0 schedule: {plan["c0_schedule"]}', flush=True)
    return plan


def verify_semantic(root):
    child = root/'medgemma'
    manifest = semantic.verify(child)
    if (manifest.get('full_rerun_parent') != str(root)
            or Path(manifest['source_suite']).resolve() != root/'baseline'):
        raise ValueError('MedGemma conditions must use this rerun baseline')
    source = verify_baseline(root)
    edge = capacity.unique(source, 'T4_growth_edge')
    for exp in manifest['experiments']:
        scope_check(exp)
        if (exp.get('reused_directory') or exp.get('resume_sha256') != edge['resume_sha256']
                or Path(exp['resume_checkpoint']).resolve() != Path(edge['resume_checkpoint']).resolve()):
            raise ValueError('MedGemma must branch from the new C3/T4 checkpoint')
    return manifest


def prepare_semantic(root, plan):
    """Build an explicitly authorized new execution without changing old duplicate guards.

    Even a bit-identical new warmup is permitted for this requested rerun. The
    execution directory is recorded separately from the scientific identity.
    Existing generic prepare continues to reject accidental duplicate suites.
    """
    child, source = root/'medgemma', root/'baseline'
    if child.exists():
        return verify_semantic(root)
    import numpy as np
    import torch
    from med_guidance.v2_medgemma_tv import reference_volume
    original, exps, rows, cfg = semantic.source_context(source)
    edge = exps['T4_growth_edge']
    scope_check(edge)
    prior = torch.load(edge['frozen_volume_prior'], map_location='cpu', weights_only=True)
    reference = reference_volume(prior)
    if list(reference.shape) != list(cfg['img_size']):
        raise ValueError('New T4 reference shape mismatch')
    inference = semantic.inference_config(cfg, plan['model_path'])
    external = dict(original['external_sha256'])
    for path in [source/'manifest.json'] + [source/e['config'] for e in exps.values()] + [
            Path(row['directory'])/'train_log.jsonl' for row in rows.values()]:
        external[str(path)] = arch.digest(path)
    manifest = dict(version=1, kind=semantic.KIND, source_suite=str(source),
        scene='abdomen', views=6, seed=2027, repeats=1, steps=cfg['max_iter'], fork_step=5000,
        gradient_fraction=original['gradient_fraction'], semantic_strength=.25,
        experiment_identity=dict(scene='abdomen', views=6, seed=2027, repeat=1,
            growth_checkpoint_sha256=edge['resume_sha256'], edge_prior_sha256=edge['frozen_volume_prior_sha256'],
            design_version=1, strength=.25),
        full_rerun_parent=str(root), authorized_reexecution=True,
        protocol_root=original['protocol_root'], acquisition_protocol=original['acquisition_protocol'],
        datasets=copy.deepcopy(original['datasets']), source_sha256=copy.deepcopy(original['source_sha256']),
        external_sha256=external, experiments=[], artifact_sha256={}, prior_binding_complete=False,
        inference_config='inference.yaml', inference_status='not_run')
    (child/'configs').mkdir(parents=True)
    for name, variant in semantic.ARMS.items():
        path = child/'configs'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        manifest['experiments'].append(dict(id=f'abdomen_v6_{name}', condition=name,
            semantic_variant=variant, scene='abdomen', views=6, seed=2027, repeat=1,
            parent='T4_growth_edge', config=path.relative_to(child).as_posix(),
            config_sha256=arch.digest(path), expected_steps=cfg['max_iter'], fork_step=5000,
            resume_checkpoint=edge['resume_checkpoint'], resume_sha256=edge['resume_sha256'],
            prior_reference_checkpoint_sha256=edge['prior_reference_checkpoint_sha256']))
    config_path = child/'inference.yaml'
    config_path.write_text(yaml.safe_dump(inference, sort_keys=False), encoding='utf-8')
    snapshot = child/'snapshot'
    snapshot.mkdir()
    np.save(snapshot/'intermediate_volume.npy', reference.numpy(), allow_pickle=False)
    arch.dump_json(snapshot/'snapshot.json', dict(source='current_gaussian_reconstruction',
        axis_order='zyx', shape=list(reference.shape), step=5000,
        reference_kind='new_rerun_fixed_300k_T4_reference',
        checkpoint_sha256=edge['prior_reference_checkpoint_sha256'],
        edge_prior_sha256=edge['frozen_volume_prior_sha256'],
        reconstruction='inverse saved affine normalization of new warmup reference; no GT input'))
    for path in (config_path, snapshot/'intermediate_volume.npy', snapshot/'snapshot.json'):
        manifest['artifact_sha256'][path.relative_to(child).as_posix()] = arch.digest(path)
    arch.dump_json(child/'manifest.json', manifest)
    print('Prepared M1/M2/M3 from this rerun\'s new checkpoint; new offline inference is pending.', flush=True)
    return verify_semantic(root)


def report(root):
    root = Path(root).resolve()
    plan = read_plan(root)
    verify_baseline(root)
    base = transfer.report(root/'baseline')
    rows = {r['condition']: r for r in base['rows'] if r['condition'] in MEASURED}
    comparisons = list(base['comparisons'])
    if (root/'medgemma').exists():
        verify_semantic(root)
        med = semantic.report(root/'medgemma')
        rows.update({r['condition']: r for r in med['rows'] if r['condition'] in semantic.ARMS})
        comparisons += med['comparisons']
    for name in semantic.ARMS:
        rows.setdefault(name, dict(condition=name, status='waiting_for_new_baseline'))
    ordered = [rows[name] for name in MEASURED]
    result = dict(scene='abdomen', views=6, seed=2027, rows=ordered, comparisons=comparisons,
        warmups=[r for r in base['rows'] if r['condition'] in transfer.WARMUPS],
        authorized_full_rerun=True, historical_results_merged=False,
        execution_scope='Each condition once in this new suite; same seed as historical runs',
        selection_scope='GT-oracle PSNR best on common evaluation steps; SSIM at PSNR-selected step',
        all_complete=all(r['status'] == 'complete' for r in ordered), plan=plan)
    arch.dump_json(root/'full_rerun_report.json', result)
    summary = []
    for row in ordered:
        best = row.get('whole_best') or {}
        summary.append(dict(condition=row['condition'], status=row['status'], best_step=best.get('step'),
            psnr=best.get(arch.METRICS[0]), ssim=best.get(arch.METRICS[1]), mse=best.get(arch.METRICS[2])))
    with (root/'full_rerun_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Full rerun all complete: {result["all_complete"]}; summary: {root / "full_rerun_summary.csv"}', flush=True)
    return result


def run(args):
    root = args.suite.resolve()
    if not root.exists():
        prepare(args)
    plan = read_plan(root)
    check_requested_inputs(args, plan)
    manifest = verify_baseline(root)
    gpus = arch.resolve_gpus(args)
    if args.cpu_threads_per_worker < 1:
        raise ValueError('CPU threads per worker must be positive')
    if args.dry_run:
        print('PLAN: new W_fixed + W_growth_full, new C3/T4/C0, new inference, new M1/M2/M3.')
        print(f'Root: {root}; GPUs: {gpus}; existing completed conditions in THIS suite will be skipped.')
        return
    lock = root/'active_full_rerun.lock'
    with lock.open('x', encoding='utf-8') as stream:
        import os
        stream.write(str(os.getpid()))
    try:
        statuses = [capacity.load_row(root/'baseline', manifest, exp)['status'] for exp in manifest['experiments']]
        if not all(status == 'complete' for status in statuses):
            transfer.run(SimpleNamespace(suite=root/'baseline', phase='all', dry_run=False, gpus=gpus,
                workers_per_gpu=1, cpu_threads_per_worker=args.cpu_threads_per_worker,
                wandb_mode=args.wandb_mode, wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity, retry=False))
        manifest = verify_baseline(root)
        if any(capacity.load_row(root/'baseline', manifest, exp)['status'] != 'complete'
               for exp in manifest['experiments']):
            raise ValueError('All new baseline/warmup runs must pass audit before MedGemma')
        prepare_semantic(root, plan)
        semantic.run(SimpleNamespace(suite=root/'medgemma', phase='all', dry_run=False, gpus=gpus,
            cpu_threads_per_worker=args.cpu_threads_per_worker, wandb_mode=args.wandb_mode,
            wandb_project=args.wandb_project, wandb_entity=args.wandb_entity))
        report(root)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run', 'report'):
        p = sub.add_parser(command)
        p.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
        if command != 'report':
            p.add_argument('--reference-suite', type=Path,
                help='Optional historical completed suite; omitted by default on a new server')
            p.add_argument('--base-config', type=Path,
                help='Local v2 abdomen/6 config (default: project configs/abdomen_6.yaml)')
            p.add_argument('--data-path', type=Path,
                help='Actual abdomen.npz path on this server; overrides the local config img_path')
            p.add_argument('--model-path', type=Path)
        if command == 'run':
            p.add_argument('--gpus', nargs='+', default=['0', '1'])
            p.add_argument('--cpu-threads-per-worker', type=int, default=1)
            p.add_argument('--wandb-mode', choices=('offline', 'disabled', 'online'), default='online')
            p.add_argument('--wandb-project', default='3dgr-v2-abdomen6-full-rerun')
            p.add_argument('--wandb-entity', default='3dgr')
            p.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'report':
        report(args.suite)
    else:
        run(args)


if __name__ == '__main__':
    main()
