"""Supplement N3 with gradient-edge TV and confidence/direction ablations.

Reuse completed N1/N3 controls and their common forks. Only three new branches
per repeat are trained. Existing N-suite files and runtime code are unchanged.
"""
import argparse
import copy
import math
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_mainline as mainline

ARMS = dict(D0_uniform_tv='uniform', D1_gradient_edge_tv='gradient_edge',
            D2_no_confidence_tv='no_confidence', D3_no_direction_tv='no_direction',
            D4_full_structure_tv='structure')
REUSED = dict(D0_uniform_tv='N1_uniform_tv', D4_full_structure_tv='N3_structure_tv')
NEW_ARMS = [name for name in ARMS if name not in REUSED]
COMPARISONS = [('D1_gradient_edge_tv', 'D0_uniform_tv'),
    ('D4_full_structure_tv', 'D1_gradient_edge_tv'),
    ('D4_full_structure_tv', 'D2_no_confidence_tv'),
    ('D4_full_structure_tv', 'D3_no_direction_tv'),
    ('D4_full_structure_tv', 'D0_uniform_tv')]
COMMON_KEYS = ('checkpoint_sha256', 'checkpoint_step', 'gaussian_count',
    'reference_sha256', 'normalization', 'feature_hashes', 'data_gradient_norm',
    'gradient_fraction', 'gradient_match_scope')


def load_row(suite, exp, count):
    row = dict(exp, status='not_run')
    receipt = arch.latest_receipt(suite, exp)
    if not receipt:
        return row
    row['status'] = receipt['status']
    if not receipt.get('run_directory'):
        return row
    directory = (suite / receipt['run_directory']).resolve()
    if exp.get('reused_directory') and str(directory) != exp['reused_directory']:
        raise ValueError('Reused control receipt points to a different directory')
    row.update(arch.collect_run(directory, exp['expected_steps']))
    if receipt.get('exit_code') != 0:
        row['status'] = 'failed'
    records = arch.read_jsonl(directory / 'train_log.jsonl')
    evidence = [r for r in records if r.get('event') == 'frozen_regularization']
    guards = [r for r in records if r.get('event') == 'fixed_budget_verified']
    tests = [r for r in records if r.get('event') == 'test']
    row.update(evidence=evidence[-1] if evidence else {}, count_guard=guards[-1] if guards else {},
        count_violations=sum(r.get('test/gaussian_count') != count for r in tests) if tests else None,
        regularization_logs=sum(r.get('train/regularization_loss', 0) > 0 for r in records))
    return row


def check_row(row, common, prior_sha256, variant=None):
    guard = row.get('count_guard', {})
    if (row['status'] != 'complete' or row.get('latest_step') != row['expected_steps']
            or row.get('stopped_iteration') != row['expected_steps']
            or guard.get('gaussian_count') != common['gaussian_count']
            or guard.get('global_step') != row['expected_steps']
            or guard.get('checks') != row['expected_steps']-common['checkpoint_step']
            or guard.get('density_control') is not False or row.get('count_violations') != 0
            or not row.get('regularization_logs')):
        raise ValueError(f'{row["id"]}: need a completed exact-budget regularized run with execution evidence')
    evidence = row.get('evidence', {})
    if any(evidence.get(k) != common[k] for k in COMMON_KEYS):
        raise ValueError(f'{row["id"]}: common fork/float features/normalization/calibration differ')
    if evidence.get('prior_sha256') != prior_sha256 or evidence.get('component_variant') != variant:
        raise ValueError(f'{row["id"]}: wrong weight bundle or component variant')
    expected_mode = 'uniform' if row['condition'] in ('N1_uniform_tv', 'D0_uniform_tv') else 'structure'
    coefficient = evidence.get('coefficient', 0)
    if evidence.get('mode') != expected_mode or not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError(f'{row["id"]}: wrong runtime regularization mode/coefficient')
    fraction = evidence.get('calibration', {}).get('actual_reference_gradient_fraction', float('nan'))
    if not math.isclose(fraction, common['gradient_fraction'], rel_tol=1e-6):
        raise ValueError(f'{row["id"]}: initial gradient budget differs')


def prepare(args):
    import torch
    from med_guidance.frozen_volume_regularizer import save_bundle, validate_fixed_config
    from med_guidance.regularization_components import derive_bundle, validate_source
    suite, source = args.suite.resolve(), args.source_suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite: {suite}')
    if args.cpu_threads < 1:
        raise ValueError('--cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    original = arch.read_manifest(source)
    if original.get('kind') != 'frozen_regularization' or original.get('gaussian_count') != 300000:
        raise ValueError('Source must be the exact-300000 N-suite')
    arch.verify_suite(source, original)
    pins = {}

    def pin(path):
        path = path.resolve()
        pins[str(path)] = arch.digest(path)
        return pins[str(path)]

    pin(source / 'manifest.json')
    plans = []
    for repeat in range(1, original['repeats'] + 1):
        controls = {}
        for condition in REUSED.values():
            matches = [e for e in original['experiments']
                       if e['repeat'] == repeat and e['condition'] == condition]
            if len(matches) != 1:
                raise ValueError(f'Missing/duplicate completed control: {condition} r{repeat}')
            exp = matches[0]
            if (exp['scene'] != 'abdomen' or exp['views'] != 6
                    or exp['expected_steps'] != original['steps']):
                raise ValueError('Expected completed abdomen six-view N1/N3 controls')
            config = yaml.safe_load((source / exp['config']).read_text(encoding='utf-8-sig'))
            if validate_fixed_config(config) != 300000 or config['max_iter'] != original['steps']:
                raise ValueError('Control count/protocol differs from N-suite')
            controls[condition] = (exp, config)
            pin(source / exp['config'])
        uniform, complete = controls['N1_uniform_tv'], controls['N3_structure_tv']
        u_cfg, s_cfg = copy.deepcopy(uniform[1]), copy.deepcopy(complete[1])
        if u_cfg.pop('frozen_regularization_mode') != 'uniform' or s_cfg.pop('frozen_regularization_mode') != 'structure':
            raise ValueError('N1/N3 configurations have unexpected modes')
        if u_cfg != s_cfg or uniform[0]['seed'] != complete[0]['seed']:
            raise ValueError('N1/N3 controls must differ only in frozen_regularization_mode')
        exp = complete[0]
        checkpoint, prior = Path(exp['resume_checkpoint']), Path(exp['frozen_volume_prior'])
        checkpoint_sha, prior_sha = pin(checkpoint), pin(prior)
        if checkpoint_sha != exp['resume_sha256'] or prior_sha != exp['frozen_volume_prior_sha256']:
            raise ValueError('Source checkpoint/prior changed after training')
        bundle = torch.load(prior, map_location='cpu', weights_only=True)
        validate_source(bundle)
        common = {k: bundle['metadata'][k] for k in COMMON_KEYS}
        if (common['checkpoint_sha256'] != checkpoint_sha
                or common['checkpoint_step'] != original['fork_step']
                or common['gaussian_count'] != original['gaussian_count']):
            raise ValueError('Source prior does not match the common fork')
        for condition, (control, config) in controls.items():
            if (control.get('resume_sha256') != checkpoint_sha
                    or control.get('frozen_volume_prior_sha256') != prior_sha
                    or control.get('fork_step') != common['checkpoint_step']):
                raise ValueError('Controls did not use the same checkpoint and frozen prior')
            row = load_row(source, control, 300000)
            check_row(row, common, prior_sha)
            if config['frozen_gradient_fraction'] != common['gradient_fraction']:
                raise ValueError('Control config and prior gradient fraction differ')
            pin(Path(row['directory']) / 'train_log.jsonl')
            receipt_path = sorted((source/'runs'/f'{control["id"]}_s{control["seed"]}').glob('attempt_*/result.json'))[-1]
            pin(receipt_path)
        plans.append(dict(repeat=repeat, controls=controls, common=common,
            checkpoint=str(checkpoint.resolve()), prior=str(prior.resolve()), prior_sha=prior_sha))
        del bundle
    # Only create outputs after all completed controls and source inputs pass.
    manifest = dict(version=1, kind='structure_components', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        source_suite=str(source), external_sha256=pins, source_sha256=arch.source_hashes(),
        datasets=copy.deepcopy(original['datasets']), repeats=original['repeats'], seeds=original['seeds'],
        steps=original['steps'], fork_step=original['fork_step'], gaussian_count=300000,
        selection_scope='same_volume_gt_oracle_after_common_fork', experiments=[])
    for name in ('tools/ablate_structure_components.py', 'tools/ablate_mainline.py'):
        manifest['source_sha256'][name] = arch.digest(ROOT / name)
    (suite / 'configs').mkdir(parents=True)
    for plan in plans:
        repeat, common = plan['repeat'], plan['common']
        bundle = torch.load(plan['prior'], map_location='cpu', weights_only=True)
        for name, variant in ARMS.items():
            origin = REUSED.get(name, 'N3_structure_tv')
            control, template = plan['controls'][origin]
            config = copy.deepcopy(template)
            prior, prior_sha = plan['prior'], plan['prior_sha']
            if name not in REUSED:
                config['frozen_regularization_variant'] = variant
                derived = derive_bundle(bundle, plan['prior_sha'], variant)
                path = suite / 'frozen_priors' / f'r{repeat:02d}_{variant}.pt'
                save_bundle(path, derived)
                prior, prior_sha = str(path), arch.digest(path)
                del derived
            ident = f'abdomen_v6_{name}_r{repeat:02d}'
            path = suite / 'configs' / f'{ident}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            exp = dict(id=ident, condition=name, repeat=repeat, seed=control['seed'], scene='abdomen', views=6,
                config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path), parent=None,
                expected_steps=manifest['steps'], fork_step=manifest['fork_step'],
                resume_checkpoint=plan['checkpoint'], resume_sha256=common['checkpoint_sha256'],
                frozen_volume_prior=prior, frozen_volume_prior_sha256=prior_sha,
                feature_source_sha256=plan['prior_sha'], common_evidence=common,
                component_variant=variant if name not in REUSED else None)
            if name in REUSED:
                receipt = arch.latest_receipt(source, control)
                directory = str((source / receipt['run_directory']).resolve())
                exp.update(reused_from=control['id'], reused_directory=directory)
                destination = suite / 'runs' / f'{ident}_s{exp["seed"]}' / 'attempt_001' / 'result.json'
                destination.parent.mkdir(parents=True)
                arch.dump_json(destination, dict(receipt, id=ident, run_directory=directory,
                    reused_from=control['id'], reused_source_suite=str(source)))
            manifest['experiments'].append(exp)
        del bundle
    arch.dump_json(suite / 'manifest.json', manifest)
    print(f'Prepared {3*manifest["repeats"]} NEW continuations; reused {2*manifest["repeats"]} completed N1/N3 controls.')
    print('No warmup, MedGemma call or training started. All original N-suite files remain unchanged.')
    print('Shared feature-source hashes; each new weight bundle has its own separate hash.')


def verified_manifest(suite):
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'structure_components':
        raise ValueError('Expected a structure_components suite')
    arch.verify_suite(suite, manifest)
    pins = dict(manifest['external_sha256'])
    for exp in manifest['experiments']:
        pins[exp['resume_checkpoint']] = exp['resume_sha256']
        pins[exp['frozen_volume_prior']] = exp['frozen_volume_prior_sha256']
    for path, expected in pins.items():
        if not Path(path).is_file() or arch.digest(Path(path)) != expected:
            raise ValueError(f'Pinned source/checkpoint/prior/result changed: {path}')
    return manifest


def run(args):
    suite = args.suite.resolve()
    manifest = verified_manifest(suite)
    args.original_root, args.defer_report = None, True
    args.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in NEW_ARMS
                and (not args.conditions or e['condition'] in args.conditions)]
    arch.run(args)


def report(suite):
    suite = suite.resolve()
    manifest = verified_manifest(suite)
    rows = [load_row(suite, e, manifest['gaussian_count']) for e in manifest['experiments']]
    for row in rows:
        if row['status'] != 'complete':
            continue
        check_row(row, row['common_evidence'], row['frozen_volume_prior_sha256'], row['component_variant'])
        evidence = row['evidence']
        source_hash = evidence.get('feature_source_sha256', evidence['prior_sha256'])
        if source_hash != row['feature_source_sha256']:
            raise ValueError(f'{row["id"]}: frozen feature source differs')
    print('D0 reuses N1; D4 reuses N3. D1/D2/D3 are new continuations from the SAME fork per repeat.')
    print('Exactly 300000 Gaussians; initial gradient fractions matched; frozen float-volume normalization shared.')
    print('Own PSNR-best step is a same-volume GT oracle diagnostic, not GT-free early stopping.')
    mainline.print_run_table(rows)
    index = {(r['repeat'], r['condition']): r for r in rows}
    pairs = []
    for repeat in range(1, manifest['repeats'] + 1):
        for child, parent in COMPARISONS:
            a, b = index[(repeat, child)], index[(repeat, parent)]
            if a['status'] == b['status'] == 'complete':
                if a['common_evidence'] != b['common_evidence'] or a['feature_source_sha256'] != b['feature_source_sha256']:
                    raise ValueError('Comparison has different fork/feature sources')
                pair = mainline.peak_comparison(a, b)
                pair['initialization'] = 'matched_fork_and_float_source'
                pairs.append(pair)
    mainline.print_pair_table(pairs)
    print('\nMean paired differences; repeats are not independent patients:')
    for item in mainline.summarize_pairs(pairs):
        print(f'{item["child"]} - {item["parent"]}: n={item["n"]}, ' +
              ', '.join(f'{k}={v:+.6f}' for k, v in item['mean_delta'].items()))
    fixed_steps = sorted({manifest['fork_step'] + 200, 6000, manifest['steps']})
    for pair in pairs:
        for step in fixed_steps:
            values = pair['delta_at_step'].get(str(step))
            if values:
                print(f'{pair["child"]}/{pair["parent"]} r{pair["repeat"]} step {step}: {values}')
    for row in rows:
        evidence = row.get('evidence', {})
        print(f'{row["condition"]} r{row["repeat"]}: reused={bool(row.get("reused_from"))}, '
              f'count_violations={row.get("count_violations")}, variant={row["component_variant"]}, '
              f'coefficient={evidence.get("coefficient")}, calibration={evidence.get("calibration")}, '
              f'feature_source={row["feature_source_sha256"]}')
    return dict(runs=rows, comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--source-suite', type=Path, required=True)
    p.add_argument('--cpu-threads', type=int, default=1)
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--conditions', nargs='+', choices=NEW_ARMS)
    r.add_argument('--gpus', nargs='+', default=['0', '1'])
    r.add_argument('--workers-per-gpu', type=int, default=3)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
    r.add_argument('--wandb-project', default='3dgr-structure-components')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--retry', action='store_true')
    r.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'run':
        run(args)
    else:
        report(args.suite)


if __name__ == '__main__':
    main()
