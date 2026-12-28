"""New-protocol 50k-to-300k growth versus fixed 300k, abdomen six views.

Reuse N0 and D1. Compare low/full FBP growing initializations, with/without the
EXACT same frozen D1 edge weights. Different growth histories require different
training checkpoints; only the external regularization reference is shared.
"""
import argparse
import copy
import hashlib
from pathlib import Path
import re
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_mainline as mainline
from tools import ablate_structure_components as components

ARMS = {
    'G0_growth_low_none': ('low', 'none'),
    'G1_growth_full_none': ('full', 'none'),
    'G2_fixed_none': ('fixed', 'none'),
    'G3_growth_low_edge': ('low', 'structure'),
    'G4_growth_full_edge': ('full', 'structure'),
    'G5_fixed_edge': ('fixed', 'structure'),
}
COMPARISONS = [('G2_fixed_none', 'G0_growth_low_none'),
    ('G1_growth_full_none', 'G0_growth_low_none'),
    ('G2_fixed_none', 'G1_growth_full_none'),
    ('G5_fixed_edge', 'G3_growth_low_edge'),
    ('G4_growth_full_edge', 'G3_growth_low_edge'),
    ('G5_fixed_edge', 'G4_growth_full_edge'),
    ('G3_growth_low_edge', 'G0_growth_low_none'),
    ('G4_growth_full_edge', 'G1_growth_full_none'),
    ('G5_fixed_edge', 'G2_fixed_none')]


def trainer_without_growth_hooks(text):
    text = text.replace('\r\n', '\n')
    stripped, count = re.subn(r'^ *# BEGIN GROWTH_COMPARISON_HOOK\n.*?^ *# END GROWTH_COMPARISON_HOOK\n',
                             '', text, flags=re.M | re.S)
    if count != 6:
        raise ValueError('Expected exactly six additive opt-in trainer hooks')
    return stripped


def verify_source_suite(suite, manifest):
    """Never ignore a trainer mismatch: reconstruct the exact pre-hook source.

Both line endings are accepted only for this byte-hash reconstruction. All
other source, config, data and artifact digests remain strictly verified.
"""
    expected = manifest['source_sha256']['train_ct_recon.py']
    actual = arch.digest(ROOT / 'train_ct_recon.py')
    compatibility = 'identical_source'
    if expected != actual:
        stripped = trainer_without_growth_hooks((ROOT / 'train_ct_recon.py').read_text(encoding='utf-8'))
        candidates = {hashlib.sha256(text.encode('utf-8')).hexdigest()
                      for text in (stripped, stripped.replace('\n', '\r\n'))}
        if expected not in candidates:
            raise ValueError('Source trainer differs beyond the six opt-in growth hooks; cannot reuse controls')
        compatibility = 'exact_pre_hook_source_verified'
    checked = copy.deepcopy(manifest)
    checked['source_sha256']['train_ct_recon.py'] = actual
    arch.verify_suite(suite, checked)
    for path, digest in manifest.get('external_sha256', {}).items():
        if arch.digest(Path(path)) != digest:
            raise ValueError(f'Source suite input changed: {path}')
    return compatibility


def unique_experiment(manifest, condition, repeat):
    found = [e for e in manifest['experiments'] if e['condition'] == condition and e['repeat'] == repeat]
    if len(found) != 1:
        raise ValueError(f'Expected one {condition} r{repeat}')
    return found[0]


def check_fixed_row(row, mode, variant):
    if (row['status'] != 'complete' or row.get('latest_step') != row['expected_steps']
            or row.get('stopped_iteration') != row['expected_steps']
            or row.get('count_violations') != 0 or not row.get('count_guard')):
        raise ValueError(f'Incomplete/unverified fixed control: {row["id"]}')
    evidence = row['evidence']
    if (evidence.get('mode') != mode or evidence.get('component_variant') != variant
            or evidence.get('prior_sha256') != row['frozen_volume_prior_sha256']
            or evidence.get('checkpoint_sha256') != row['resume_sha256']):
        raise ValueError('Fixed control used a different prior/fork/mode')
    if mode == 'structure' and not row.get('regularization_logs'):
        raise ValueError('No edge TV execution evidence')
    if mode == 'none' and (row.get('regularization_logs') or evidence.get('coefficient') != 0):
        raise ValueError('The no-TV control applied regularization')


def make_growth_configs(fixed_config, reference_checkpoint):
    from med_guidance.growth_comparison import validate_config
    result = {}
    for initialization in ('low', 'full'):
        config = copy.deepcopy(fixed_config)
        config.update(fixed_gaussian_count=0, num_gaussian=50000, max_gaussians=300000,
            do_density_control=True, density_operations=dict(clone=True, split=True, prune=True),
            freeze_densify_after_low_res=True, densify_until_iter=config['low_reso_stage'],
            growth_comparison_initialization=initialization,
            growth_comparison_full_step=config['low_reso_stage'],
            shared_prior_checkpoint_sha256=reference_checkpoint, frozen_regularization_mode='none',
            export_frozen_volume_prior=False)
        config.pop('fixed_budget_initialization', None)
        config.pop('frozen_regularization_variant', None)
        config.pop('stop_after_step', None)
        validate_config(config)
        warmup = copy.deepcopy(config)
        warmup['stop_after_step'] = config['low_reso_stage']
        result[f'W_growth_{initialization}'] = warmup
        for name, (init, mode) in ARMS.items():
            if init == initialization:
                result[name] = dict(config, frozen_regularization_mode=mode)
    return result


def prepare(args):
    suite, source, edge_source = args.suite.resolve(), args.source_suite.resolve(), args.edge_suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite: {suite}')
    originals = [arch.read_manifest(p) for p in (source, edge_source)]
    n_manifest, d_manifest = originals
    if n_manifest.get('kind') != 'frozen_regularization' or d_manifest.get('kind') != 'structure_components':
        raise ValueError('Need the completed N-suite and D-suite')
    compatibility = [verify_source_suite(p, m) for p, m in zip((source, edge_source), originals)]
    for key in ('repeats', 'seeds', 'steps', 'fork_step', 'gaussian_count', 'datasets'):
        if n_manifest[key] != d_manifest[key]:
            raise ValueError(f'N/D protocol mismatch: {key}')
    if n_manifest['gaussian_count'] != 300000 or n_manifest['fork_step'] != 5000:
        raise ValueError('This comparison expects the existing 300k, step-5000 protocol')
    pins, plans = {}, []

    def pin(path):
        path = Path(path).resolve()
        pins[str(path)] = arch.digest(path)
        return pins[str(path)]

    for path in (source/'manifest.json', edge_source/'manifest.json'):
        pin(path)
    for repeat in range(1, n_manifest['repeats']+1):
        controls = {}
        for directory, old, condition, mode, variant in (
                (source, n_manifest, 'N0_3dgr_fixed', 'none', None),
                (edge_source, d_manifest, 'D1_gradient_edge_tv', 'structure', 'gradient_edge')):
            exp = unique_experiment(old, condition, repeat)
            row = components.load_row(directory, exp, 300000)
            check_fixed_row(row, mode, variant)
            if exp['scene'] != 'abdomen' or exp['views'] != 6 or exp['expected_steps'] != old['steps']:
                raise ValueError('Only completed abdomen six-view controls are supported')
            for path, expected in ((exp['frozen_volume_prior'], exp['frozen_volume_prior_sha256']),
                                   (exp['resume_checkpoint'], exp['resume_sha256'])):
                if pin(path) != expected:
                    raise ValueError('Fixed control checkpoint/prior changed')
            pin(Path(row['directory'])/'train_log.jsonl')
            receipt = sorted((directory/'runs'/f'{exp["id"]}_s{exp["seed"]}').glob('attempt_*/result.json'))[-1]
            pin(receipt)
            pin(directory/exp['config'])
            config = yaml.safe_load((directory/exp['config']).read_text(encoding='utf-8-sig'))
            controls[mode] = dict(suite=directory, exp=exp, row=row, config=config)
        none, edge = controls['none'], controls['structure']
        a, b = none['row']['evidence'], edge['row']['evidence']
        if any(a.get(k) is None or a[k] != b.get(k) for k in components.COMMON_KEYS):
            raise ValueError('N0 and D1 do not share the same frozen float reference')
        if b.get('feature_source_sha256') != a['prior_sha256'] or none['exp']['seed'] != edge['exp']['seed']:
            raise ValueError('N0/D1 feature source or seed differs')
        ac, bc = copy.deepcopy(none['config']), copy.deepcopy(edge['config'])
        for config in (ac, bc):
            config.pop('frozen_regularization_mode', None)
            config.pop('frozen_regularization_variant', None)
        if ac != bc:
            raise ValueError('Fixed control configs differ beyond their frozen TV mode')
        fixed_warmups = [e for e in n_manifest['experiments']
                         if e['repeat'] == repeat and e['condition'] == 'W_physical']
        fixed_warmup_directory = None
        if fixed_warmups:
            warmup = unique_experiment(n_manifest, 'W_physical', repeat)
            warm_row = components.load_row(source, warmup, 300000)
            if (warm_row['status'] != 'complete' or warm_row.get('latest_step') != n_manifest['fork_step']
                    or warm_row.get('count_violations') != 0 or not warm_row.get('count_guard')):
                raise ValueError('Original fixed warmup is incomplete; cannot compare whole training histories')
            fixed_warmup_directory = warm_row['directory']
            pin(Path(fixed_warmup_directory)/'train_log.jsonl')
            if pin(Path(fixed_warmup_directory)/'checkpoints'/'last_model.pth') != a['checkpoint_sha256']:
                raise ValueError('Fixed warmup is not the control checkpoint source')
        for control in controls.values():
            control['warmup_directory'] = fixed_warmup_directory
        configs = make_growth_configs(none['config'], a['checkpoint_sha256'])
        plans.append((repeat, controls, configs))
    manifest = dict(version=1, kind='growth_vs_fixed', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        repeats=n_manifest['repeats'], seeds=n_manifest['seeds'], steps=n_manifest['steps'],
        fork_step=n_manifest['fork_step'], gaussian_count=300000, datasets=n_manifest['datasets'],
        external_sha256=pins, source_sha256=arch.source_hashes(), source_compatibility=compatibility,
        selection_scope='post_5000_same_volume_gt_oracle', experiments=[])
    manifest['source_sha256']['tools/ablate_growth_vs_fixed.py'] = arch.digest(Path(__file__))
    manifest['source_sha256']['tools/ablate_structure_components.py'] = arch.digest(ROOT/'tools/ablate_structure_components.py')
    (suite/'configs').mkdir(parents=True)
    for repeat, controls, configs in plans:
        configs.update(G2_fixed_none=controls['none']['config'], G5_fixed_edge=controls['structure']['config'])
        for name, config in configs.items():
            warmup = name.startswith('W_')
            initialization, mode = (name.removeprefix('W_growth_'), 'none') if warmup else ARMS[name]
            control = controls[mode]
            ident = f'abdomen_v6_{name}_r{repeat:02d}'
            path = suite/'configs'/f'{ident}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            exp = dict(id=ident, condition=name, repeat=repeat, seed=control['exp']['seed'], scene='abdomen', views=6,
                config=path.relative_to(suite).as_posix(), config_sha256=arch.digest(path), parent=None,
                expected_steps=manifest['fork_step'] if warmup else manifest['steps'],
                initialization_policy=initialization, tv_mode=mode, is_warmup=warmup)
            if not warmup:
                exp.update(frozen_volume_prior=control['exp']['frozen_volume_prior'],
                    frozen_volume_prior_sha256=control['exp']['frozen_volume_prior_sha256'],
                    reference_evidence=control['row']['evidence'],
                    feature_source_sha256=controls['none']['exp']['frozen_volume_prior_sha256'])
            if initialization == 'fixed':
                exp.update(resume_checkpoint=control['exp']['resume_checkpoint'],
                    resume_sha256=control['exp']['resume_sha256'], fork_step=manifest['fork_step'],
                    reused_directory=control['row']['directory'], reused_from=control['exp']['id'],
                    fixed_warmup_directory=control['warmup_directory'])
                receipt = arch.latest_receipt(control['suite'], control['exp'])
                target = suite/'runs'/f'{ident}_s{exp["seed"]}'/'attempt_001'/'result.json'
                target.parent.mkdir(parents=True)
                arch.dump_json(target, dict(receipt, id=ident, run_directory=control['row']['directory'],
                    reused_from=control['exp']['id']))
            manifest['experiments'].append(exp)
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {2*manifest["repeats"]} growth warmups and {4*manifest["repeats"]} new branches; '
          f'reused {2*manifest["repeats"]} fixed controls.')
    print('Initial growth count is 50000, not zero. Natural gradient-triggered growth, strict 300000 cap.')
    print('Any boundary top-up is recorded. TV maps, coefficients and normalization are shared with D1.')


def verified_manifest(suite):
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'growth_vs_fixed':
        raise ValueError('Expected a growth_vs_fixed suite')
    arch.verify_suite(suite, manifest)
    pins = dict(manifest['external_sha256'])
    for exp in manifest['experiments']:
        for key, digest_key in (('resume_checkpoint', 'resume_sha256'),
                                ('frozen_volume_prior', 'frozen_volume_prior_sha256')):
            if exp.get(key):
                pins[exp[key]] = exp[digest_key]
    for path, digest in pins.items():
        if not Path(path).is_file() or arch.digest(Path(path)) != digest:
            raise ValueError(f'Pinned growth comparison input changed: {path}')
    return manifest


def growth_row(suite, exp, manifest):
    row = components.load_row(suite, exp, manifest['gaussian_count'])
    if row.get('directory'):
        records = arch.read_jsonl(Path(row['directory'])/'train_log.jsonl')
        checks = [r for r in records if r.get('event') == 'growth_budget_verified']
        row['growth_check'] = checks[-1] if checks else {}
    return row


def check_growth_row(row, manifest):
    check = row.get('growth_check', {})
    if (row['status'] != 'complete' or row.get('latest_step') != row['expected_steps']
            or row.get('stopped_iteration') != row['expected_steps']
            or check.get('observed_steps') != row['expected_steps']
            or check.get('cap') != manifest['gaussian_count']
            or check.get('final_count') != manifest['gaussian_count']
            or check.get('full_step') != manifest['fork_step']
            or check.get('cap_violations') != 0 or check.get('peak_count', float('inf')) > manifest['gaussian_count']
            or check.get('initial_count') != 50000
            or check.get('exact_checks') != row['expected_steps']-manifest['fork_step']+1):
        raise ValueError(f'Unverified progressive growth/count history: {row["id"]}')
    # Early warmup counts are SUPPOSED to be below 300k. Do not treat them as
    # violations of the post-boundary exact-count rule.
    if not row['is_warmup'] and row.get('count_violations') != 0:
        raise ValueError('Post-boundary growing branch has a non-300k count')


def bind_growth_checkpoints(suite, manifest):
    for exp in manifest['experiments']:
        if exp['is_warmup'] or exp.get('reused_from'):
            continue
        warmup = unique_experiment(manifest, f'W_growth_{exp["initialization_policy"]}', exp['repeat'])
        row = growth_row(suite, warmup, manifest)
        check_growth_row(row, manifest)
        checkpoint = Path(row['directory'])/'checkpoints'/'last_model.pth'
        digest = arch.digest(checkpoint)
        if exp.get('resume_sha256') not in (None, digest):
            raise ValueError('Previously pinned growth checkpoint changed')
        exp.update(resume_checkpoint=str(checkpoint), resume_sha256=digest, fork_step=manifest['fork_step'])
    arch.dump_json(suite/'manifest.json', manifest)


def run(args):
    suite = args.suite.resolve()
    manifest = verified_manifest(suite)
    args.original_root, args.defer_report = None, True
    if args.phase in ('all', 'warmup'):
        args.ids = [e['id'] for e in manifest['experiments'] if e['is_warmup']]
        arch.run(args)
    if args.phase in ('all', 'branches'):
        if args.dry_run and any(not arch.latest_receipt(suite, e)
                               for e in manifest['experiments'] if e['is_warmup']):
            print('Dry run: branch commands become available after growth warmups complete.')
            return
        bind_growth_checkpoints(suite, manifest)
        args.ids = [e['id'] for e in manifest['experiments'] if not e['is_warmup'] and not e.get('reused_from')
                    and (not args.conditions or e['condition'] in args.conditions)]
        arch.run(args)


def report(suite):
    suite = suite.resolve()
    manifest = verified_manifest(suite)
    rows = []
    for exp in manifest['experiments']:
        row = growth_row(suite, exp, manifest)
        if row['status'] == 'complete':
            if row['initialization_policy'] != 'fixed':
                check_growth_row(row, manifest)
            else:
                check_fixed_row(row, row['tv_mode'], 'gradient_edge' if row['tv_mode'] == 'structure' else None)
            if not row['is_warmup']:
                evidence, expected = row['evidence'], row['reference_evidence']
                keys = (*components.COMMON_KEYS, 'prior_sha256', 'mode', 'coefficient', 'calibration', 'component_variant')
                if any(evidence.get(k) != expected.get(k) for k in keys):
                    raise ValueError(f'{row["id"]}: reference weights/normalization/strength changed')
                if row['initialization_policy'] != 'fixed' and evidence.get('training_fork_sha256') != row['resume_sha256']:
                    raise ValueError('Growing arm did not resume its own verified history')
            if row['is_warmup']:
                print(f'Warmup {row["condition"]} r{row["repeat"]}: {row.get("growth_check")}')
        rows.append(row)
    branches = [r for r in rows if not r['is_warmup']]
    print('New-protocol abdomen 6-view: progressive 50k -> 300k versus fixed 300k.')
    print('G2 reuses N0; G5 reuses D1. All branches keep exactly 300k from completed step 5000.')
    print('Same D1 edge maps/coefficient/normalization per repeat; different growth histories are NOT common training forks.')
    print('Best metrics are post-5000 same-volume GT oracle diagnostics; no GT early stopping.')
    mainline.print_run_table(branches)
    full_history_rows = []
    warm_index = {(r['repeat'], r['condition']): r for r in rows if r['is_warmup']}
    for row in branches:
        if row['status'] != 'complete':
            continue
        if row['initialization_policy'] == 'fixed':
            warmup = (arch.collect_run(Path(row['fixed_warmup_directory']), manifest['fork_step'])
                      if row.get('fixed_warmup_directory') else None)
        else:
            warmup = warm_index[(row['repeat'], f'W_growth_{row["initialization_policy"]}')]
        if not warmup or warmup['status'] != 'complete':
            print(f'Whole-history best unavailable for {row["id"]}: missing verified warmup results.')
            continue
        whole = dict(row)
        if warmup['best'][arch.METRICS[0]] > row['best'][arch.METRICS[0]]:
            whole.update(best=warmup['best'], best_resources=warmup['best_resources'])
        whole['evaluations'] = dict(warmup['evaluations'], **row['evaluations'])
        full_history_rows.append(whole)
    if full_history_rows:
        print('\nWhole-history PSNR-best, INCLUDING warmup (GT oracle; N at best may be below 300k):')
        mainline.print_run_table(full_history_rows)
    print('\nPaired comparisons below use the common POST-5000 window:')
    index = {(r['repeat'], r['condition']): r for r in branches}
    pairs = []
    for repeat in range(1, manifest['repeats']+1):
        for child, parent in COMPARISONS:
            a, b = index[(repeat, child)], index[(repeat, parent)]
            if a['status'] != 'complete' or b['status'] != 'complete':
                continue
            if a['feature_source_sha256'] != b['feature_source_sha256']:
                raise ValueError('Compared runs use different frozen float references')
            pair = mainline.peak_comparison(a, b)
            if a['resume_sha256'] == b['resume_sha256']:
                pair['initialization'] = 'same_growth_history_fork'
            else:
                pair['initialization'] = 'different_growth_history_shared_TV_reference'
            pairs.append(pair)
    mainline.print_pair_table(pairs)
    print('\nMean paired differences (same-case repeats, not patient generalization):')
    for item in mainline.summarize_pairs(pairs):
        print(f'{item["child"]} - {item["parent"]}: n={item["n"]}, '+
              ', '.join(f'{k}={v:+.6f}' for k, v in item['mean_delta'].items()))
    for pair in pairs:
        for step in sorted({manifest['fork_step']+200, 6000, manifest['steps']}):
            if str(step) in pair['delta_at_step']:
                print(f'{pair["child"]}/{pair["parent"]} r{pair["repeat"]} step {step}: {pair["delta_at_step"][str(step)]}')
    for row in branches:
        if row['status'] == 'complete':
            growth = row.get('growth_check', {})
            print(f'{row["condition"]} r{row["repeat"]}: reused={bool(row.get("reused_from"))}, '
                f'initial_count={growth.get("initial_count",300000)}, peak_count={growth.get("peak_count",300000)}, '
                f'mean_count={growth.get("mean_count",300000):.1f}, first_cap_step={growth.get("first_cap_step",0)}, '
                f'boundary_topup={growth.get("topup_added",0)}, '
                f'prior={row["frozen_volume_prior_sha256"]}')
    return dict(runs=rows, comparisons=pairs, whole_history_runs=full_history_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--source-suite', type=Path, required=True, help='Completed N-suite')
    p.add_argument('--edge-suite', type=Path, required=True, help='Completed D-suite')
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--phase', choices=['all', 'warmup', 'branches'], default='all')
    r.add_argument('--conditions', nargs='+', choices=[name for name, (init, _) in ARMS.items() if init != 'fixed'])
    r.add_argument('--gpus', nargs='+', default=['0', '1'])
    r.add_argument('--workers-per-gpu', type=int, default=4)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
    r.add_argument('--wandb-project', default='3dgr-growth-vs-fixed')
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
