"""Abdomen six-view, exact-budget, common-fork 3D regularization ablation.

No MedGemma, migration, pruning or densification. Reports go to stdout only.
"""
import argparse
import copy
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_mainline as mainline
from tools.ablate_semantic_mechanisms import bind_checkpoints

ARMS = dict(N0_3dgr_fixed='none', N1_uniform_tv='uniform', N2_intensity_tv='intensity',
            N3_structure_tv='structure', N4_structure_demand_tv='structure_demand')
COMPARISONS = [('N1_uniform_tv','N0_3dgr_fixed'), ('N2_intensity_tv','N1_uniform_tv'),
    ('N3_structure_tv','N1_uniform_tv'), ('N3_structure_tv','N2_intensity_tv'),
    ('N4_structure_demand_tv','N3_structure_tv'), ('N4_structure_demand_tv','N0_3dgr_fixed')]


def make_configs(base, seed=2027, steps=8000, fork_step=5000, count=300000,
                 gradient_fraction=.1, save_images=False):
    if base['data'] != 'abdomen' or int(base['num_proj']) != 6:
        raise ValueError('This design is restricted to abdomen, six views')
    if not int(base['low_reso_stage']) <= fork_step < steps or fork_step % int(base['val_iter']):
        raise ValueError('Fork must be evaluated, after the low-resolution stage and before the end')
    if count < 1 or not 0 < gradient_fraction <= 1:
        raise ValueError('Positive exact count and gradient fraction in (0,1] are required')
    cfg = mainline.make_mainline_configs(base, seed, steps, patience=0,
                                        save_images=save_images)['C1_physics']
    cfg.update(num_gaussian=count, max_gaussians=count, fixed_gaussian_count=count,
        fixed_budget_initialization='full_resolution_fbp', do_density_control=False,
        density_operations=dict(clone=False, split=False, prune=False),
        tv_weight=0., early_stop_patience=0, checkpoint_interval=1000,
        frozen_regularization_mode='none', frozen_regularization_ramp=200,
        frozen_gradient_fraction=gradient_fraction, frozen_fork_step=fork_step,
        export_frozen_volume_prior=False, save_result_images=save_images)
    cfg['med_guidance'].update(enabled=False, semantic_enabled=False, recycle_enabled=False,
        confidence_enabled=False, regularization_mode='none', allocation_mode='off',
        regional_birth_enabled=False, full_budget_enabled=False)
    # Validate without loading a Gaussian renderer or CUDA extensions.
    from med_guidance.frozen_volume_regularizer import validate_fixed_config
    validate_fixed_config(cfg)
    configs = {'W_physical': copy.deepcopy(cfg)}
    configs['W_physical'].update(stop_after_step=fork_step, export_frozen_volume_prior=True)
    for name, mode in ARMS.items():
        configs[name] = copy.deepcopy(cfg)
        configs[name]['frozen_regularization_mode'] = mode
    return configs


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite: {suite}')
    if args.repeats < 1 or not 0 <= args.seed < 2**32:
        raise ValueError('Invalid repeats/seed')
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    configs = make_configs(base, args.seed, args.steps, args.fork_step, args.gaussians,
                          args.gradient_fraction, args.save_images)
    manifest = dict(version=1, kind='frozen_regularization', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        steps=args.steps, fork_step=args.fork_step, repeats=args.repeats, seeds=[args.seed],
        gaussian_count=args.gaussians, selection_scope='same_volume_gt_oracle_after_common_fork',
        datasets=[dict(path=base['img_path'], sha256=arch.digest(ROOT/base['img_path']))],
        source_sha256=arch.source_hashes(), experiments=[])
    for name in ('tools/ablate_frozen_regularization.py','tools/ablate_semantic_mechanisms.py'):
        manifest['source_sha256'][name] = arch.digest(ROOT/name)
    (suite/'configs').mkdir(parents=True)
    for repeat in range(1, args.repeats+1):
        for name, config in configs.items():
            ident = f'abdomen_v6_{name}_r{repeat:02d}'
            path = suite/'configs'/f'{ident}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            manifest['experiments'].append(dict(id=ident, condition=name, repeat=repeat, seed=args.seed,
                scene='abdomen', views=6, config=path.relative_to(suite).as_posix(),
                config_sha256=arch.digest(path), parent=None,
                expected_steps=args.fork_step if name == 'W_physical' else args.steps))
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {args.repeats} warmups and {args.repeats*len(ARMS)} branches; no training started.')
    print(f'Exactly {args.gaussians} distinct FBP-initialized rows from step 0. No density or MedGemma.')
    print('All branches in each repeat share one checkpoint and one float-volume feature file.')


def bind_priors(suite, manifest):
    import torch
    bind_checkpoints(suite, manifest)
    pinned = {}
    for exp in manifest['experiments']:
        if exp['condition'] == 'W_physical':
            continue
        checkpoint = Path(exp['resume_checkpoint'])
        prior = checkpoint.with_name('frozen_volume_prior.pt')
        if exp['repeat'] not in pinned:
            digest = arch.digest(prior)
            bundle = torch.load(prior, map_location='cpu', weights_only=True)
            metadata = bundle['metadata']
            if (metadata['checkpoint_sha256'] != exp['resume_sha256']
                    or metadata['checkpoint_step'] != manifest['fork_step']
                    or metadata['gaussian_count'] != manifest['gaussian_count']):
                raise ValueError('Frozen feature metadata does not match the common checkpoint')
            pinned[exp['repeat']] = digest
            del bundle
        digest = pinned[exp['repeat']]
        if exp.get('frozen_volume_prior_sha256') not in (None, digest):
            raise ValueError('Pinned frozen volume features changed')
        exp.update(frozen_volume_prior=str(prior), frozen_volume_prior_sha256=digest)
    arch.dump_json(suite/'manifest.json', manifest)


def run(args):
    suite = args.suite.resolve()
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'frozen_regularization':
        raise ValueError('Expected a frozen_regularization suite')
    arch.verify_suite(suite, manifest)
    args.original_root, args.defer_report = None, True
    if args.phase in ('all', 'warmup'):
        args.ids = [e['id'] for e in manifest['experiments'] if e['condition']=='W_physical']
        arch.run(args)
    if args.phase in ('all', 'branches'):
        if args.dry_run and args.phase == 'all' and any(
                not arch.latest_receipt(suite,e) for e in manifest['experiments'] if e['condition']=='W_physical'):
            print('Dry run: branch commands become available after the common warmups complete.')
            return
        bind_priors(suite, manifest)
        args.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in ARMS
                    and (not args.conditions or e['condition'] in args.conditions)]
        arch.run(args)


def report(suite):
    suite = suite.resolve()
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'frozen_regularization':
        raise ValueError('Expected a frozen_regularization suite')
    rows = []
    for exp in manifest['experiments']:
        row = dict(exp, status='not_run')
        receipt = arch.latest_receipt(suite, exp)
        if receipt:
            row['status'] = receipt['status']
            if receipt.get('run_directory'):
                directory = suite/receipt['run_directory']
                row.update(arch.collect_run(directory, exp['expected_steps']))
                if receipt.get('exit_code') != 0:
                    row['status'] = 'failed'
                events = arch.read_jsonl(directory/'train_log.jsonl')
                evidence = [e for e in events if e.get('event')=='frozen_regularization']
                checks = [e for e in events if e.get('event')=='fixed_budget_verified']
                row['evidence'] = evidence[-1] if evidence else {}
                row['count_guard'] = checks[-1] if checks else {}
                counts = [e['test/gaussian_count'] for e in events if 'test/gaussian_count' in e]
                row['count_violations'] = sum(n != manifest['gaussian_count'] for n in counts) if counts else None
                row['regularization_logs'] = sum(e.get('train/regularization_loss',0)>0 for e in events)
        rows.append(row)
    print('Frozen floating-point 3D regularization; no MedGemma or Gaussian reallocation.')
    print(f'All arms: exact {manifest["gaussian_count"]} rows, full-resolution FBP initialization, configured-start angles.')
    print('Own PSNR-best step is a same-volume GT oracle diagnostic, not GT-free early stopping.')
    mainline.print_run_table(rows)
    index = {(r['repeat'],r['condition']):r for r in rows}
    pairs = []
    for repeat in range(1, manifest['repeats']+1):
        for child, parent in COMPARISONS:
            a, b = index[(repeat,child)], index[(repeat,parent)]
            if a['status'] != 'complete' or b['status'] != 'complete':
                continue
            ae, be = a.get('evidence',{}), b.get('evidence',{})
            valid = all(ae.get(k) and ae.get(k)==be.get(k) for k in
                        ('checkpoint_sha256','prior_sha256','reference_sha256','normalization'))
            valid = valid and all(r.get('count_violations')==0 and r.get('count_guard') for r in (a,b))
            if not valid:
                print(f'UNVERIFIED comparison {child}/{parent} r{repeat}: check common fork/prior/count evidence.')
                continue
            pair = mainline.peak_comparison(a,b)
            pair['initialization'] = 'matched_fork_and_float_prior'
            pairs.append(pair)
    mainline.print_pair_table(pairs)
    print('\nMean paired differences (two repeats do not establish patient generalization):')
    for item in mainline.summarize_pairs(pairs):
        print(f'{item["child"]} - {item["parent"]}: n={item["n"]}, ' +
              ', '.join(f'{k}={v:+.6f}' for k,v in item['mean_delta'].items()))
    for pair in pairs:
        for step in ('6000', str(manifest['steps'])):
            values = pair['delta_at_step'].get(step, pair['delta_at_step'].get(int(step)))
            if values:
                print(f'{pair["child"]}/{pair["parent"]} r{pair["repeat"]} step {step}: {values}')
    for row in rows:
        evidence = row.get('evidence', {})
        if row['condition'] in ARMS:
            print(f'{row["condition"]} r{row["repeat"]}: count_violations={row.get("count_violations")}, '
                  f'guard={bool(row.get("count_guard"))}, regularization_logs={row.get("regularization_logs")}, '
                  f'coefficient={evidence.get("coefficient")}, calibration={evidence.get("calibration")}, '
                  f'prior={evidence.get("prior_sha256")}')
    return dict(runs=rows, comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--gaussians', type=int, default=300000)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--fork-step', type=int, default=5000)
    p.add_argument('--gradient-fraction', type=float, default=.1)
    p.add_argument('--save-images', action='store_true')
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--phase', choices=['all','warmup','branches'], default='all')
    r.add_argument('--conditions', nargs='+', choices=list(ARMS))
    r.add_argument('--gpus', nargs='+', default=['0','1'])
    r.add_argument('--workers-per-gpu', type=int, default=5)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='online')
    r.add_argument('--wandb-project', default='3dgr-frozen-regularization')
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
