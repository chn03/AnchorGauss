"""V2 capacity/initialization x frozen-TV experiments, one execution per arm.

Reuse only the verified completed V0; old protocols provide design, never results.
Existing trainer and V-series source files are not modified by this tool.
"""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_v2 as v2
from tools import ablate_architecture as arch

ARMS = {
    'C0_native': 'Completed current v2 V0 (read-only reuse)',
    'C1_freeze': 'Native low-grid growth; freeze density at 5000',
    'C2_growth_low': 'Low-grid growth; stable clone/split admission + exact 300k boundary maintenance',
    'C3_growth_full': 'Same growth/maintenance, full-resolution FBP initialization',
    'C4_fixed_full': 'Full-resolution FBP, exact 300k from initialization, no TV',
    'T1_fixed_uniform': 'Fixed capacity + uniform TV',
    'T2_fixed_edge': 'Fixed capacity + gradient-edge TV',
    'T3_fixed_structure': 'Fixed capacity + multiscale confidence/direction-weighted TV',
    'T4_growth_edge': 'Full-grid growth + identical frozen edge TV',
    'T5_growth_structure': 'Full-grid growth + identical frozen structure TV',
}
BRANCHES = {'C3_growth_full': ('growth', 'none'), 'C4_fixed_full': ('fixed', 'none'),
    'T1_fixed_uniform': ('fixed', 'uniform'), 'T2_fixed_edge': ('fixed', 'structure'),
    'T3_fixed_structure': ('fixed', 'structure'), 'T4_growth_edge': ('growth', 'structure'),
    'T5_growth_structure': ('growth', 'structure')}
WARMUPS = {'fixed': 'W_fixed', 'growth': 'W_growth_full'}
EDGE_ARMS = {'T2_fixed_edge', 'T4_growth_edge'}
COMPARISONS = [('C1_freeze','C0_native'), ('C2_growth_low','C1_freeze'),
    ('C3_growth_full','C2_growth_low'), ('C4_fixed_full','C3_growth_full'),
    ('T1_fixed_uniform','C4_fixed_full'), ('T2_fixed_edge','T1_fixed_uniform'),
    ('T3_fixed_structure','T1_fixed_uniform'), ('T3_fixed_structure','T2_fixed_edge'),
    ('T4_growth_edge','C3_growth_full'), ('T5_growth_structure','C3_growth_full'),
    ('T5_growth_structure','T4_growth_edge'), ('T4_growth_edge','T2_fixed_edge'),
    ('T5_growth_structure','T3_fixed_structure')]


def make_configs(native, fraction=.1):
    # Early stopping and density freeze are training schedules, not v2 protocol
    # requirements. Preserve them for the native control; controlled forks below
    # explicitly disable early stopping so both warmups can reach step 5000.
    expected = dict(data='abdomen', num_proj=6, acquisition_protocol='unified_ct_v2',
        projection_loss_normalization='voxel', gaussian_budget_policy='hard_cap',
        do_density_control=True, density_operations=dict(clone=True, split=True, prune=True),
        low_reso_supervision_mode='interleaved', initialization_downsample_mode='interleaved',
        tv_weight=0, num_gaussian=50000, max_gaussians=300000, low_reso_stage=5000)
    problems = [f'{key}={native.get(key)!r}; expected {value!r}'
                for key, value in expected.items() if native.get(key) != value]
    if native.get('med_guidance', {}).get('enabled'):
        problems.append('med_guidance.enabled must be false for the native V0')
    if not isinstance(native.get('freeze_densify_after_low_res'), bool):
        problems.append('freeze_densify_after_low_res must be true or false')
    patience = native.get('early_stop_patience')
    if not isinstance(patience, int) or patience < 0:
        problems.append(f'early_stop_patience={patience!r}; expected a nonnegative integer')
    for key, minimum in (('max_iter', 6001), ('densify_until_iter', 1), ('densification_interval', 1)):
        value = native.get(key)
        if not isinstance(value, int) or value < minimum:
            problems.append(f'{key}={value!r}; expected an integer >= {minimum}')
    if not 0 < fraction <= 1:
        problems.append(f'gradient_fraction={fraction!r}; expected 0 < fraction <= 1')
    if problems:
        raise ValueError('Unsupported V0 configuration:\n  ' + '\n  '.join(problems))
    cfg = copy.deepcopy(native)
    cfg['freeze_densify_after_low_res'] = True
    result = {'C1_freeze': copy.deepcopy(cfg)}
    # This is the previous G-suite stable-growth mechanism, with unchanged v2
    # acquisition, interleaved supervision and full native training horizon.
    cfg.update(densify_until_iter=min(native['densify_until_iter'], 5000), early_stop_patience=0,
        growth_comparison_initialization='low',
        growth_comparison_full_step=5000, fixed_gaussian_count=0,
        shared_prior_checkpoint_sha256='', frozen_regularization_mode='none',
        frozen_gradient_fraction=fraction, frozen_regularization_ramp=200,
        export_frozen_volume_prior=False, checkpoint_interval=1000)
    result['C2_growth_low'] = copy.deepcopy(cfg)
    cfg['growth_comparison_initialization'] = 'full'
    growth = copy.deepcopy(cfg)
    result['W_growth_full'] = dict(copy.deepcopy(growth), stop_after_step=5000)
    fixed = copy.deepcopy(native)
    fixed.update(num_gaussian=300000, max_gaussians=300000, fixed_gaussian_count=300000,
        fixed_budget_initialization='full_resolution_fbp', do_density_control=False,
        density_operations=dict(clone=False, split=False, prune=False),
        checkpoint_interval=1000, frozen_regularization_mode='none',
        frozen_regularization_ramp=200, frozen_gradient_fraction=fraction,
        frozen_fork_step=5000, export_frozen_volume_prior=False, early_stop_patience=0)
    result['W_fixed'] = dict(copy.deepcopy(fixed), stop_after_step=5000, export_frozen_volume_prior=True)
    for name, (policy, mode) in BRANCHES.items():
        result[name] = dict(copy.deepcopy(growth if policy == 'growth' else fixed),
                            frozen_regularization_mode=mode)
    return result


def freeze_reuse_reason(native, stopped_iteration):
    """Prove the freeze switch cannot change any executed density event."""
    if native['freeze_densify_after_low_res']:
        return 'V0 already freezes density at the low-resolution boundary'
    interval = native['densification_interval']
    start = max(native['low_reso_stage'], native['densify_from_iter'] + 1)
    first = ((start + interval - 1) // interval) * interval
    end = min(native['densify_until_iter'], native['max_iter'], stopped_iteration)
    if first >= end:
        return 'V0 has no scheduled post-boundary density event before its completed stopping step'
    return None


def read_config(suite, exp):
    return yaml.safe_load((suite/exp['config']).read_text(encoding='utf-8-sig'))


def unique(manifest, condition):
    matches = [e for e in manifest['experiments'] if e['condition'] == condition]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {condition}')
    return matches[0]


def reference_control(source):
    original = v2.verify(source)
    matches = [e for e in original['experiments'] if e['scene']=='abdomen' and e['views']==6
               and e['condition']=='V0_3dgr']
    if len(matches) != 1:
        raise ValueError('Source must contain one abdomen/6-view V0; no repeated control is selected implicitly')
    exp = matches[0]
    receipt = arch.latest_receipt(source, exp)
    if not receipt or receipt.get('status') != 'complete' or receipt.get('exit_code') != 0:
        raise ValueError('Complete V0 first; this suite never reruns the baseline')
    directory = (source/receipt['run_directory']).resolve()
    cfg = read_config(source, exp)
    row = arch.collect_run(directory, exp['expected_steps'])
    audit = v2.audit_run(directory, cfg, original['acquisition_protocol'], exp['expected_steps'])
    if row['status'] != 'complete' or audit['audit_errors']:
        raise ValueError(f'V0 runtime evidence is invalid: {audit["audit_errors"]}')
    try:
        make_configs(cfg)
    except ValueError as exc:
        raise ValueError(f'V0 config: {source/exp["config"]}\n{exc}') from None
    return original, exp, directory, cfg


def prepare(args):
    suite, source = args.suite.resolve(), args.source_suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite: {suite}')
    original, control, directory, native = reference_control(source)
    configs = make_configs(native, args.gradient_fraction)
    source_run = arch.collect_run(directory, control['expected_steps'])
    reuse_c1 = freeze_reuse_reason(native, source_run['stopped_iteration'])
    pins = copy.deepcopy(original['source_sha256'])
    for name in ('tools/ablate_v2_capacity_tv.py', 'tools/v2_tv_common.py'):
        pins[name] = arch.digest(ROOT/name)
    external = {str(p): arch.digest(p) for p in (source/'manifest.json', source/control['config'],
                                                directory/'train_log.jsonl')}
    manifest = dict(version=1, kind='v2_capacity_tv', acquisition_protocol=original['acquisition_protocol'],
        protocol_root=original.get('protocol_root', v2.source_path(v2.PROTOCOL_ROOT)),
        created=time.strftime('%Y-%m-%dT%H:%M:%S'), source_suite=str(source),
        steps=native['max_iter'], fork_step=5000, seeds=[control['seed']], repeats=1,
        gradient_fraction=args.gradient_fraction, source_sha256=pins, external_sha256=external,
        datasets=copy.deepcopy(original['datasets']), experiments=[],
        source_schedule=dict(early_stop_patience=native['early_stop_patience'],
            freeze_densify_after_low_res=native['freeze_densify_after_low_res'],
            densify_until_iter=native['densify_until_iter'], stopped_iteration=source_run['stopped_iteration']),
        controlled_fork_early_stop_patience=0,
        selection_scope='same_volume_gt_oracle_matched_evaluation_steps_and_descriptive_whole_history')
    configs = dict(C0_native=copy.deepcopy(native), **configs)
    (suite/'configs').mkdir(parents=True)
    for name, cfg in configs.items():
        path = suite/'configs'/f'abdomen_v6_{name}_s{control["seed"]}.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp = dict(id=f'abdomen_v6_{name}', condition=name, scene='abdomen', views=6,
            seed=control['seed'], repeat=1, parent=None, config=path.relative_to(suite).as_posix(),
            config_sha256=arch.digest(path), expected_steps=5000 if name in WARMUPS.values() else native['max_iter'])
        if name == 'C0_native':
            exp.update(reused_directory=str(directory), reused_from=str(source))
        elif name == 'C1_freeze' and reuse_c1:
            exp.update(reused_directory=str(directory), reused_from=str(source),
                       reuse_of='C0_native', reuse_reason=reuse_c1)
        manifest['experiments'].append(exp)
    arch.dump_json(suite/'manifest.json', manifest)
    new_conditions = sum(e['condition'] in ARMS and not e.get('reused_directory') for e in manifest['experiments'])
    print(f'Reused completed V0. Prepared {new_conditions} new conditions, each once, in {suite}.')
    print(f'{new_conditions+2} training processes: 2 shared warmups + {new_conditions-7} full runs '
          '+ 7 continuations. No training started.')
    print(f'V0 early_stop_patience={native["early_stop_patience"]}; '
          f'actual stopped_iteration={source_run["stopped_iteration"]}. '
          'C1 retains this patience; capacity/TV forks use patience=0. Comparisons use matched evaluation steps.')
    if reuse_c1:
        print(f'REUSE C1_freeze = C0_native; no duplicate training: {reuse_c1}')


def verify(suite):
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'v2_capacity_tv' or manifest['acquisition_protocol'] != v2.protocol_record():
        raise ValueError('Expected the current v2 capacity/TV suite')
    if (ROOT/manifest['protocol_root']).resolve() != v2.PROTOCOL_ROOT:
        raise ValueError('Loaded protocol package differs from prepare')
    arch.verify_suite(suite, manifest)
    for path, digest in manifest['external_sha256'].items():
        if arch.digest(path) != digest:
            raise ValueError(f'Pinned control/artifact changed: {path}')
    return manifest


def load_row(suite, manifest, exp):
    row = dict(exp, status='not_run')
    if exp.get('reused_directory'):
        directory = Path(exp['reused_directory'])
        exit_code = 0
    else:
        receipt = arch.latest_receipt(suite, exp)
        if not receipt:
            return row
        row['status'] = receipt['status']
        if not receipt.get('run_directory'):
            return row
        directory, exit_code = suite/receipt['run_directory'], receipt.get('exit_code')
    row.update(arch.collect_run(directory, exp['expected_steps']))
    if exit_code != 0:
        row['status'] = 'failed'
    if row['status'] != 'complete':
        return row
    cfg = read_config(suite, exp)
    row.update(v2.audit_run(directory, cfg, manifest['acquisition_protocol'], exp['expected_steps']))
    records = arch.read_jsonl(directory/'train_log.jsonl')
    row['evidence'] = next((r for r in reversed(records) if r.get('event')=='frozen_regularization'), {})
    tests = [r for r in records if r.get('event')=='test']
    if cfg.get('fixed_gaussian_count'):
        guard = next((r for r in reversed(records) if r.get('event')=='fixed_budget_verified'), {})
        expected_checks = exp['expected_steps'] - (manifest['fork_step'] if exp['condition'] in BRANCHES else 0)
        if (guard.get('gaussian_count') != 300000 or guard.get('checks') != expected_checks
                or guard.get('density_control') is not False
                or any(r.get('test/gaussian_count') != 300000 for r in tests)):
            row['audit_errors'].append('fixed_count_evidence_invalid')
    if cfg.get('growth_comparison_initialization'):
        guard = next((r for r in reversed(records) if r.get('event')=='growth_budget_verified'), {})
        row['growth_evidence'] = guard
        if (guard.get('cap') != 300000 or guard.get('final_count') != 300000
                or guard.get('observed_steps') != exp['expected_steps']
                or guard.get('exact_checks') != exp['expected_steps']-4999
                or guard.get('peak_count', float('inf')) > 300000
                or any(r.get('test/gaussian_count') != 300000 for r in tests if r['global_step']>=5000)):
            row['audit_errors'].append('growth_budget_evidence_invalid')
    if exp['condition'] in BRANCHES:
        evidence = row['evidence']
        mode = cfg['frozen_regularization_mode']
        expected_variant = 'gradient_edge' if exp['condition'] in EDGE_ARMS else None
        reference_sha = exp.get('prior_reference_checkpoint_sha256')
        if (evidence.get('prior_sha256') != exp.get('frozen_volume_prior_sha256')
                or evidence.get('checkpoint_sha256') != reference_sha
                or evidence.get('checkpoint_step') != 5000
                or evidence.get('projection_loss_normalization') != 'voxel'
                or evidence.get('acquisition_protocol') != manifest['acquisition_protocol']
                or evidence.get('mode') != mode or evidence.get('component_variant') != expected_variant):
            row['audit_errors'].append('frozen_TV_reference_or_units_invalid')
        if BRANCHES[exp['condition']][0] == 'growth' and evidence.get('training_fork_sha256') != exp.get('resume_sha256'):
            row['audit_errors'].append('growth_fork_mismatch')
        if mode != 'none':
            actual = (evidence.get('calibration') or {}).get('actual_reference_gradient_fraction', float('nan'))
            if not math.isclose(actual, manifest['gradient_fraction'], rel_tol=1e-6):
                row['audit_errors'].append('TV_gradient_fraction_mismatch')
            if not any(r.get('train/regularization_loss',0)>0 for r in records):
                row['audit_errors'].append('TV_not_applied')
    if row['audit_errors']:
        row['status'] = 'invalid'
    return row


def bind_priors(suite, manifest):
    import torch
    from med_guidance.frozen_volume_regularizer import save_bundle
    from med_guidance.regularization_components import derive_bundle
    from tools.v2_tv_common import calibrate_voxel_bundle
    branches = [e for e in manifest['experiments'] if e['condition'] in BRANCHES]
    if all(e.get('resume_sha256') for e in branches):
        return  # verify() has already checked every pinned artifact.
    if any(e.get('resume_sha256') for e in branches):
        raise ValueError('Incomplete prior binding; do not mix forks')
    warm = {}
    for policy, name in WARMUPS.items():
        exp = unique(manifest, name)
        row = load_row(suite, manifest, exp)
        if row['status'] != 'complete':
            raise ValueError(f'{name} must complete with valid count/protocol evidence before branching')
        warm[policy] = Path(row['directory'])/'checkpoints/last_model.pth'
    raw_path = warm['fixed'].with_name('frozen_volume_prior.pt')
    raw_hash, fixed_hash = arch.digest(raw_path), arch.digest(warm['fixed'])
    source = torch.load(raw_path, map_location='cpu', weights_only=True)
    meta = source['metadata']
    if (meta['checkpoint_sha256'] != fixed_hash or meta['checkpoint_step'] != 5000
            or meta['gaussian_count'] != 300000 or meta['gradient_fraction'] != manifest['gradient_fraction']):
        raise ValueError('Raw reference features do not match fixed-capacity warmup')
    base_cfg = read_config(suite, unique(manifest, 'C0_native'))
    bundle = calibrate_voxel_bundle(source, raw_hash, base_cfg['img_size'])
    prior = suite/'priors/fixed_reference_voxel.pt'
    edge = suite/'priors/fixed_reference_voxel_edge.pt'
    save_bundle(prior, bundle)
    save_bundle(edge, derive_bundle(bundle, arch.digest(prior), 'gradient_edge'))
    for path in (*warm.values(), raw_path, prior, edge):
        manifest['external_sha256'][str(path)] = arch.digest(path)
    for exp in branches:
        policy, _ = BRANCHES[exp['condition']]
        checkpoint = warm[policy]
        chosen = edge if exp['condition'] in EDGE_ARMS else prior
        exp.update(resume_checkpoint=str(checkpoint), resume_sha256=arch.digest(checkpoint),
            fork_step=5000, frozen_volume_prior=str(chosen), frozen_volume_prior_sha256=arch.digest(chosen),
            prior_reference_checkpoint_sha256=fixed_hash)
        if policy == 'growth':
            cfg = read_config(suite, exp)
            cfg['shared_prior_checkpoint_sha256'] = fixed_hash
            path = suite/exp['config']
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            exp['config_sha256'] = arch.digest(path)
    arch.dump_json(suite/'manifest.json', manifest)


def history_metrics(row, warmup=None, fork=5000):
    if not row.get('evaluations'):
        return dict(evaluations={}, whole_best=None, postfork_best=None)
    values = dict(warmup.get('evaluations', {}) if warmup else {}, **row.get('evaluations', {}))
    def best(items):
        if not items:
            return None
        step = max(sorted(items, key=int), key=lambda s: items[s][arch.METRICS[0]])
        return dict(step=int(step), **items[step])
    return dict(evaluations=values, whole_best=best(values),
                postfork_best=best({s:v for s,v in values.items() if int(s)>fork}))


def compare_history(a, b, fork=5000):
    """Never attribute an unmatched longer search for the best checkpoint to an arm."""
    av, bv = a.get('evaluations', {}), b.get('evaluations', {})
    common = sorted(av.keys() & bv.keys(), key=int)
    same_steps = bool(common) and av.keys() == bv.keys()
    ca = history_metrics(dict(evaluations={s: av[s] for s in common}), fork=fork)
    cb = history_metrics(dict(evaluations={s: bv[s] for s in common}), fork=fork)
    def delta(x, y):
        return {k: x[k]-y[k] for k in arch.METRICS} if x and y else None
    return dict(child=a['condition'], parent=b['condition'], same_evaluation_steps=same_steps,
        common_steps=[int(s) for s in common], common_end_step=int(common[-1]) if common else None,
        common_child_best=ca['whole_best'], common_parent_best=cb['whole_best'],
        common_child_postfork_best=ca['postfork_best'], common_parent_postfork_best=cb['postfork_best'],
        delta_common_best=delta(ca['whole_best'], cb['whole_best']),
        delta_common_postfork_best=delta(ca['postfork_best'], cb['postfork_best']),
        delta_whole_best=delta(a.get('whole_best'), b.get('whole_best')) if same_steps else None,
        delta_postfork_best=delta(a.get('postfork_best'), b.get('postfork_best')) if same_steps else None,
        delta_fixed_steps={s: delta(av[s], bv[s]) for s in common})


def report(suite):
    suite = suite.resolve()
    manifest = verify(suite)
    rows = [load_row(suite, manifest, e) for e in manifest['experiments']]
    index = {r['condition']: r for r in rows}
    for row in rows:
        if row['condition'] in WARMUPS.values():
            continue
        warm = None
        if row['condition'] in BRANCHES:
            warm = index[WARMUPS[BRANCHES[row['condition']][0]]]
        row.update(history_metrics(row, warm if warm and warm['status']=='complete' else None))
    pairs = []
    for child, parent in dict.fromkeys(COMPARISONS+[(c,'C0_native') for c in ARMS if c!='C0_native']):
        a, b = index[child], index[parent]
        if a['status'] != 'complete' or b['status'] != 'complete':
            continue
        if a['directory'] == b['directory']:
            continue  # A reused C1 is an alias, not a second measurement.
        pairs.append(compare_history(a, b, manifest['fork_step']))
    lines = ['# V2 capacity and frozen-TV results', '',
        'One execution per condition. C0 is the verified completed V0; other V-series runs are untouched.',
        'C1 retains the native early-stop rule; capacity/TV forks disable early stopping.',
        'Reused C1 rows, when present, are aliases of C0 and never independent measurements.',
        'Whole-history best INCLUDES common warmup. Postfork best uses only steps > 5000.',
        'Whole-history scores below are descriptive. Paired gains use ONLY matching evaluation steps.',
        'With different evaluation windows, unaligned whole/postfork best deltas are null in JSON.',
        'All TV maps and coefficients share the fixed-capacity reconstruction reference, calibrated to voxel MSE.',
        'Best selection uses same-volume GT; these are descriptive results, without repeat variance.', '',
        '| Arm | Status | Reuse | Stopped step | Whole-best step | PSNR | SSIM | MSE | Post-5000 PSNR |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    flat=[]
    for name in ARMS:
        row=index[name]
        best, post = row.get('whole_best') or {}, row.get('postfork_best') or {}
        scores=' | '.join(f'{best[k]:.6f}' if k in best else '-' for k in arch.METRICS)
        post_text=f'{post[arch.METRICS[0]]:.6f}' if post else '-'
        reused = row.get('reuse_of') or ('source V0' if row.get('reused_directory') else '-')
        lines.append(f'| {name} | {row["status"]} | {reused} | {row.get("stopped_iteration", "-")} '
                     f'| {best.get("step", "-")} | {scores} | {post_text} |')
        against_v0 = next((p for p in pairs if p['child']==name and p['parent']=='C0_native'), {})
        item=dict(condition=name,status=row['status'],best_step=best.get('step'),
            reuse_of=row.get('reuse_of'), stopped_iteration=row.get('stopped_iteration'),
            early_stop_patience=read_config(suite,row)['early_stop_patience'],
            vs_v0_common_end_step=against_v0.get('common_end_step'),
            vs_v0_common_evaluation_count=len(against_v0['common_steps']) if against_v0 else None,
            audit_errors=';'.join(row.get('audit_errors',[])))
        for prefix, vals in (('whole_best',best),('postfork_best',post),
                             ('final',row.get('evaluations',{}).get(str(manifest['steps']),{}))):
            item.update({f'{prefix}_{key}':vals.get(metric) for key,metric in zip(('psnr','ssim','mse'),arch.METRICS)})
        item.update({f'vs_v0_common_best_delta_{key}':(against_v0.get('delta_common_best') or {}).get(metric)
                     for key,metric in zip(('psnr','ssim','mse'),arch.METRICS)})
        flat.append(item)
    lines += ['', '## Comparisons on matching evaluation steps', '',
        '| Child - parent | Common end | Common evaluations | Best PSNR delta | Best SSIM delta | Post-5000 PSNR delta |',
        '|---|---:|---:|---:|---:|---:|']
    for pair in pairs:
        best, post = pair['delta_common_best'] or {}, pair['delta_common_postfork_best'] or {}
        values = [best.get(arch.METRICS[0]), best.get(arch.METRICS[1]), post.get(arch.METRICS[0])]
        scores = ' | '.join(f'{value:+.6f}' if value is not None else '-' for value in values)
        lines.append(f'| {pair["child"]} - {pair["parent"]} | {pair["common_end_step"]} '
                     f'| {len(pair["common_steps"])} | {scores} |')
    payload=dict(runs=rows,comparisons=pairs,acquisition_protocol=manifest['acquisition_protocol'],
                 source_schedule=manifest.get('source_schedule'))
    arch.dump_json(suite/'capacity_tv_report.json',payload)
    (suite/'capacity_tv_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (suite/'capacity_tv_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    print('\n'.join(lines))
    return payload


def run(args):
    suite=args.suite.resolve()
    manifest=verify(suite)
    args.original_root,args.defer_report=None,True
    if not args.dry_run:
        subprocess.run([sys.executable,'-c',
            'import torch,odl,astra,wandb,scipy,skimage; assert torch.cuda.is_available(); assert astra.use_cuda()'],check=True)
    try:
        if args.phase in ('all','warmup'):
            args.ids=[e['id'] for e in manifest['experiments'] if e['condition'] in WARMUPS.values()]
            arch.run(args)
        if args.phase in ('all','branches'):
            if args.dry_run and any(load_row(suite,manifest,unique(manifest,w))['status']!='complete' for w in WARMUPS.values()):
                print('Dry run: 7 continuation commands become available after the 2 common warmups; no jobs started.')
            else:
                bind_priors(suite,manifest)
                args.ids=[e['id'] for e in manifest['experiments'] if e['condition'] in BRANCHES
                    and (not args.conditions or e['condition'] in args.conditions)]
                if args.ids:
                    arch.run(args)
        if args.phase in ('all','standalone'):
            args.ids=[e['id'] for e in manifest['experiments'] if e['condition'] in ('C1_freeze','C2_growth_low')
                and not e.get('reused_directory')
                and (not args.conditions or e['condition'] in args.conditions)]
            if args.ids:
                arch.run(args)
    finally:
        if not args.dry_run:
            report(suite)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--source-suite',type=Path,default=Path('results/medgemma_v2_abdomen6_s2027'))
    p.add_argument('--gradient-fraction',type=float,default=.1)
    r=sub.add_parser('run'); r.add_argument('--suite',type=Path,required=True)
    r.add_argument('--phase',choices=['all','warmup','branches','standalone'],default='all')
    r.add_argument('--conditions',nargs='+',choices=list(ARMS)[1:])
    r.add_argument('--gpus',nargs='+',default=['0','1'])
    r.add_argument('--workers-per-gpu',type=int,default=1)
    r.add_argument('--cpu-threads-per-worker',type=int,default=1)
    r.add_argument('--wandb-mode',choices=['online','offline','disabled'],default='offline')
    r.add_argument('--wandb-project',default='3dgr-v2-capacity-tv')
    r.add_argument('--wandb-entity',default='3dgr')
    r.add_argument('--retry',action='store_true'); r.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('report'); q.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare': prepare(args)
    elif args.command=='report': report(args.suite)
    else: run(args)


if __name__=='__main__':
    main()
