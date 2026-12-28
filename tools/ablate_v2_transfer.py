"""Transfer the v2 full-FBP growth/edge-TV contrast to one new 6-view scene.

One execution per measured arm and no abdomen rerun. The two warmups are
shared checkpoints, not extra measured conditions. Existing identical v2 V0
controls are verified and reused; completed identical growth/TV runs abort.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as capacity

SCENES = tuple(scene for scene in v2.SCENES if scene != 'abdomen')
MEASURED = ('C0_native', 'C3_growth_full', 'T4_growth_edge')
WARMUPS = ('W_fixed', 'W_growth_full')


def make_configs(native, fraction=.1):
    expected = dict(num_proj=6, acquisition_protocol='unified_ct_v2',
        projection_loss_normalization='voxel', gaussian_budget_policy='hard_cap',
        num_gaussian=50000, max_gaussians=300000, low_reso_stage=5000,
        low_reso_supervision_mode='interleaved', initialization_downsample_mode='interleaved',
        density_operations=dict(clone=True, split=True, prune=True), do_density_control=True,
        tv_weight=0)
    problems = [f'{key}={native.get(key)!r}, expected {wanted!r}'
                for key, wanted in expected.items() if native.get(key) != wanted]
    if native.get('data') not in SCENES:
        problems.append(f'data={native.get("data")!r}, expected one of {SCENES}')
    if native.get('med_guidance', {}).get('enabled'):
        problems.append('med_guidance.enabled must be false')
    if native.get('max_iter', 0) <= 6000:
        problems.append('max_iter must exceed 6000')
    if not 0 < fraction <= 1:
        problems.append('gradient_fraction must be in (0, 1]')
    if problems:
        raise ValueError('Unsupported native v2 config: ' + '; '.join(problems))
    growth = copy.deepcopy(native)
    growth.update(early_stop_patience=0, freeze_densify_after_low_res=True,
        densify_until_iter=min(native['densify_until_iter'], 5000),
        growth_comparison_initialization='full', growth_comparison_full_step=5000,
        fixed_gaussian_count=0, shared_prior_checkpoint_sha256='',
        frozen_regularization_mode='none', frozen_gradient_fraction=fraction,
        frozen_regularization_ramp=200, export_frozen_volume_prior=False,
        checkpoint_interval=1000)
    fixed = copy.deepcopy(native)
    fixed.update(num_gaussian=300000, max_gaussians=300000, fixed_gaussian_count=300000,
        fixed_budget_initialization='full_resolution_fbp', do_density_control=False,
        density_operations=dict(clone=False, split=False, prune=False),
        early_stop_patience=0, frozen_regularization_mode='none',
        frozen_regularization_ramp=200, frozen_gradient_fraction=fraction,
        frozen_fork_step=5000, export_frozen_volume_prior=False, checkpoint_interval=1000)
    return dict(C0_native=copy.deepcopy(native),
        W_fixed=dict(copy.deepcopy(fixed), stop_after_step=5000, export_frozen_volume_prior=True),
        W_growth_full=dict(copy.deepcopy(growth), stop_after_step=5000),
        C3_growth_full=copy.deepcopy(growth),
        T4_growth_edge=dict(copy.deepcopy(growth), frozen_regularization_mode='structure'))


def prior_runs(scene, seed, configs, target):
    """Find same-config measured runs in project result suites before scheduling."""
    matches = {name: [] for name in MEASURED}
    result_root = ROOT/'results'
    if not result_root.exists():
        return matches
    for path in result_root.rglob('manifest.json'):
        if target == path.parent.resolve():
            continue
        try:
            manifest = arch.read_manifest(path.parent)
        except (OSError, ValueError, KeyError):
            continue
        if manifest.get('acquisition_protocol') != v2.protocol_record():
            continue
        for exp in manifest.get('experiments', []):
            if (exp.get('scene') != scene or exp.get('views') != 6
                    or exp.get('seed') != seed or exp.get('repeat') != 1):
                continue
            name = 'C0_native' if exp.get('condition') == 'V0_3dgr' else exp.get('condition')
            if name not in configs or name not in MEASURED:
                continue
            try:
                old_config = yaml.safe_load((path.parent/exp['config']).read_text(encoding='utf-8-sig'))
            except (OSError, ValueError, KeyError):
                continue
            # A completed growth branch receives this checkpoint digest only
            # after its warmup. It is provenance, not a separate intervention.
            old_config.pop('shared_prior_checkpoint_sha256', None)
            candidate = dict(configs[name])
            candidate.pop('shared_prior_checkpoint_sha256', None)
            candidate = yaml.safe_load(yaml.safe_dump(candidate, sort_keys=False))
            if old_config != candidate:
                continue
            receipt = arch.latest_receipt(path.parent, exp)
            if receipt and receipt.get('status') in ('complete', 'running'):
                matches[name].append((path.parent, exp, receipt))
    return matches


def reusable_control(matches, cfg, protocol, expected_steps):
    if len(matches) > 1:
        raise ValueError('Multiple identical completed C0 candidates; choose one explicitly')
    if not matches:
        return None
    source, exp, receipt = matches[0]
    if receipt['status'] != 'complete' or receipt.get('exit_code') != 0:
        raise ValueError(f'An identical V0 is already running in {source}; no duplicate is scheduled')
    source_kind = arch.read_manifest(source).get('kind')
    if source_kind == 'medgemma_unified_v2':
        v2.verify(source)
    elif source_kind == 'v2_growth_edge_transfer':
        verify(source)
    else:
        raise ValueError(f'Existing V0 in {source} has an unrecognized provenance')
    directory = (source/receipt['run_directory']).resolve()
    row = arch.collect_run(directory, exp.get('expected_steps', expected_steps))
    audit = v2.audit_run(directory, cfg, protocol, exp.get('expected_steps', expected_steps))
    if row['status'] != 'complete' or audit['audit_errors']:
        raise ValueError(f'Existing V0 in {source} is not auditable: {audit["audit_errors"]}')
    return source, exp, directory


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite: {suite}')
    native_root = v2.resolve_baseline_root(args.baseline_root, scenes=(args.scene,), views=(6,))
    native_path = native_root/'configs'/f'{args.scene}_6.yaml'
    original = yaml.safe_load(native_path.read_text(encoding='utf-8-sig'))
    native = v2.make_configs(original, args.seed, save_images=False)['V0_3dgr']
    dataset = (native_root/original['img_path']).resolve()
    native['img_path'] = v2.source_path(dataset)
    configs = make_configs(native, args.gradient_fraction)
    protocol = v2.protocol_record()
    native_protocol = native_root/'ct_protocol/unified_v2.json'
    if native_protocol.is_file() and arch.digest(native_protocol) != arch.digest(v2.PROTOCOL_ROOT/'unified_v2.json'):
        raise ValueError('Native and training CT protocol files differ')
    if arch.digest(ROOT/'models/gaussian_budget.py') != arch.digest(native_root/'models/gaussian_budget.py'):
        raise ValueError('Copied Gaussian-budget selection differs from native 3DGR')
    found = prior_runs(args.scene, args.seed, configs, suite)
    for name in ('C3_growth_full', 'T4_growth_edge'):
        if found[name]:
            raise ValueError(f'{name} already has an identical completed/running experiment in '
                             f'{found[name][0][0]}; no duplicate is scheduled')
    reused = reusable_control(found['C0_native'], native, protocol, native['max_iter'])
    pins = arch.source_hashes()
    for path in (ROOT/'tools/ablate_v2.py', ROOT/'tools/ablate_v2_capacity_tv.py',
                 ROOT/'tools/v2_tv_common.py', ROOT/'tools/ablate_v2_transfer.py',
                 ROOT/'models/gaussian_budget.py',
                 *sorted(v2.PROTOCOL_ROOT.glob('*.py')), v2.PROTOCOL_ROOT/'unified_v2.json',
                 native_path, native_root/'train_ct_recon.py', native_root/'models/gaussian_model.py',
                 native_root/'models/gaussian_budget.py', native_root/'data.py', native_root/'utils.py'):
        pins[v2.source_path(path)] = arch.digest(path)
    if native_protocol.is_file():
        pins[v2.source_path(native_protocol)] = arch.digest(native_protocol)
    external = {}
    if reused:
        source, exp, directory = reused
        for path in (source/'manifest.json', source/exp['config'], directory/'train_log.jsonl'):
            external[str(path)] = arch.digest(path)
    manifest = dict(version=1, kind='v2_growth_edge_transfer',
        created=time.strftime('%Y-%m-%dT%H:%M:%S'), scene=args.scene, views=6,
        seed=args.seed, repeats=1, steps=native['max_iter'], fork_step=5000,
        gradient_fraction=args.gradient_fraction, baseline_root=v2.source_path(native_root),
        protocol_root=v2.source_path(v2.PROTOCOL_ROOT), acquisition_protocol=protocol,
        source_sha256=pins, external_sha256=external,
        datasets=[dict(path=v2.source_path(dataset), sha256=arch.digest(dataset))],
        experiments=[], selection_scope='same_volume_gt_oracle_matched_evaluation_steps')
    (suite/'configs').mkdir(parents=True)
    for name, cfg in configs.items():
        config_path = suite/'configs'/f'{args.scene}_v6_{name}_s{args.seed}.yaml'
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        exp = dict(id=f'{args.scene}_v6_{name}', condition=name, scene=args.scene, views=6,
            seed=args.seed, repeat=1, parent=None, config=config_path.relative_to(suite).as_posix(),
            config_sha256=arch.digest(config_path),
            expected_steps=5000 if name in WARMUPS else native['max_iter'])
        if name == 'C0_native' and reused:
            exp.update(reused_directory=str(reused[2]), reused_from=str(reused[0]))
        manifest['experiments'].append(exp)
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {args.scene}/6, seed {args.seed}: C3 and T4 once each; '
          f'V0 {"reused" if reused else "new once"}. Two shared warmups; no training started.')


def verify(suite):
    suite = Path(suite).resolve()
    manifest = arch.read_manifest(suite)
    if (manifest.get('kind') != 'v2_growth_edge_transfer'
            or manifest['acquisition_protocol'] != v2.protocol_record()
            or (ROOT/manifest['protocol_root']).resolve() != v2.PROTOCOL_ROOT):
        raise ValueError('This is not a matching v2 growth/edge transfer suite')
    arch.verify_suite(suite, manifest)
    for path, expected in manifest['external_sha256'].items():
        if arch.digest(path) != expected:
            raise ValueError(f'Pinned checkpoint/control changed: {path}')
    return manifest


def report(suite):
    suite = Path(suite).resolve()
    manifest = verify(suite)
    rows = [capacity.load_row(suite, manifest, exp) for exp in manifest['experiments']]
    index = {row['condition']: row for row in rows}
    growth_warm = index['W_growth_full']
    for name in MEASURED:
        row = index[name]
        warm = growth_warm if name in ('C3_growth_full', 'T4_growth_edge') and growth_warm['status']=='complete' else None
        row.update(capacity.history_metrics(row, warm))
    pairs = []
    for child, parent in (('T4_growth_edge','C3_growth_full'),
                          ('C3_growth_full','C0_native'), ('T4_growth_edge','C0_native')):
        a,b = index[child],index[parent]
        if a['status']=='complete' and b['status']=='complete':
            pairs.append(capacity.compare_history(a,b,manifest['fork_step']))
    if index['C3_growth_full']['status']=='complete' and index['T4_growth_edge']['status']=='complete':
        first = capacity.unique(manifest,'C3_growth_full')['resume_sha256']
        second = capacity.unique(manifest,'T4_growth_edge')['resume_sha256']
        if first != second:
            raise ValueError('C3 and T4 did not share the exact growth checkpoint')
    payload = dict(scene=manifest['scene'], views=6, seed=manifest['seed'],
                   rows=rows, comparisons=pairs, acquisition_protocol=manifest['acquisition_protocol'],
                   primary_contrast='T4_growth_edge - C3_growth_full',
                   primary_contrast_shared_checkpoint=bool(
                       capacity.unique(manifest,'C3_growth_full').get('resume_sha256')
                       and capacity.unique(manifest,'C3_growth_full').get('resume_sha256')
                       == capacity.unique(manifest,'T4_growth_edge').get('resume_sha256')))
    arch.dump_json(suite/'transfer_report.json',payload)
    output=[]
    for name in MEASURED:
        row=index[name]
        best=row.get('whole_best') or {}
        output.append(dict(condition=name,status=row['status'],best_step=best.get('step'),
            psnr=best.get(arch.METRICS[0]),ssim=best.get(arch.METRICS[1]),mse=best.get(arch.METRICS[2]),
            stopped_iteration=row.get('stopped_iteration'),reused_from=row.get('reused_from')))
    with (suite/'transfer_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    print(f'{manifest["scene"]}/6 seed={manifest["seed"]}')
    print('Primary paired contrast: T4 - C3 from the same exact 5000-step checkpoint. '
          'V0 comparisons use an independent run.')
    for row in output:
        print(f'{row["condition"]}: {row["status"]}, best PSNR={row["psnr"]}, '
              f'SSIM={row["ssim"]}, step={row["best_step"]}')
    for pair in pairs:
        delta=pair['delta_common_best'] or {}
        print(f'{pair["child"]} - {pair["parent"]}: common end={pair["common_end_step"]}, '
              f'best PSNR delta={delta.get(arch.METRICS[0])}, '
              f'best SSIM delta={delta.get(arch.METRICS[1])}')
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
            args.ids=[e['id'] for e in manifest['experiments'] if e['condition'] in WARMUPS]
            arch.run(args)
        if args.phase in ('all','branches'):
            if args.dry_run and any(capacity.load_row(suite,manifest,capacity.unique(manifest,name))['status']!='complete'
                                    for name in WARMUPS):
                print('Dry run: C3/T4 continuations need both completed warmups; no jobs started.')
            else:
                capacity.bind_priors(suite,manifest)
                args.ids=[e['id'] for e in manifest['experiments'] if e['condition'] in ('C3_growth_full','T4_growth_edge')]
                arch.run(args)
        if args.phase in ('all','baseline'):
            args.ids=[e['id'] for e in manifest['experiments'] if e['condition']=='C0_native'
                      and not e.get('reused_directory')]
            if args.ids:
                arch.run(args)
    finally:
        if not args.dry_run:
            report(suite)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--scene',choices=SCENES,required=True)
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--baseline-root',type=Path)
    p.add_argument('--gradient-fraction',type=float,default=.1)
    r=sub.add_parser('run')
    r.add_argument('--suite',type=Path,required=True)
    r.add_argument('--phase',choices=('all','warmup','branches','baseline'),default='all')
    r.add_argument('--gpus',nargs='+',default=['0','1'])
    r.add_argument('--workers-per-gpu',type=int,default=1)
    r.add_argument('--cpu-threads-per-worker',type=int,default=1)
    r.add_argument('--wandb-mode',choices=('online','offline','disabled'),default='offline')
    r.add_argument('--wandb-project',default='3dgr-v2-growth-edge-transfer')
    r.add_argument('--wandb-entity',default='3dgr')
    r.add_argument('--retry',action='store_true')
    r.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('report');q.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args)
    elif args.command=='report':report(args.suite)
    else:run(args)


if __name__=='__main__':
    main()
