"""Common-checkpoint semantic mechanism experiment, abdomen six views only.

Two warmups are reused by eight mechanism or five tissue branches each. No GT is used for inference,
regularization calibration, or target selection. Reports print to stdout only.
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
from med_guidance.guidance_config import GuidanceConfig

ARMS = {
    'T0_observe': ('none', 'none'),
    'T1_uniform_tv': ('uniform', 'none'),
    'T2_structure_tv': ('structure', 'none'),
    'T3_semantic_tv': ('semantic', 'none'),
    'T4_shuffled_tv': ('shuffled', 'none'),
    'T5_semantic_birth': ('none', 'true'),
    'T6_shuffled_birth': ('none', 'shuffled'),
    'T7_observe_repeat': ('none', 'none'),
}
COMPARISONS = [('T7_observe_repeat','T0_observe'), ('T1_uniform_tv','T0_observe'),
    ('T2_structure_tv','T1_uniform_tv'), ('T3_semantic_tv','T2_structure_tv'),
    ('T3_semantic_tv','T1_uniform_tv'), ('T3_semantic_tv','T4_shuffled_tv'),
    ('T3_semantic_tv','T0_observe'), ('T5_semantic_birth','T0_observe'),
    ('T5_semantic_birth','T6_shuffled_birth')]
TISSUE_ARMS = {
    'U0_structure': ('structure', 'none'),
    'U1_intensity_proxy': ('tissue_intensity', 'none'),
    'U2_med_tissue': ('tissue', 'none'),
    'U3_labels_swapped': ('tissue_swapped', 'none'),
    'U4_structure_repeat': ('structure', 'none'),
}
TISSUE_COMPARISONS = [('U4_structure_repeat','U0_structure'),
    ('U1_intensity_proxy','U0_structure'), ('U2_med_tissue','U0_structure'),
    ('U2_med_tissue','U1_intensity_proxy'), ('U2_med_tissue','U3_labels_swapped')]
ALLOCATION_MODES = {'V0_observe':'off','V1_physical_move':'physical',
                    'V2_med_move':'semantic','V3_shuffled_move':'shuffled'}
ALLOCATION_ARMS = {name:('none','none') for name in ALLOCATION_MODES}
ALLOCATION_COMPARISONS = [('V1_physical_move','V0_observe'),('V2_med_move','V1_physical_move'),
                          ('V2_med_move','V3_shuffled_move'),('V2_med_move','V0_observe')]
KERNEL_MODES = {'K0_observe':'off','K1_legacy_move':'physical','K2_local_physical':'physical',
                'K3_local_med':'semantic','K4_local_shuffled':'shuffled'}
KERNEL_ARMS = {name:('none','none') for name in KERNEL_MODES}
KERNEL_COMPARISONS = [('K1_legacy_move','K0_observe'),('K2_local_physical','K0_observe'),
    ('K2_local_physical','K1_legacy_move'),('K3_local_med','K2_local_physical'),
    ('K3_local_med','K4_local_shuffled'),('K3_local_med','K0_observe')]


def design_arms(design):
    if design not in ('mechanisms', 'tissues', 'allocation', 'kernel_allocation'):
        raise ValueError('Unknown mechanism design')
    if design == 'kernel_allocation':
        return KERNEL_ARMS
    if design == 'allocation':
        return ALLOCATION_ARMS
    return TISSUE_ARMS if design == 'tissues' else ARMS


def make_configs(base, seed=2027, steps=8000, fork_step=5000, gradient_fraction=.1,
                 model_path=GuidanceConfig.model_path, save_images=False, design='mechanisms',
                 tissue_query_mode='global_grid', tissue_patch_selection='mean_stratified'):
    if not int(base['low_reso_stage']) <= fork_step < 6000 < steps:
        raise ValueError('Need low_reso_stage <= fork_step < 6000 < steps')
    adapter = mainline.make_semantic_adapter_configs(base, seed, steps, patience=0,
        save_images=save_images, model_path=model_path, inference_slots=1)
    warmup = copy.deepcopy(adapter['S1_physical'])
    warmup['stop_after_step'] = fork_step
    # Keep max_iter and every LR/supervision setting identical to branches.
    cfg = copy.deepcopy(adapter['S2_observe_adapter'])
    cfg['med_guidance'].update(semantic_update_iters=[fork_step],
        semantic_reference_late_fork=True,
        semantic_fusion='axial_consensus_support', semantic_consensus_min_iou=.1,
        regularization_start_iter=fork_step, regularization_gradient_fraction=gradient_fraction,
        regularization_edge_strength=.75, regularization_ramp_iters=200)
    if design in ('tissues','allocation','kernel_allocation'):
        cfg['med_guidance'].update(semantic_task='tissue_grid', semantic_fusion='tissue_grid',
            semantic_allowed_structures=['bone', 'soft_tissue'], tissue_grid_size=8,
            semantic_min_adjacent_support=2, tissue_regularization_strength=.25,
            roi_min_confidence=.6, max_new_tokens=3072)
        cfg['med_guidance']['tissue_query_mode'] = tissue_query_mode
        cfg['med_guidance']['tissue_patch_selection'] = tissue_patch_selection
    if design in ('allocation','kernel_allocation'):
        cfg['med_guidance'].update(tissue_query_mode='single_patch',single_patch_display='full_range',
            tissue_patch_selection='tail_diverse',tissue_patch_max_cells=8,tissue_prior_use='allocation',
            regional_semantic_strategy='physical_tiebreak',regional_semantic_pool_factor=2.,
            regional_semantic_fraction=.5,regional_semantic_weight=2.,
            allocation_start_iter=fork_step,allocation_stop_iter=6000,
            allocation_interval=100,allocation_max_slots=1000,allocation_min_age=300,allocation_cooldown=500)
    if design == 'kernel_allocation':
        cfg['med_guidance'].update(tissue_patch_selection='kernel_demand',allocation_operator='local_kernel',
                                  allocation_match_semantic_dose=True)
    configs = {'W_physical': warmup}
    for name,(regularization, birth) in design_arms(design).items():
        branch = copy.deepcopy(cfg)
        branch['med_guidance'].update(regularization_mode=regularization, regional_semantic_mode=birth)
        if design == 'allocation':
            branch['med_guidance']['allocation_mode'] = ALLOCATION_MODES[name]
        if design == 'kernel_allocation':
            branch['med_guidance']['allocation_mode'] = KERNEL_MODES[name]
            if name == 'K1_legacy_move':
                branch['med_guidance']['allocation_operator'] = 'legacy_reset'
        GuidanceConfig.from_dict(branch['med_guidance'])
        configs[name] = branch
    return configs


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a new suite: {suite}')
    if args.repeats < 1 or not 0 <= args.seed < 2**32:
        raise ValueError('repeats must be positive; seed must fit uint32')
    base = yaml.safe_load((ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    configs = make_configs(base, args.seed, args.steps, args.fork_step, args.gradient_fraction,
                           args.model_path, args.save_images, args.design, args.tissue_query_mode,
                           args.patch_selection)
    manifest = dict(version=2, kind='semantic_mechanisms', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        design=args.design,
        steps=args.steps, fork_step=args.fork_step, seeds=[args.seed], repeats=args.repeats,
        selection_scope='same_volume_gt_oracle_after_common_fork',
        datasets=[dict(path=base['img_path'], sha256=arch.digest(ROOT/base['img_path']))],
        source_sha256=arch.source_hashes(), experiments=[])
    manifest['source_sha256']['tools/ablate_semantic_mechanisms.py'] = arch.digest(Path(__file__))
    (suite/'configs').mkdir(parents=True)
    for repeat in range(1,args.repeats+1):
        for name, original in configs.items():
            config = copy.deepcopy(original)
            ident = f'abdomen_v6_{name}_r{repeat:02d}'
            if name != 'W_physical':
                config['med_guidance']['semantic_reference_cache'] = str(suite/'semantic_cache'/f'r{repeat:02d}.json')
            path = suite/'configs'/f'{ident}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            manifest['experiments'].append(dict(id=ident,condition=name,scene='abdomen',views=6,
                repeat=repeat,seed=args.seed, config=path.relative_to(suite).as_posix(),
                config_sha256=arch.digest(path), parent=None,
                expected_steps=args.fork_step if name == 'W_physical' else args.steps))
    arch.dump_json(suite/'manifest.json',manifest)
    if args.warmup_suite:
        reuse_warmups(suite, manifest, args.warmup_suite.resolve())
    print(f'Prepared {args.repeats} warmups + {args.repeats*len(design_arms(args.design))} branches. No training started.')
    print(f'All branches fork at {args.fork_step}; max_iter={args.steps}, shared schedules, exact 300000 rows.')


def reuse_warmups(suite, manifest, source):
    """Reuse already completed physical warmups, never rerun old branches.

    Configuration/physics hashes and checkpoint bytes are checked. Inference
    adapter sources may change because inference was disabled during warmup.
    """
    old = arch.read_manifest(source)
    if (old.get('kind') != 'semantic_mechanisms' or old.get('datasets') != manifest['datasets']
            or old.get('fork_step') != manifest['fork_step']):
        raise ValueError('Warmup suite has a different dataset/protocol/fork step')
    mutable_adapter = {'med_guidance/guidance_config.py', 'med_guidance/guidance_manager.py',
        'med_guidance/semantic_regularizer.py', 'med_guidance/semantic_reference.py',
        'med_guidance/semantic_volume.py', 'med_guidance/slice_sampler.py',
        'med_guidance/medgemma_localizer.py', 'med_guidance/tissue_prior.py',
        'med_guidance/localization_diagnostics.py',
        'med_guidance/tissue_patches.py',
        'med_guidance/tissue_single.py',
        'med_guidance/budgeted_allocation.py',
        'med_guidance/kernel_allocation.py',
        'med_guidance/localizer_worker.py',
        'med_guidance/scene_context.py',
        'tools/ablate_semantic_mechanisms.py'}
    for path, digest in manifest['source_sha256'].items():
        if path == 'train_ct_recon.py' and old.get('source_sha256', {}).get(path) != digest:
            # Allow ONLY the observation-binding call added after manager creation.
            # It is inert in no-inference physical warmups. Every other trainer byte
            # must match the recorded source (accept LF/CRLF transfer conventions).
            import hashlib
            text = (ROOT/path).read_text(encoding='utf-8')
            hook = '        guidance_manager.bind_query_observations(grid, ct_projector, projs)\n'
            stripped = text.replace(hook, '')
            candidates = {hashlib.sha256(v.encode()).hexdigest() for v in (stripped,stripped.replace('\n','\r\n'))}
            if text.count(hook)==1 and old.get('source_sha256', {}).get(path) in candidates:
                continue
        if path not in mutable_adapter and old.get('source_sha256', {}).get(path) != digest:
            raise ValueError(f'Physical warmup source differs: {path}; omit --warmup-suite')
    imports = []
    for exp in manifest['experiments']:
        if exp['condition'] != 'W_physical':
            continue
        candidates = [e for e in old['experiments'] if e['condition']=='W_physical'
                      and e['repeat']==exp['repeat'] and e['seed']==exp['seed']]
        if len(candidates) != 1:
            raise ValueError('Missing unique completed warmup for each repeat/seed')
        prior = candidates[0]
        old_path, new_path = source/prior['config'], suite/exp['config']
        if arch.digest(old_path) != prior['config_sha256']:
            raise ValueError('Source warmup configuration changed')
        configs = [yaml.safe_load(p.read_text(encoding='utf-8')) for p in (old_path,new_path)]
        for config in configs:
            config['med_guidance'] = GuidanceConfig.from_dict(config['med_guidance']).to_dict()
            if config['med_guidance']['semantic_enabled'] or config['med_guidance']['regularization_mode'] != 'none':
                raise ValueError('Only no-inference, no-regularization physical warmups can be reused')
        if configs[0] != configs[1]:
            raise ValueError('Warmup configurations differ; omit --warmup-suite')
        receipt = arch.latest_receipt(source,prior)
        if not receipt or receipt.get('status') != 'complete' or receipt.get('exit_code') != 0:
            raise ValueError('Source warmup did not complete successfully')
        directory = (source/receipt['run_directory']).resolve()
        summary = arch.collect_run(directory,exp['expected_steps'])
        if summary['status'] != 'complete' or summary['latest_step'] != exp['expected_steps']:
            raise ValueError('Source warmup logs do not reach the fork step')
        checkpoint = directory/'checkpoints/last_model.pth'
        digest = arch.digest(checkpoint)
        old_pins = {e.get('resume_sha256') for e in old['experiments'] if e['repeat']==exp['repeat']
                    and e.get('resume_sha256')}
        if old_pins and old_pins != {digest}:
            raise ValueError('Source warmup checkpoint differs from its pinned branches')
        imports.append((exp,receipt,directory,digest))
    for exp,receipt,directory,digest in imports:
        target = suite/'runs'/f'{exp["id"]}_s{exp["seed"]}'/'attempt_001'
        target.mkdir(parents=True,exist_ok=False)
        arch.dump_json(target/'result.json', dict(receipt, id=exp['id'], run_directory=str(directory),
            reused_from=str(source), reused_checkpoint_sha256=digest))
    bind_checkpoints(suite,manifest)
    print(f'Reused {len(imports)} completed warmups from {source}; no warmup retraining.')


def bind_checkpoints(suite, manifest):
    """Pin one completed warmup file for every branch in that repeat."""
    for repeat in range(1,manifest['repeats']+1):
        warmup = next(e for e in manifest['experiments'] if e['repeat']==repeat and e['condition']=='W_physical')
        receipt = arch.latest_receipt(suite,warmup)
        if not receipt or receipt.get('status') != 'complete':
            raise ValueError(f'Warmup r{repeat} must complete before branches')
        checkpoint = suite/receipt['run_directory']/'checkpoints/last_model.pth'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        digest = arch.digest(checkpoint)
        if receipt.get('reused_checkpoint_sha256', digest) != digest:
            raise ValueError('Reused warmup checkpoint changed')
        for exp in manifest['experiments']:
            if exp['repeat'] != repeat or exp['condition']=='W_physical':
                continue
            if exp.get('resume_sha256') not in (None,digest):
                raise ValueError('Common checkpoint changed after branches were prepared')
            exp.update(resume_checkpoint=str(checkpoint),resume_sha256=digest,fork_step=manifest['fork_step'])
    arch.dump_json(suite/'manifest.json',manifest)


def run(args):
    suite = args.suite.resolve()
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'semantic_mechanisms':
        raise ValueError('Expected a semantic_mechanisms suite')
    arch.verify_suite(suite,manifest)
    arms = design_arms(manifest.get('design','mechanisms'))
    if args.conditions and set(args.conditions) - arms.keys():
        raise ValueError('Requested conditions do not belong to this suite design')
    args.original_root = None
    args.defer_report = True
    if args.phase in ('warmup','all'):
        args.ids = [e['id'] for e in manifest['experiments'] if e['condition']=='W_physical']
        arch.run(args)
    if args.phase in ('branches','all'):
        if args.dry_run and args.phase=='all' and any(
            not arch.latest_receipt(suite,e) for e in manifest['experiments'] if e['condition']=='W_physical'):
            print('Dry run: branch commands require completed warmup checkpoints; use --phase branches later.')
            return
        bind_checkpoints(suite,manifest)
        args.ids = [e['id'] for e in manifest['experiments'] if e['condition'] in arms
                    and (not args.conditions or e['condition'] in args.conditions)]
        arch.run(args)


def report(suite):
    suite = suite.resolve()
    manifest = arch.read_manifest(suite)
    if manifest.get('kind') != 'semantic_mechanisms':
        raise ValueError('Expected a semantic_mechanisms suite')
    rows = []
    for exp in manifest['experiments']:
        row = dict(exp,status='not_run')
        receipt = arch.latest_receipt(suite,exp)
        if receipt:
            row['status'] = receipt['status']
            if receipt.get('run_directory'):
                directory = suite/receipt['run_directory']
                row.update(arch.collect_run(directory,exp['expected_steps']))
                if receipt.get('exit_code') != 0:
                    row['status'] = 'failed'
                training = arch.read_jsonl(directory/'train_log.jsonl')
                events = arch.read_jsonl(directory/'med_guidance/guidance.jsonl')
                forks = [e for e in training if e.get('event')=='fork_state']
                priors = [e for e in events if e.get('event')=='semantic_reference']
                semantic_updates = [e for e in events if e.get('event')=='semantic_update']
                regularizers = [e for e in events if e.get('event')=='regularization_prepared']
                row['fork_hash'] = forks[-1]['checkpoint_sha256'] if forks else None
                row['prior_hash'] = priors[-1]['prior_sha256'] if priors else None
                row['regularizer'] = regularizers[-1] if regularizers else {}
                row['semantic_update'] = semantic_updates[-1] if semantic_updates else {}
                row['regularization_steps_logged'] = sum(e.get('train/regularization_loss',0)>0 for e in training)
                tests = [e for e in training if e.get('event')=='test' and e['global_step'] >= manifest['fork_step']]
                row['count_violations'] = sum(e.get('test/gaussian_count')!=300000 for e in tests) if tests else None
                tissue_events = [e for e in events if e.get('event')=='tissue_prior']
                row['tissue_prior'] = tissue_events[-1] if tissue_events else {}
                transports = [e for e in events if e.get('event')=='budgeted_allocation']
                row['allocation_events'] = transports
        rows.append(row)
    print('Common-checkpoint MedGemma mechanisms: abdomen six views, seed 2027 by default.')
    print('W is the physical warmup. Branch best PSNR is selected after the fork; SSIM/MSE use the SAME step.')
    print('This is same-case GT oracle evaluation. It is not held-out patient validation.')
    tissue_design = manifest.get('design') == 'tissues'
    kernel_design = manifest.get('design') == 'kernel_allocation'
    allocation_design = manifest.get('design') in ('allocation','kernel_allocation')
    if tissue_design:
        print('All U arms retain global structural TV. Tissue feedback is the only changed constraint.')
        print('U1 is an uncalibrated intensity proxy; U2 uses MedGemma; U3 swaps the two class labels; U4 repeats U0.')
        print('Tissue TV gradients match U0 in total L2 norm on the frozen reference; later gradients can differ.')
    if allocation_design:
        if kernel_design:
            print('K0 observes; K1 resets distant kernels; K2 moves local kernels using actual projector gradients; K3/K4 rerank with true/shuffled two-channel support.')
            print('Queries follow physical kernel demand. Local moves preserve shape/intensity/Adam and move <=1 voxel; no 3D benefit is assumed.')
        else:
            print('V0 is the exact-300k physical observation control; V1 moves slots using ray demand; V2 adds anatomical support; V3 shuffles its spatial blocks.')
        print('All arms share one frozen prior. No added semantic TV. Actual observed-ray MSE checks both source removal and target insertion.')
        print('One confirmed tissue class can support allocation; unknown stays neutral. This does not establish two-class segmentation or 3D improvement.')
    mainline.print_run_table(rows)
    pairs=[]
    index={(r['repeat'],r['condition']):r for r in rows}
    for repeat in range(1,manifest['repeats']+1):
        comparisons = KERNEL_COMPARISONS if kernel_design else ALLOCATION_COMPARISONS if allocation_design else TISSUE_COMPARISONS if tissue_design else COMPARISONS
        for child,parent in comparisons:
            a,b=index.get((repeat,child),{}),index.get((repeat,parent),{})
            if a.get('status')==b.get('status')=='complete':
                pair=mainline.peak_comparison(a,b)
                pair['initialization']='matched_fork' if a.get('fork_hash') and a['fork_hash']==b.get('fork_hash') else 'UNVERIFIED'
                pair['shared_prior']='matched' if a.get('prior_hash') and a['prior_hash']==b.get('prior_hash') else 'UNVERIFIED'
                pairs.append(pair)
    mainline.print_pair_table(pairs)
    print('\nMean paired differences (no statistical significance claimed from two repeats):')
    for item in mainline.summarize_pairs(pairs):
        print(f'{item["child"]} - {item["parent"]}: n={item["n"]}, '
              + ', '.join(f'{k}={v:+.6f}' for k,v in item['mean_delta'].items()))
    for pair in pairs:
        print(f'{pair["child"]}/{pair["parent"]} r{pair["repeat"]}: fork={pair["initialization"]}, prior={pair["shared_prior"]}')
        for step in ('6000',str(manifest['steps'])):
            values=pair['delta_at_step'].get(step,pair['delta_at_step'].get(int(step)))
            if values:
                print(f'  fixed step {step}: '+', '.join(f'{k}={v:+.6f}' for k,v in values.items()))
    for row in rows:
        if row['condition']=='W_physical':
            continue
        regularizer=row.get('regularizer',{})
        semantic=row.get('semantic_update',{})
        print(f'{row["condition"]} r{row["repeat"]}: count_violations={row.get("count_violations")}, '
              f'regularization_logs={row.get("regularization_steps_logged")}, '
              f'coefficient={regularizer.get("coefficient")}, mean_weights={regularizer.get("mean_weights")}, '
              f'reference={regularizer.get("reference_sha256")}')
        print(f'  support_coverage={semantic.get("semantic_nonzero_fraction")}, labels={semantic.get("accepted_structure_counts")}, '
              f'weight_changes={regularizer.get("mean_absolute_weight_changes")}')
        if tissue_design:
            print(f'  tissue_prior={row.get("tissue_prior")}, used_tissue_coverage={regularizer.get("tissue_coverage")}, '
                  f'actual_gradient_fraction={regularizer.get("actual_reference_gradient_fraction")}, '
                  f'residual_from_structure={regularizer.get("mean_absolute_residual_from_structure")}')
        if allocation_design:
            events = row.get('allocation_events',[])
            accepted = [e for e in events if e.get('moved',0)>0]
            peak = row.get('best',{}).get('step')
            before_peak = [e for e in accepted if peak is not None and e['completed_steps']<=peak]
            from collections import Counter
            print(f'  allocation_events={len(events)}, accepted={len(accepted)}, moved={sum(e["moved"] for e in accepted)}, '
                  f'semantic_changed_accepted={sum(e.get("semantic_changed_accepted",0) for e in accepted)}, '
                  f'moved_before_best={sum(e["moved"] for e in before_peak)}, '
                  f'semantic_changed_before_best={sum(e.get("semantic_changed_accepted",0) for e in before_peak)}, '
                  f'reasons={dict(Counter(e.get("reason") for e in events))}')
    return dict(runs=rows,comparisons=pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--design',choices=['mechanisms','tissues','allocation','kernel_allocation'],default='mechanisms')
    p.add_argument('--tissue-query-mode',choices=['global_grid','patch_batches','single_patch'],default='global_grid')
    p.add_argument('--patch-selection',choices=['mean_stratified','tail_diverse'],default='mean_stratified')
    p.add_argument('--warmup-suite',type=Path,help='Reuse compatible completed W_physical checkpoints; do not retrain')
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--fork-step',type=int,default=5000)
    p.add_argument('--gradient-fraction',type=float,default=.1)
    p.add_argument('--model-path',default=GuidanceConfig.model_path)
    p.add_argument('--save-images',action='store_true')
    r=sub.add_parser('run')
    r.add_argument('--suite',type=Path,required=True)
    r.add_argument('--phase',choices=['all','warmup','branches'],default='all')
    r.add_argument('--conditions',nargs='+',choices=list(ARMS)+list(TISSUE_ARMS)+list(ALLOCATION_ARMS)+list(KERNEL_ARMS))
    r.add_argument('--gpus',nargs='+',default=['0','1'])
    r.add_argument('--workers-per-gpu',type=int,default=8)
    r.add_argument('--cpu-threads-per-worker',type=int,default=1)
    r.add_argument('--wandb-mode',choices=['online','offline','disabled'],default='online')
    r.add_argument('--wandb-project',default='3dgr-semantic-mechanisms')
    r.add_argument('--wandb-entity',default='3dgr')
    r.add_argument('--retry',action='store_true')
    r.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('report')
    q.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':
        prepare(args)
    elif args.command=='run':
        run(args)
    else:
        report(args.suite)


if __name__=='__main__':
    main()
