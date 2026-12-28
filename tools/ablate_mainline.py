"""Five-scene coarse ablations with independent per-run best checkpoints/early stop.

prepare/report are CPU-only; run uses the existing multi-worker GPU scheduler.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from med_guidance.guidance_config import GuidanceConfig
from tools import ablate_architecture as arch

SCENES = ('abdomen', 'chest', 'foot', 'head', 'jaw')
CONDITIONS = {
    'C0_3dgr': (None, 'Original 3DGR density/low-resolution algorithm; shared configured-start angles'),
    'C1_physics': ('C0_3dgr', 'Full-reference low geometry + pooled initialization and supervision'),
    'C2_capacity': ('C1_physics', 'Hard cap, stable clone, zero split quota, allocation through transition'),
    'C3_priority': ('C2_capacity', 'Temporal gradient EMA + reconstruction structure rank clone candidates'),
    'C4_med_observe': ('C3_priority', 'MedGemma observation only; preserve training RNG'),
    'C5_semantic_priority': ('C4_med_observe', 'Semantic importance enters clone priority only'),
}
GROWTH_CONDITIONS = {
    'GR0_fast_observe': (None, 'Current C4: full budget available, MedGemma observation only'),
    'GR1_fast_semantic': ('GR0_fast_observe', 'Current C5: full budget available, semantic priority'),
    'GR2_ramp_observe': ('GR0_fast_observe', 'Scheduled capacity + shared event limit, observation only'),
    'GR3_ramp_semantic': ('GR2_ramp_observe', 'Same scheduled capacity and event limit, semantic priority'),
}
GROWTH_KNOTS = ((0, 50000), (2000, 150000), (4000, 240000), (6000, 300000))
MODULE_CONDITIONS = {
    'M0_3dgr': (None, 'Original 3DGR algorithm reference; shared configured-start angles'),
    'M1_physics': ('M0_3dgr', 'Consistent physical/low-resolution protocol; calibration, not a claimed innovation'),
    'M2_capacity': ('M1_physics', 'Stable capacity-control package; no priority ranking'),
    'M3_temporal': ('M2_capacity', 'Gradient EMA ranks eligible clone candidates; structure term off'),
    'M4_structure': ('M3_temporal', 'Add reconstructed-volume structure term to allocation priority'),
    'M5_med_observe': ('M4_structure', 'MedGemma observation without semantic feedback; RNG preserved'),
    'M6_full': ('M5_med_observe', 'Add medical semantic importance to allocation priority only'),
    'M7_no_temporal': ('M6_full', 'Remove only gradient-EMA score term from full method'),
    'M8_no_structure': ('M6_full', 'Remove only reconstructed-structure score term from full method'),
}


REGIONAL_CONDITIONS = {
    'P0_3dgr_new': (None, 'MAIN BASELINE: new-protocol 3DGR (previous M1)'),
    'P1_capacity': ('P0_3dgr_new', 'Stable capacity baseline (previous M2)'),
    'P2_reserve_clone': ('P1_capacity', 'Reserve 10% until 3000; release through 6000; stable clone'),
    'P3_physical': ('P2_reserve_clone', 'Replace active admissions with projection-demand regional births'),
    'P4_observe': ('P3_physical', 'Shared trained-reconstruction MedGemma prior, no feedback'),
    'P5_semantic': ('P4_observe', 'Medical support changes physical-demand regional quotas only'),
    'P6_shuffled': ('P5_semantic', 'Same prior values, spatial blocks shuffled; same birth operator'),
}
FULL_BUDGET_CONDITIONS = {
    'F0_capacity': (None, 'P1-style early capacity + exact 300k maintenance from completed step 3000'),
    'F1_physical': ('F0_capacity', 'Same exact count; projection-demand regional admission before clone refill'),
    'F2_observe': ('F1_physical', 'Shared MedGemma reference without semantic feedback'),
    'F3_semantic': ('F2_observe', 'Same exact count; true semantic regional quotas'),
    'F4_shuffled': ('F3_semantic', 'Same prior histogram and exact count; spatially shuffled semantic quotas'),
}
SEMANTIC_ADAPTER_CONDITIONS = {
    'S0_3dgr_new': (None, 'MAIN BASELINE: new-protocol original 3DGR (configured-start angles)'),
    'S1_physical': ('S0_3dgr_new', 'Exact-300k projection-demand physical backbone; no MedGemma inference'),
    'S2_observe_adapter': ('S1_physical', 'Relative multicontrast axial context and consensus prior; no feedback'),
    'S3_semantic_adapter': ('S2_observe_adapter', 'Bounded semantic tie-break inside high physical-demand candidates'),
    'S4_shuffled_adapter': ('S3_semantic_adapter', 'Same bounded tie-break with block-shuffled frozen prior'),
}


def make_semantic_adapter_configs(base, *args, **kwargs):
    """Test the MedGemma adapter as one module on the strongest physical arm."""
    regional = make_regional_configs(base, *args, **kwargs)
    full = make_full_budget_configs(base, *args, **kwargs)
    configs = {'S0_3dgr_new': copy.deepcopy(regional['P0_3dgr_new']),
               'S1_physical': copy.deepcopy(full['F1_physical'])}
    observe = copy.deepcopy(full['F2_observe'])
    observe['med_guidance'].update(
        slice_stride=8, semantic_input_mode='relative_multicontrast',
        semantic_axis_mode='axial_context', semantic_context_radius=2,
        semantic_allowed_structures=['liver', 'spleen', 'kidney', 'left kidney', 'right kidney',
            'vertebral column', 'bowel', 'abdominal wall', 'pelvic bone'],
        roi_min_confidence=.5, roi_max_area_fraction=.5,
        semantic_fusion='axial_consensus_boundary', semantic_min_adjacent_support=2,
        semantic_boundary_width=2, regional_semantic_strategy='physical_tiebreak',
        regional_semantic_fraction=.20, regional_semantic_pool_factor=2.)
    configs['S2_observe_adapter'] = copy.deepcopy(observe)
    observe['med_guidance']['regional_semantic_mode'] = 'true'
    configs['S3_semantic_adapter'] = copy.deepcopy(observe)
    observe['med_guidance']['regional_semantic_mode'] = 'shuffled'
    configs['S4_shuffled_adapter'] = copy.deepcopy(observe)
    for value in configs.values():
        GuidanceConfig.from_dict(value['med_guidance'])
    return configs


def make_full_budget_configs(base, *args, **kwargs):
    regional = make_regional_configs(base, *args, **kwargs)
    parents = ('P2_reserve_clone','P3_physical','P4_observe','P5_semantic','P6_shuffled')
    configs = {}
    for name, parent in zip(FULL_BUDGET_CONDITIONS, parents):
        cfg = copy.deepcopy(regional[parent])
        cfg['med_guidance'].update(full_budget_enabled=True, full_budget_start_step=3000,
                                   regional_reserve_fraction=0.)
        GuidanceConfig.from_dict(cfg['med_guidance'])
        configs[name] = cfg
    return configs


def make_regional_configs(base, *args, **kwargs):
    if base['data'] != 'abdomen' or int(base['num_proj']) != 6:
        raise ValueError('abdomen_regional supports only abdomen, 6 views')
    original = make_mainline_configs(base, *args, **kwargs)
    if (base['num_gaussian'], base['max_gaussians'], base['densification_interval']) != (50000,300000,100):
        raise ValueError('Regional design expects 50k initial, 300k cap and density interval 100')
    if original['C2_capacity']['densify_until_iter'] != 6000:
        raise ValueError('Regional design expects transition/density end at 6000')
    configs = {'P0_3dgr_new': copy.deepcopy(original['C1_physics']),
               'P1_capacity': copy.deepcopy(original['C2_capacity'])}
    cfg = copy.deepcopy(original['C2_capacity'])
    cfg['med_guidance'].update(regional_budget_enabled=True,
        regional_start_iter=3000, regional_stop_iter=6000, regional_reserve_fraction=.10,
        regional_max_add=1000, regional_bins=4, regional_cell_size=4,
        regional_semantic_weight=2., regional_sigma_voxels=1., regional_max_intensity=.05,
        semantic_update_iters=[3000], semantic_allow_lowres_snapshot=True,
        semantic_fusion='plateau_max', semantic_in_priority=False, semantic_in_confidence=False,
        confidence_enabled=False, recycle_enabled=False, preserve_semantic_rng=True)
    configs['P2_reserve_clone'] = copy.deepcopy(cfg)
    cfg['med_guidance']['regional_birth_enabled'] = True
    configs['P3_physical'] = copy.deepcopy(cfg)
    cfg['med_guidance']['semantic_enabled'] = True
    configs['P4_observe'] = copy.deepcopy(cfg)
    cfg['med_guidance']['regional_semantic_mode'] = 'true'
    configs['P5_semantic'] = copy.deepcopy(cfg)
    cfg['med_guidance']['regional_semantic_mode'] = 'shuffled'
    configs['P6_shuffled'] = copy.deepcopy(cfg)
    for value in configs.values():
        GuidanceConfig.from_dict(value['med_guidance'])
    return configs


def make_growth_configs(base, *args, **kwargs):
    """A 2x2 design; no change to semantics timing, physics, priority or stop rule."""
    original = make_mainline_configs(base, *args, **kwargs)
    if base['data'] not in ('foot', 'abdomen') or int(base['num_proj']) != 6:
        raise ValueError('growth_semantic design is restricted to foot/abdomen, 6 views')
    if (int(base['num_gaussian']), int(base['max_gaussians']), int(base['densification_interval'])) != (50000, 300000, 100):
        raise ValueError('growth_semantic expects 50000 initial rows, 300000 cap and density interval 100')
    if original['C4_med_observe']['densify_until_iter'] != 6000:
        raise ValueError('growth_semantic expects density operations to stop at 6000')
    configs = {}
    for name in GROWTH_CONDITIONS:
        semantic = name.endswith('_semantic')
        cfg = copy.deepcopy(original['C5_semantic_priority' if semantic else 'C4_med_observe'])
        if '_ramp_' in name:
            cfg['med_guidance'].update(growth_budget_enabled=True,
                growth_budget_knots=[list(k) for k in GROWTH_KNOTS], growth_max_add_per_event=5000)
        GuidanceConfig.from_dict(cfg['med_guidance'])
        configs[name] = cfg
    return configs


def make_module_configs(base, *args, **kwargs):
    """Module additions and full-minus-module tests; no growth/weight sweep."""
    if base['data'] != 'abdomen' or int(base['num_proj']) != 6:
        raise ValueError('abdomen_modules supports only abdomen, 6 views')
    original = make_mainline_configs(base, *args, **kwargs)
    configs = {
        'M0_3dgr': copy.deepcopy(original['C0_3dgr']),
        'M1_physics': copy.deepcopy(original['C1_physics']),
        'M2_capacity': copy.deepcopy(original['C2_capacity']),
        'M3_temporal': copy.deepcopy(original['C3_priority']),
        'M4_structure': copy.deepcopy(original['C3_priority']),
        'M5_med_observe': copy.deepcopy(original['C4_med_observe']),
        'M6_full': copy.deepcopy(original['C5_semantic_priority']),
        'M7_no_temporal': copy.deepcopy(original['C5_semantic_priority']),
        'M8_no_structure': copy.deepcopy(original['C5_semantic_priority']),
    }
    configs['M3_temporal']['med_guidance']['structural_priority_enabled'] = False
    configs['M7_no_temporal']['med_guidance']['temporal_priority_enabled'] = False
    configs['M8_no_structure']['med_guidance']['structural_priority_enabled'] = False
    for cfg in configs.values():
        GuidanceConfig.from_dict(cfg['med_guidance'])
    return configs


def make_mainline_configs(base, seed, steps=15000, patience=15, min_delta=.001,
                          save_images=False, model_path=GuidanceConfig.model_path,
                          model_python='', inference_slots=1):
    configs = arch.make_configs(base, seed, steps)
    cfg = copy.deepcopy(configs['A0_3dgr'])
    stage = int(cfg['low_reso_stage'])
    transition_end = stage + int(cfg['transition_iters'])
    interval = int(cfg['densification_interval'])
    first_semantic = (stage // interval + 1) * interval
    if patience < 0 or min_delta < 0 or steps <= transition_end or first_semantic >= transition_end:
        raise ValueError('Need steps > transition end > first semantic update; patience/delta must be nonnegative')
    cfg.update(train_angle_protocol='configured_start', startAngle=0., totalAngle=180.,
               early_stop_patience=patience, early_stop_min_delta=min_delta,
               early_stop_start_iter=transition_end, save_result_images=save_images,
               log_iter=int(cfg['val_iter']))
    # No per-scene hyperparameter search: same schedule, weights, cap and rule.
    med = cfg['med_guidance']
    med.update(model_path=model_path, model_python=model_python,
               inference_slots_per_gpu=inference_slots, save_debug=save_images,
               semantic_update_iters=[first_semantic], structural_start_iter=3000,
               budget_priority_enabled=False, clone_budget_priority_enabled=False,
               split_budget_priority_enabled=False)
    result = {'C0_3dgr': copy.deepcopy(cfg)}
    cfg.update(low_reso_geometry_mode='full_reference',
               low_reso_supervision_mode='average_pool', initialization_downsample_mode='average_pool')
    result['C1_physics'] = copy.deepcopy(cfg)
    cfg.update(freeze_densify_after_low_res=False, densify_until_iter=transition_end)
    med.update(enabled=True, density_budget_mode='operation_quota', split_quota_scale=0.)
    result['C2_capacity'] = copy.deepcopy(cfg)
    med.update(confidence_enabled=True, budget_priority_enabled=True, clone_budget_priority_enabled=True)
    result['C3_priority'] = copy.deepcopy(cfg)
    med.update(semantic_enabled=True)
    result['C4_med_observe'] = copy.deepcopy(cfg)
    med.update(semantic_in_priority=True)
    result['C5_semantic_priority'] = copy.deepcopy(cfg)
    for value in result.values():
        GuidanceConfig.from_dict(value['med_guidance'])
    return result


def experiment_id(scene, views, condition, repeat):
    return f'{scene}_v{views}_{condition}_r{repeat:02d}'


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite directory: {suite}')
    if args.repeats < 1 or not 0 <= args.seed < 2**32:
        raise ValueError('repeats must be positive and seed in [0, 2**32)')
    if len(set(args.scenes)) != len(args.scenes) or len(set(args.views)) != len(args.views):
        raise ValueError('Scenes and view counts must be unique')
    design = getattr(args, 'design', 'mainline')
    designs = {'mainline': (CONDITIONS, make_mainline_configs),
               'growth_semantic': (GROWTH_CONDITIONS, make_growth_configs),
               'abdomen_modules': (MODULE_CONDITIONS, make_module_configs),
               'abdomen_regional': (REGIONAL_CONDITIONS, make_regional_configs),
               'abdomen_full_budget': (FULL_BUDGET_CONDITIONS, make_full_budget_configs),
               'abdomen_semantic_adapter': (SEMANTIC_ADAPTER_CONDITIONS, make_semantic_adapter_configs)}
    conditions, factory = designs[design]
    if design == 'growth_semantic' and (set(args.scenes) - {'foot','abdomen'} or args.views != [6]):
        raise ValueError('growth_semantic supports only --scenes foot abdomen --views 6')
    if design in ('abdomen_modules', 'abdomen_regional', 'abdomen_full_budget', 'abdomen_semantic_adapter') and (args.scenes != ['abdomen'] or args.views != [6]):
        raise ValueError(f'{design} supports only --scenes abdomen --views 6')
    pending, datasets = [], {}
    # Interleave anatomy/condition/repeat jobs in one shared queue. Completed
    # workers take the next job instead of waiting for a whole scene to finish.
    for repeat in range(1, args.repeats + 1):
        for views in args.views:
            for scene in args.scenes:
                base = yaml.safe_load((ROOT/'configs'/f'{scene}_{views}.yaml').read_text(encoding='utf-8-sig'))
                dataset = ROOT/base['img_path']
                if not dataset.is_file():
                    raise FileNotFoundError(dataset)
                if base['img_path'] not in datasets:
                    datasets[base['img_path']] = arch.digest(dataset)
                configs = factory(base, args.seed, args.steps, args.patience,
                    args.min_delta, args.save_images, args.model_path, args.model_python,
                    args.inference_slots_per_gpu)
                for condition, config in configs.items():
                    if design in ('abdomen_regional', 'abdomen_full_budget', 'abdomen_semantic_adapter') and config['med_guidance']['semantic_enabled']:
                        config['med_guidance']['semantic_reference_cache'] = str(
                            suite/'semantic_cache'/f'{scene}_v{views}_s{args.seed}_r{repeat:02d}.json')
                    ident = experiment_id(scene, views, condition, repeat)
                    parent, label = conditions[condition]
                    pending.append((dict(id=ident, seed=args.seed, scene=scene, views=views,
                        condition=condition, repeat=repeat, label=label,
                        parent=experiment_id(scene, views, parent, repeat) if parent else None,
                        config=f'configs/{ident}_s{args.seed}.yaml'), config))
    manifest = dict(version=2, kind='mainline', created=time.strftime('%Y-%m-%dT%H:%M:%S'),
        design=design,
        steps=args.steps, seeds=[args.seed], repeats=args.repeats, scenes=args.scenes, views=args.views,
        selection_scope='same_volume_gt_oracle', selection_metric=arch.METRICS[0],
        datasets=[dict(path=path, sha256=sha) for path, sha in datasets.items()],
        source_sha256=arch.source_hashes(), experiments=[])
    (suite/'configs').mkdir(parents=True)
    for exp, config in pending:
        path = suite/exp['config']
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        exp['config_sha256'] = arch.digest(path)
        manifest['experiments'].append(exp)
    arch.dump_json(suite/'manifest.json', manifest)
    print(f'Prepared {len(pending)} jobs: {len(args.scenes)} scenes x {len(args.views)} view counts '
          f'x {len(conditions)} conditions x {args.repeats} repeats; seed {args.seed}.')
    print(f'Suite: {suite}; training NOT started.')


def load_rows(suite, manifest):
    rows = []
    for exp in manifest['experiments']:
        row = dict(exp, status='not_run')
        receipt = arch.latest_receipt(suite, exp)
        if receipt:
            row['status'] = receipt['status']
            if receipt.get('run_directory'):
                row.update(arch.collect_run(suite/receipt['run_directory'], manifest['steps']))
                if receipt.get('exit_code') != 0:
                    row['status'] = 'failed'
        if 'best' in row:
            config = yaml.safe_load((suite/exp['config']).read_text(encoding='utf-8'))
            med = config['med_guidance']
            updates = med['semantic_update_iters']
            first = min(updates) if updates and med['semantic_enabled'] else None
            # Training hooks use zero-based iterations; evaluation uses completed steps.
            row['best_after_semantic_opportunity'] = first is not None and row['best']['step'] > first
            if receipt and receipt.get('run_directory'):
                events = arch.read_jsonl(suite/receipt['run_directory']/'med_guidance'/'guidance.jsonl')
                if med.get('full_budget_enabled'):
                    records = arch.read_jsonl(suite/receipt['run_directory']/'train_log.jsonl')
                    checked = [e for e in records if e.get('event') == 'test'
                        and e.get('global_step', 0) >= med['full_budget_start_step']]
                    counts = [e['test/gaussian_count'] for e in checked if isinstance(e.get('test/gaussian_count'), (int,float))]
                    fills = [e for e in events if e.get('event') == 'full_budget_fill']
                    row['full_budget_checks'] = dict(target=config['max_gaussians'], checked_evaluations=len(checked),
                        violations=sum(e.get('test/gaussian_count') != config['max_gaussians'] for e in checked),
                        min_count=min(counts, default=None), max_count=max(counts, default=None),
                        fill_events=len(fills), filled_rows=sum(e['added'] for e in fills),
                        fallback_rows=sum(e['fallback_copies'] for e in fills))
                births = [e for e in events if e.get('event') == 'regional_birth']
                before_best = [e for e in births if e['completed_steps'] <= row['best']['step']]
                references = [e for e in events if e.get('event') == 'semantic_reference']
                row['regional_checks'] = dict(events=len(births),
                    added_before_best=sum(e['added'] for e in before_best),
                    semantic_changed_before_best=sum(e.get('semantic_changed',0) for e in before_best if e['added']),
                    rejected_batches=sum(e['reason'] == 'no_safe_positive_amplitude' for e in births),
                    no_free_slots=sum(e['reason'] == 'no_free_slots' for e in births),
                    violations=sum(e['count_after'] > e['scheduled_cap'] or e['added'] > e['allowed']
                        or (e['added'] > 0 and e['predicted_projection_mse_after'] >= e['projection_mse_before']) for e in births),
                    prior_sha256=references[-1]['prior_sha256'] if references else None)
                row['nonzero_maps_before_best'] = sum(
                    e.get('event') == 'semantic_update' and e.get('semantic_nonzero_fraction', 0) > 0
                    and e.get('iteration', float('inf')) < row['best']['step'] for e in events)
                row['semantic_selections_changed_before_best'] = sum(
                    e.get('semantic_priority_changed_selection', 0) for e in events
                    if e.get('event') == 'allocation_metrics'
                    and e.get('completed_steps', e.get('iteration', float('inf')) + 1) <= row['best']['step'])
                growth = [e for e in events if e.get('event') == 'growth_budget']
                row['growth_checks'] = dict(events=len(growth),
                    max_net_add=max((e['net_added'] for e in growth), default=None),
                    violations=sum(e['pre_prune_count'] > e['scheduled_cap']
                        or e['net_added'] > e['allowed_net_add'] for e in growth),
                    net_added_after_semantic_before_best=sum(e['net_added'] for e in growth
                        if first is not None and first <= e['iteration'] < row['best']['step']))
        rows.append(row)
    return rows


def peak_comparison(child, parent):
    a, b = child['best'], parent['best']
    lh, rh = child.get('initial_parameter_sha256'), parent.get('initial_parameter_sha256')
    common = sorted(set(child['evaluations']) & set(parent['evaluations']), key=int)
    return dict(child=child['condition'], parent=parent['condition'], scene=child['scene'],
        views=child['views'], seed=child['seed'], repeat=child['repeat'],
        initialization='matched' if lh and lh == rh else 'mismatch' if lh and rh else 'unavailable',
        child_best_step=a['step'], parent_best_step=b['step'],
        delta_peak={k: a[k]-b[k] for k in arch.METRICS},
        delta_at_step={s: {k: child['evaluations'][s][k]-parent['evaluations'][s][k]
                          for k in arch.METRICS} for s in common})


def summarize_pairs(pairs):
    grouped = {}
    for pair in pairs:
        grouped.setdefault((pair['scene'], pair['views'], pair['child'], pair['parent']), []).append(pair)
    result = []
    for (scene, views, child, parent), values in grouped.items():
        deltas = {k: [v['delta_peak'][k] for v in values] for k in arch.METRICS}
        result.append(dict(scene=scene, views=views, child=child, parent=parent, n=len(values),
            mean_delta={k: statistics.mean(v) for k, v in deltas.items()},
            sd_delta={k: statistics.stdev(v) if len(v) > 1 else None for k, v in deltas.items()},
            psnr_wins=sum(v['delta_peak'][arch.METRICS[0]] > 0 for v in values),
            all_three_wins=sum(v['delta_peak'][arch.METRICS[0]] > 0
                and v['delta_peak'][arch.METRICS[1]] > 0 and v['delta_peak'][arch.METRICS[2]] < 0
                for v in values)))
    return result


def report_mainline(suite, stdout_only=False):
    suite = Path(suite).resolve()
    manifest = arch.read_manifest(suite)
    rows = load_rows(suite, manifest)
    if manifest.get('design') == 'abdomen_regional':
        return print_regional_results(rows)
    if manifest.get('design') == 'abdomen_full_budget':
        return print_regional_results(rows, full_budget=True)
    if manifest.get('design') == 'abdomen_semantic_adapter':
        return print_semantic_adapter_results(rows)
    if manifest.get('design') == 'abdomen_modules':
        return print_module_results(rows)
    if manifest.get('design') == 'growth_semantic':
        # This targeted design prints its results; no analysis/report artifacts
        # are generated. Training logs and best checkpoints remain available.
        return print_growth_results(rows)
    indexed = {r['id']: r for r in rows}
    pairs, baselines = [], []
    for row in rows:
        if row['status'] != 'complete':
            continue
        parent = indexed.get(row['parent'])
        if parent and parent['status'] == 'complete':
            pairs.append(peak_comparison(row, parent))
        base_id = experiment_id(row['scene'], row['views'], 'C0_3dgr', row['repeat'])
        baseline = indexed.get(base_id)
        if row['id'] != base_id and baseline and baseline['status'] == 'complete':
            baselines.append(peak_comparison(row, baseline))
    summary = summarize_pairs(pairs)
    payload = dict(selection_scope=manifest['selection_scope'], runs=rows,
        paired_peak_comparisons=pairs, baseline_peak_comparisons=baselines,
        paired_repeat_summary=summary)
    if not stdout_only:
        arch.dump_json(suite/'mainline_report.json', payload)
    lines = ['# Five-scene mainline ablation', '',
        'Each run chooses its own best full-volume 3D PSNR checkpoint. SSIM/MSE below come from that SAME checkpoint.',
        'This is same-volume GT oracle selection, not held-out patient validation. Repeats share seed 2027 (or the configured seed).',
        'C0 retains original density/low-resolution behavior, with configured-start angles shared by every condition; it is not the historical 90-degree-start protocol.',
        'C2 changes the capacity-control package (hard cap, split admission, density window). C3 and C5 isolate priority additions.',
        'C4 is an observation control: matching C3 is expected. No scores are adjusted to enforce a monotonic trend.', '',
        '| Scene | Views | Run | Repeat | Status | Best step | PSNR | SSIM | MSE | Stop step | Reason | N at best |',
        '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|---:|']
    flat = []
    for row in rows:
        best = row.get('best', {})
        item = {k: row.get(k) for k in ('scene','views','condition','repeat','seed','status','stop_reason','stopped_iteration')}
        item.update(best_step=best.get('step'), psnr=best.get(arch.METRICS[0]),
                    ssim=best.get(arch.METRICS[1]), mse=best.get(arch.METRICS[2]),
                    gaussian_count=row.get('best_resources', {}).get('test/gaussian_count'))
        flat.append(item)
        nums = ' | '.join(f'{best[k]:.6f}' for k in arch.METRICS) if best else '- | - | -'
        lines.append(f'| {row["scene"]} | {row["views"]} | {row["condition"]} | {row["repeat"]} | '
            f'{row["status"]} | {best.get("step", "-")} | {nums} | {row.get("stopped_iteration", "-")} | '
            f'{row.get("stop_reason", "-")} | {item["gaussian_count"]} |')
    for title, items in [('Peak differences from parent (individual best steps)', pairs),
                          ('Peak differences from C0 (individual best steps)', baselines)]:
        lines += ['', f'## {title}', '',
            '| Scene | Views | Child - parent | Repeat | Child/parent step | Init | Delta PSNR | Delta SSIM | Delta MSE |',
            '|---|---:|---|---:|---|---|---:|---:|---:|']
        for pair in items:
            nums = ' | '.join(f'{pair["delta_peak"][k]:+.6f}' for k in arch.METRICS)
            lines.append(f'| {pair["scene"]} | {pair["views"]} | {pair["child"]} - {pair["parent"]} | '
                f'{pair["repeat"]} | {pair["child_best_step"]}/{pair["parent_best_step"]} | '
                f'{pair["initialization"]} | {nums} |')
    lines += ['', '## Repeat means by scene (no scene mixing)', '',
        '| Scene | Views | Child - parent | N | Mean delta PSNR | SD | Mean delta SSIM | Mean delta MSE | PSNR wins | All-three wins |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for item in summary:
        mean, sd = item['mean_delta'], item['sd_delta'][arch.METRICS[0]]
        sd_text = f'{sd:.6f}' if sd is not None else '-'
        lines.append(f'| {item["scene"]} | {item["views"]} | {item["child"]} - {item["parent"]} | '
            f'{item["n"]} | {mean[arch.METRICS[0]]:+.6f} | {sd_text} | '
            f'{mean[arch.METRICS[1]]:+.6f} | {mean[arch.METRICS[2]]:+.6f} | '
            f'{item["psnr_wins"]}/{item["n"]} | {item["all_three_wins"]}/{item["n"]} |')
    lines += ['', '## Execution evidence', '',
        'JSON also contains every exact-common-step comparison; missing steps are never substituted.',
        'Initialization changes for C1 are expected protocol interventions. Other parent pairs should match initialization.',
        'Original density may exceed the configured cap. Report actual counts; do not claim identical capacity from config alone.',
        'A best step before semantic application cannot demonstrate semantic benefit. A nonzero map alone does not establish correct anatomy.',
        'semantic_priority_changed_selection compares semantic and nonsemantic rankings on identical eligible candidates/slots.', '']
    for row in rows:
        if 'counters' not in row:
            continue
        lines.append(f'- {row["id"]}: best_after_semantic_opportunity={row.get("best_after_semantic_opportunity")}, '
            f'nonzero_maps_before_best={row.get("nonzero_maps_before_best")}; '
            f'semantic_selections_changed_before_best={row.get("semantic_selections_changed_before_best")}; '
            f'`{json.dumps(row["counters"], sort_keys=True)}`')
    if stdout_only:
        print('\n'.join(lines))
        return payload
    (suite/'mainline_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    with (suite/'mainline_runs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]) if flat else [])
        writer.writeheader()
        writer.writerows(flat)
    print(f'Report: {suite/"mainline_report.md"}')


def print_run_table(rows):
    print('| Scene | Run | R | Status | Best step | PSNR | SSIM | MSE | Stop | N at best |')
    print('|---|---|---:|---|---:|---:|---:|---:|---:|---:|')
    for row in rows:
        best = row.get('best', {})
        metrics = ' | '.join(f'{best[k]:.6f}' for k in arch.METRICS) if best else '- | - | -'
        print(f'| {row["scene"]} | {row["condition"]} | {row["repeat"]} | {row["status"]} | '
              f'{best.get("step", "-")} | {metrics} | {row.get("stopped_iteration", "-")} | '
              f'{row.get("best_resources", {}).get("test/gaussian_count", "-")} |')


def print_pair_table(pairs):
    print('\n| Scene | Comparison | R | Init | Child/parent best step | Delta PSNR | Delta SSIM | Delta MSE |')
    print('|---|---|---:|---|---|---:|---:|---:|')
    for pair in pairs:
        values = ' | '.join(f'{pair["delta_peak"][k]:+.6f}' for k in arch.METRICS)
        print(f'| {pair["scene"]} | {pair["child"]} - {pair["parent"]} | {pair["repeat"]} | '
              f'{pair["initialization"]} | {pair["child_best_step"]}/{pair["parent_best_step"]} | {values} |')


def print_execution_checks(rows):
    print('\nGrowth/semantic execution checks (missing events are unverified, not a pass):')
    for row in rows:
        if 'best' in row:
            checks = row.get('growth_checks', {})
            print(f'{row["scene"]} {row["condition"]} r{row["repeat"]}: '
                f'events={checks.get("events", 0)}, max_event_add={checks.get("max_net_add")}, '
                f'violations={checks.get("violations")}, '
                f'added_after_5100_before_best={checks.get("net_added_after_semantic_before_best")}, '
                f'nonzero_maps_before_best={row.get("nonzero_maps_before_best")}, '
                f'semantic_changed_before_best={row.get("semantic_selections_changed_before_best")}')


def print_module_results(rows):
    print('Abdomen 6-view MODULE ablation; PSNR/SSIM/MSE at each run\'s own PSNR-best step (same-volume GT oracle).')
    print('M0 is the original algorithm reference, not an equal-count/equal-initialization control.')
    print('M1 calibrates physics. M2 is the stable capacity baseline. M5 is full without semantic feedback.')
    print('M2-M8 share the 300k hard ceiling; actual counts can differ. No growth ramp, recycling or weight sweep.')
    print('T means gradient-EMA priority, S means reconstructed-structure priority; current-gradient candidate eligibility stays active.')
    print('Both incremental gains and full-minus-module gains must be checked; no monotonic ranking is enforced.')
    print_run_table(rows)
    comparisons = [(name, parent) for name, (parent, _) in list(MODULE_CONDITIONS.items())[:7] if parent]
    comparisons += [('M6_full','M7_no_temporal'), ('M6_full','M8_no_structure'),
                    ('M6_full','M0_3dgr'), ('M6_full','M2_capacity')]
    index = {(r['scene'],r['seed'],r['repeat'],r['condition']):r for r in rows}
    pairs = []
    for scene, seed, repeat in sorted({k[:3] for k in index}):
        for child, parent in comparisons:
            a, b = index.get((scene,seed,repeat,child)), index.get((scene,seed,repeat,parent))
            if a and b and a['status'] == b['status'] == 'complete':
                pairs.append(peak_comparison(a,b))
    print_pair_table(pairs)
    summary = summarize_pairs(pairs)
    print('\nPaired repeat means (PSNR standard deviation describes these repeats, not generalization):')
    print('| Comparison | N | Mean delta PSNR | SD | Mean delta SSIM | Mean delta MSE | PSNR wins | All-three wins |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for item in summary:
        delta, n = item['mean_delta'], item['n']
        sd = item['sd_delta'][arch.METRICS[0]]
        sd_text = f'{sd:.6f}' if sd is not None else '-'
        print(f'| {item["child"]} - {item["parent"]} | {n} | {delta[arch.METRICS[0]]:+.6f} | '
              f'{sd_text} | {delta[arch.METRICS[1]]:+.6f} | {delta[arch.METRICS[2]]:+.6f} | '
              f'{item["psnr_wins"]}/{n} | {item["all_three_wins"]}/{n} |')
    print_execution_checks(rows)
    return dict(runs=rows, comparisons=pairs, paired_repeat_summary=summary)


def print_growth_results(rows):
    """Keep all four factorial contrasts, including ramp-semantic vs fast-semantic."""
    print('Growth x semantic feedback; PSNR/SSIM/MSE at each run\'s own PSNR-best step (same-volume GT oracle).')
    print_run_table(rows)
    comparisons = [('GR1_fast_semantic','GR0_fast_observe'), ('GR2_ramp_observe','GR0_fast_observe'),
                   ('GR3_ramp_semantic','GR2_ramp_observe'), ('GR3_ramp_semantic','GR1_fast_semantic')]
    index = {(r['scene'],r['seed'],r['repeat'],r['condition']):r for r in rows}
    pairs, interactions = [], []
    for scene, seed, repeat in sorted({k[:3] for k in index}):
        complete = lambda name: index.get((scene,seed,repeat,name), {}).get('status') == 'complete'
        for child, parent in comparisons:
            if complete(child) and complete(parent):
                pairs.append(peak_comparison(index[scene,seed,repeat,child], index[scene,seed,repeat,parent]))
        if all(complete(name) for name in GROWTH_CONDITIONS):
            cell = {name:index[scene,seed,repeat,name] for name in GROWTH_CONDITIONS}
            hashes = [r.get('initial_parameter_sha256') for r in cell.values()]
            interactions.append(dict(scene=scene, seed=seed, repeat=repeat,
                initialization='matched' if all(hashes) and len(set(hashes)) == 1 else 'unverified',
                delta={k:cell['GR3_ramp_semantic']['best'][k]-cell['GR2_ramp_observe']['best'][k]
                         -cell['GR1_fast_semantic']['best'][k]+cell['GR0_fast_observe']['best'][k]
                       for k in arch.METRICS}))
    print_pair_table(pairs)
    print('\nInteraction = (ramp semantic - ramp observe) - (fast semantic - fast observe).')
    print('A positive PSNR interaction alone does not prove an absolute quality gain; inspect all four cells.')
    for item in interactions:
        print(f'{item["scene"]} r{item["repeat"]} init={item["initialization"]}: '
              + ', '.join(f'{k}={item["delta"][k]:+.6f}' for k in arch.METRICS))
    print_execution_checks(rows)
    return dict(runs=rows, comparisons=pairs, interactions=interactions)


def print_semantic_adapter_results(rows):
    print('Abdomen 6-view MedGemma adapter ablation. S0 is the new-protocol original 3DGR baseline.')
    print('S1-S4 use the exact-300k physical backbone; S2-S4 share one frozen prior per repeat.')
    print('S2 observes without feedback. S3 may replace at most 20% of physical selections inside the top-2x pool.')
    print('The prior requires repeated closed-vocabulary labels on adjacent sampled axial centers and uses only a 3D boundary band.')
    print_run_table(rows)
    comparisons = [('S1_physical','S0_3dgr_new'),
                   ('S2_observe_adapter','S1_physical'),
                   ('S3_semantic_adapter','S2_observe_adapter'),
                   ('S3_semantic_adapter','S4_shuffled_adapter'),
                   ('S3_semantic_adapter','S0_3dgr_new')]
    indexed = {(r['repeat'],r['condition']):r for r in rows}
    pairs = []
    for repeat in sorted({r['repeat'] for r in rows}):
        for child, parent in comparisons:
            a, b = indexed.get((repeat,child)), indexed.get((repeat,parent))
            if a and b and a['status'] == b['status'] == 'complete':
                pair = peak_comparison(a,b)
                if child == 'S3_semantic_adapter' and parent in ('S2_observe_adapter','S4_shuffled_adapter'):
                    ah = a.get('regional_checks',{}).get('prior_sha256')
                    bh = b.get('regional_checks',{}).get('prior_sha256')
                    pair['shared_prior'] = 'matched' if ah and ah == bh else 'UNVERIFIED/MISMATCH'
                pairs.append(pair)
    print_pair_table(pairs)
    for pair in pairs:
        if 'shared_prior' in pair:
            print(f'Prior check {pair["child"]}/{pair["parent"]} r{pair["repeat"]}: {pair["shared_prior"]}')
    summary = summarize_pairs(pairs)
    print('\nExecution checks:')
    for row in rows:
        budget, checks = row.get('full_budget_checks',{}), row.get('regional_checks',{})
        print(f'{row["condition"]} r{row["repeat"]}: exact_count_violations={budget.get("violations")}, '
              f'births={checks.get("events")}, changed_before_best={checks.get("semantic_changed_before_best")}, '
              f'prior={checks.get("prior_sha256")}')
    return dict(runs=rows, comparisons=pairs, paired_repeat_summary=summary)


def print_regional_results(rows, full_budget=False):
    if full_budget:
        print('Abdomen 6-view FULL-BUDGET ablation: all F0-F4 arms enforce EXACTLY 300000 live rows from completed step 3000.')
        print('F0 is P1-style stable capacity WITH exact-count maintenance; original P0 new-protocol 3DGR remains a separate reference.')
        print('No early reserve. Ordinary pruning stays active. Positive parent clones refill every remaining slot after admissions.')
        print('The 1000/event limit applies to regional births only, not maintenance refill. Count mismatches abort training.')
    else:
        print('Abdomen 6-view regional allocation. MAIN BASELINE = P0 new-protocol 3DGR (previous M1).')
    print('Each run selects its own PSNR-best step; SSIM/MSE come from that same step (same-volume GT oracle).')
    if not full_budget:
        print('P2-P6 share a 270k early ceiling, linear release to 300k during 3000-6000, and at most 1000 admissions/event.')
        print('P3-P6 share physical-demand targets and a damped projection line search. Actual accepted counts can differ.')
    print('Observe/true/shuffled arms must share the frozen prior hash. Shuffling preserves its histogram, not anatomical alignment.')
    print_run_table(rows)
    if full_budget:
        comparisons = [('F1_physical','F0_capacity'), ('F2_observe','F1_physical'),
            ('F3_semantic','F2_observe'), ('F3_semantic','F4_shuffled'),
            ('F3_semantic','F1_physical'), ('F3_semantic','F0_capacity')]
        semantic_child, semantic_controls = 'F3_semantic', ('F2_observe','F4_shuffled')
    else:
        comparisons = [(name, parent) for name,(parent,_) in REGIONAL_CONDITIONS.items() if parent and name != 'P6_shuffled']
        comparisons += [('P5_semantic','P6_shuffled'), ('P5_semantic','P3_physical'),
                        ('P5_semantic','P1_capacity'), ('P5_semantic','P0_3dgr_new')]
        semantic_child, semantic_controls = 'P5_semantic', ('P4_observe','P6_shuffled')
    indexed = {(r['repeat'],r['condition']):r for r in rows}
    pairs = []
    for repeat in sorted({r['repeat'] for r in rows}):
        for child,parent in comparisons:
            a,b = indexed.get((repeat,child)),indexed.get((repeat,parent))
            if a and b and a['status'] == b['status'] == 'complete':
                pair = peak_comparison(a,b)
                if child == semantic_child and parent in semantic_controls:
                    ah = a.get('regional_checks',{}).get('prior_sha256')
                    bh = b.get('regional_checks',{}).get('prior_sha256')
                    pair['shared_prior'] = 'matched' if ah and ah == bh else 'UNVERIFIED/MISMATCH'
                pairs.append(pair)
    print_pair_table(pairs)
    summary = summarize_pairs(pairs)
    print('\n| Comparison | N | Mean delta PSNR | Mean delta SSIM | Mean delta MSE | All-three wins |')
    print('|---|---:|---:|---:|---:|---:|')
    for item in summary:
        delta = item['mean_delta']
        print(f'| {item["child"]} - {item["parent"]} | {item["n"]} | '
              + ' | '.join(f'{delta[k]:+.6f}' for k in arch.METRICS)
              + f' | {item["all_three_wins"]}/{item["n"]} |')
    print('\nFixed-step 6000 deltas (do not select a different checkpoint for SSIM/MSE):')
    for pair in pairs:
        values = pair['delta_at_step'].get('6000', pair['delta_at_step'].get(6000))
        if values:
            print(f'{pair["child"]} - {pair["parent"]} r{pair["repeat"]}: '
                  + ', '.join(f'{k}={values[k]:+.6f}' for k in arch.METRICS))
        if 'shared_prior' in pair:
            print(f'Prior check {pair["child"]}/{pair["parent"]} r{pair["repeat"]}: {pair["shared_prior"]}')
    print('\nExecution checks (zero/missing events are not evidence that semantics worked):')
    for row in rows:
        if full_budget:
            budget = row.get('full_budget_checks', {})
            print(f'{row["condition"]} r{row["repeat"]} EXACT COUNT: '
                f'evaluations={budget.get("checked_evaluations")}, min/max={budget.get("min_count")}/{budget.get("max_count")}, '
                f'violations={budget.get("violations")}, refill_rows={budget.get("filled_rows")}, fallback_rows={budget.get("fallback_rows")}')
        if row['condition'] in ('P0_3dgr_new','P1_capacity'):
            continue
        checks = row.get('regional_checks',{})
        growth = row.get('growth_checks',{})
        print(f'{row["condition"]} r{row["repeat"]}: births={checks.get("events")}, '
              f'added_before_best={checks.get("added_before_best")}, '
              f'semantic_changed_accepted_before_best={checks.get("semantic_changed_before_best")}, '
              f'rejected_batches={checks.get("rejected_batches")}, no_free_slots={checks.get("no_free_slots")}, '
              f'birth_violations={checks.get("violations")}, density_violations={growth.get("violations")}')
    return dict(runs=rows, comparisons=pairs, paired_repeat_summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--design', choices=['mainline','growth_semantic','abdomen_modules','abdomen_regional','abdomen_full_budget','abdomen_semantic_adapter'], default='mainline')
    p.add_argument('--scenes', nargs='+', choices=SCENES)
    p.add_argument('--views', nargs='+', type=int, choices=[6,8,10], default=[6])
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--patience', type=int, default=15, help='Consecutive evaluations after transition; 0 disables early stop')
    p.add_argument('--min-delta', type=float, default=.001)
    p.add_argument('--save-images', action='store_true')
    p.add_argument('--model-path', default=GuidanceConfig.model_path)
    p.add_argument('--model-python', default='')
    p.add_argument('--inference-slots-per-gpu', type=int, default=1)
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--conditions', nargs='+', choices=list(CONDITIONS)+list(GROWTH_CONDITIONS)+list(MODULE_CONDITIONS)+list(REGIONAL_CONDITIONS)+list(FULL_BUDGET_CONDITIONS)+list(SEMANTIC_ADAPTER_CONDITIONS))
    r.add_argument('--scenes', nargs='+', choices=SCENES)
    r.add_argument('--views', nargs='+', type=int, choices=[6,8,10])
    r.add_argument('--gpus', nargs='+', default=['0','1'])
    r.add_argument('--workers-per-gpu', type=int, default=10)
    r.add_argument('--cpu-threads-per-worker', type=int, default=1)
    r.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='offline')
    r.add_argument('--wandb-project', default='3dgr-mainline-ablation')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--retry', action='store_true')
    r.add_argument('--defer-report', action='store_true')
    r.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('--suite', type=Path, required=True)
    q.add_argument('--stdout-only', action='store_true', help='Print results without generating report files')
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.scenes is None:
            args.scenes = {'mainline': list(SCENES), 'growth_semantic': ['foot','abdomen'],
                           'abdomen_modules': ['abdomen'], 'abdomen_regional': ['abdomen'],
                           'abdomen_full_budget': ['abdomen'],
                           'abdomen_semantic_adapter': ['abdomen']}[args.design]
        prepare(args)
    elif args.command == 'report':
        report_mainline(args.suite, stdout_only=args.stdout_only)
    else:
        manifest = arch.read_manifest(args.suite)
        if manifest.get('kind') != 'mainline':
            raise ValueError('Expected a mainline suite prepared with this script')
        args.ids = [e['id'] for e in manifest['experiments']
            if (not args.conditions or e['condition'] in args.conditions)
            and (not args.scenes or e['scene'] in args.scenes)
            and (not args.views or e['views'] in args.views)]
        if not args.ids:
            raise ValueError('No prepared experiments match the requested filters')
        args.original_root = None
        arch.run(args)


if __name__ == '__main__':
    main()
