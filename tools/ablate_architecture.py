"""Prepare/run paired architecture ablations from scratch; never resume a B6 checkpoint.

Only `run` launches training. `prepare` and `report` need no torch/CUDA/MedGemma.
All comparisons use full-volume test/psnr_3d, test/ssim_3d and test/vol_mse.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import threading
import time
from queue import Empty, Queue
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from med_guidance.guidance_config import GuidanceConfig

# parent, changed switches, human-readable intervention
SPECS = {
    'A0_3dgr': (None, {}, 'Original 3DGR algorithm, all guidance disabled; common 15000-step protocol'),
    'A1_schedule': ('A0_3dgr', {'freeze_densify_after_low_res': False, 'densify_until_iter': 13500}, 'Extend density control from 5000 to 13500'),
    'A2_budget': ('A1_schedule', {'med_guidance.enabled': True}, 'Tracker + hard budget, stable index order; no confidence/probation'),
    'A3_probation': ('A2_budget', {'med_guidance.probation_enabled': True}, 'Add current probation, starts at 6000'),
    'A4_priority': ('A3_probation', {'med_guidance.confidence_enabled': True}, 'Compute confidence and allocation priority; gate/recycle still off'),
    'A5_gate': ('A4_priority', {'med_guidance.use_confidence_gate': True}, 'Add confidence gate at 6000'),
    'A6_med_observe': ('A5_gate', {'med_guidance.semantic_enabled': True}, 'Run MedGemma/map creation, no semantic feedback into training'),
    'A7_sem_confidence': ('A6_med_observe', {'med_guidance.semantic_in_confidence': True}, 'Add semantic term to confidence only'),
    'A8_sem_priority': ('A7_sem_confidence', {'med_guidance.semantic_in_priority': True}, 'Add semantic importance to allocation priority'),
    'A9_full': ('A8_sem_priority', {'med_guidance.recycle_enabled': True}, 'Add semantic x structure slot reallocation; full current architecture'),
    'T_random': ('A9_full', {'med_guidance.recycle_mode': 'random'}, 'Change only reallocation target to random'),
    'T_structural': ('A9_full', {'med_guidance.recycle_mode': 'structural'}, 'Change only target to structural; keep MedGemma feedback'),
    'T_semantic': ('A9_full', {'med_guidance.recycle_mode': 'semantic'}, 'Change only target to semantic with existing structure floor'),
    'W_probation': ('A9_full', {'med_guidance.probation_enabled': False}, 'Remove probation in full architecture'),
    'W_gate': ('A9_full', {'med_guidance.use_confidence_gate': False}, 'Remove confidence densification gate in full architecture'),
    'W_priority': ('A9_full', {'med_guidance.budget_priority_enabled': False}, 'Use stable index order for hard-budget densification; keep source selection'),
    'W_sem_confidence': ('A9_full', {'med_guidance.semantic_in_confidence': False}, 'Remove only semantic contribution to confidence'),
    'W_sem_priority': ('A9_full', {'med_guidance.semantic_in_priority': False}, 'Remove only semantic contribution to priority'),
    'N_no_medgemma': ('A5_gate', {'med_guidance.recycle_enabled': True, 'med_guidance.recycle_mode': 'structural'}, 'Nonsemantic structural reallocation; A5 pair tests recycling without MedGemma'),
    'D_no_clone': ('A4_priority', {'density_operations.clone': False}, 'Disable clone in pre-semantic controller'),
    'D_no_split': ('A4_priority', {'density_operations.split': False}, 'Disable split in pre-semantic controller'),
    'D_no_prune': ('A4_priority', {'density_operations.prune': False}, 'Disable threshold pruning in pre-semantic controller'),
    'P0_op_stable': ('A4_priority', {
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.clone_budget_priority_enabled': False,
        'med_guidance.split_budget_priority_enabled': False,
    }, 'Independent proportional clone/split quotas; stable order for both operations'),
    'P1_clone_priority': ('P0_op_stable', {
        'med_guidance.clone_budget_priority_enabled': True,
    }, 'Keep current priority for clone; restore stable original order for split'),
    'P2_split_priority': ('P1_clone_priority', {
        'med_guidance.clone_budget_priority_enabled': False,
        'med_guidance.split_budget_priority_enabled': True,
    }, 'Only split uses priority under the same independent quotas'),
    'P3_both_priority': ('P1_clone_priority', {
        'med_guidance.split_budget_priority_enabled': True,
    }, 'Both clone and split use priority under the same independent quotas'),
    'Q0_split_000': ('A3_probation', {
        'med_guidance.confidence_enabled': True,
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.split_budget_priority_enabled': False,
        'med_guidance.split_quota_scale': 0.0,
    }, 'Clone priority, stable split order, zero split quota'),
    'Q1_split_0125': ('A3_probation', {
        'med_guidance.confidence_enabled': True,
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.split_budget_priority_enabled': False,
        'med_guidance.split_quota_scale': 0.125,
    }, 'Clone priority, stable split order, 0.125x proportional split quota'),
    'Q2_split_0250': ('A3_probation', {
        'med_guidance.confidence_enabled': True,
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.split_budget_priority_enabled': False,
        'med_guidance.split_quota_scale': 0.25,
    }, 'Clone priority, stable split order, 0.25x proportional split quota'),
    'Q3_split_0500': ('A3_probation', {
        'med_guidance.confidence_enabled': True,
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.split_budget_priority_enabled': False,
        'med_guidance.split_quota_scale': 0.5,
    }, 'Clone priority, stable split order, 0.5x proportional split quota'),
    'Q4_split_1000': ('A3_probation', {
        'med_guidance.confidence_enabled': True,
        'med_guidance.density_budget_mode': 'operation_quota',
        'med_guidance.split_budget_priority_enabled': False,
    }, 'Clone priority, stable split order, full proportional split quota'),
    'M1_gate_q0': ('Q0_split_000', {
        'med_guidance.use_confidence_gate': True,
    }, 'Q0 density baseline plus the confidence gate at 6000'),
    'M2_med_observe_q0': ('M1_gate_q0', {
        'med_guidance.semantic_enabled': True,
    }, 'Run MedGemma and build maps without semantic feedback'),
    'M3_sem_confidence_q0': ('M2_med_observe_q0', {
        'med_guidance.semantic_in_confidence': True,
    }, 'Add semantic score to confidence only on the Q0 density baseline'),
    'M4_sem_priority_q0': ('M3_sem_confidence_q0', {
        'med_guidance.semantic_in_priority': True,
    }, 'Add semantic importance to clone allocation priority'),
    'M5_recycle_q0': ('M4_sem_priority_q0', {
        'med_guidance.recycle_enabled': True,
    }, 'Add semantic x structural slot reallocation after semantic feedback is validated'),
    'L0_med_observe_strict': ('Q0_split_000', {
        'med_guidance.semantic_enabled': True,
    }, 'Strict-prompt MedGemma observation control; gate and all semantic feedback disabled'),
}

# One-seed exploratory surface after localization repair. Every child is paired
# directly with the same observation-only control; only semantic priority plus
# its strength/support radius changes.
SEMANTIC_PRIORITY_GRID = []
for weight_token, weight in (('0025', 0.025), ('0050', 0.05), ('0100', 0.1),
                             ('0200', 0.2), ('0400', 0.4)):
    for radius in (4.0, 8.0, 16.0):
        name = f'L_priority_w{weight_token}_r{int(radius):02d}'
        changes = {'med_guidance.semantic_in_priority': True}
        if weight != GuidanceConfig.semantic_weight:
            changes['med_guidance.semantic_weight'] = weight
        if radius != GuidanceConfig.semantic_plane_radius:
            changes['med_guidance.semantic_plane_radius'] = radius
        SPECS[name] = ('L0_med_observe_strict', changes,
                       f'Semantic clone priority, weight={weight}, plane radius={radius:g}')
        SEMANTIC_PRIORITY_GRID.append(name)

# Seed-2027 boundary diagnosis. Paired repeats have byte-equivalent configs and
# measure concurrent execution variance before attributing small changes to
# probation, the resolution transition, or late density control.
SPECS.update({
    'R0_a0_repeat': ('A0_3dgr', {}, 'Exact A0 repeat for concurrent execution variance'),
    'R1_q0_repeat': ('Q0_split_000', {}, 'Exact Q0 repeat for concurrent execution variance'),
    'R2_no_probation': ('Q0_split_000', {
        'med_guidance.probation_enabled': False,
    }, 'Disable probation while retaining Q0 clone priority and zero split quota'),
    'R2_no_probation_repeat': ('R2_no_probation', {}, 'Exact no-probation repeat'),
    'R3_probation_9000': ('Q0_split_000', {
        'med_guidance.gate_start_iter': 9000,
    }, 'Delay probation activation from 6000 to 9000'),
    'R3_probation_9000_repeat': ('R3_probation_9000', {}, 'Exact delayed-probation repeat'),
    'R4_density_stop_5000': ('R2_no_probation', {
        'densify_until_iter': 5000,
    }, 'Stop density operations before the low-to-full-resolution transition'),
    'R4_density_stop_5000_repeat': ('R4_density_stop_5000', {}, 'Exact density-stop-5000 repeat'),
    'R5_density_stop_6000': ('R2_no_probation', {
        'densify_until_iter': 6000,
    }, 'Stop density operations at the end of the resolution transition'),
    'R5_density_stop_6000_repeat': ('R5_density_stop_6000', {}, 'Exact density-stop-6000 repeat'),
    'R6_density_stop_9000': ('R2_no_probation', {
        'densify_until_iter': 9000,
    }, 'Allow three thousand full-resolution steps of density control'),
    'R6_density_stop_9000_repeat': ('R6_density_stop_9000', {}, 'Exact density-stop-9000 repeat'),
    'R7_transition_0000': ('R2_no_probation', {
        'transition_iters': 0,
    }, 'Switch immediately to the full-resolution objective at 5000'),
    'R7_transition_0000_repeat': ('R7_transition_0000', {}, 'Exact zero-transition repeat'),
    'R8_transition_2000': ('R2_no_probation', {
        'transition_iters': 2000,
    }, 'Extend the low-to-full-resolution objective transition to 2000 steps'),
    'R8_transition_2000_repeat': ('R8_transition_2000', {}, 'Exact 2000-step-transition repeat'),
    'R9_clone_stable': ('R2_no_probation', {
        'med_guidance.clone_budget_priority_enabled': False,
    }, 'Use stable clone order after removing probation; split quota remains zero'),
    'R9_clone_stable_repeat': ('R9_clone_stable', {}, 'Exact stable-clone repeat'),
})
BOUNDARY_2027 = [
    'A0_3dgr', 'R0_a0_repeat',
    'Q0_split_000', 'R1_q0_repeat',
    'R2_no_probation', 'R2_no_probation_repeat',
    'R3_probation_9000', 'R3_probation_9000_repeat',
    'R4_density_stop_5000', 'R4_density_stop_5000_repeat',
    'R5_density_stop_6000', 'R5_density_stop_6000_repeat',
    'R6_density_stop_9000', 'R6_density_stop_9000_repeat',
    'R7_transition_0000', 'R7_transition_0000_repeat',
    'R8_transition_2000', 'R8_transition_2000_repeat',
    'R9_clone_stable', 'R9_clone_stable_repeat',
]

# Seed-2027 physical-protocol attribution. Each pair is an exact repeat. G1-G3
# add one correction at a time to the original A0 representation; G4 then
# evaluates the current capacity-allocation candidate under the fully corrected
# projection protocol.
SPECS.update({
    'G1_train_angles': ('A0_3dgr', {
        'train_angle_protocol': 'configured_start',
    }, 'Apply endpoint-exclusive train views beginning at the configured start angle'),
    'G1_train_angles_repeat': ('G1_train_angles', {}, 'Exact train-angle repeat'),
    'G2_low_geometry': ('G1_train_angles', {
        'low_reso_geometry_mode': 'full_reference',
    }, 'Use full-grid source/detector geometry and projection scaling at low resolution'),
    'G2_low_geometry_repeat': ('G2_low_geometry', {}, 'Exact low-geometry repeat'),
    'G3_average_pool': ('G2_low_geometry', {
        'low_reso_supervision_mode': 'average_pool',
    }, 'Replace eight shifted decimation phases with anti-aliased average-pool supervision'),
    'G3_average_pool_repeat': ('G3_average_pool', {}, 'Exact average-pool repeat'),
    'G4_s0_corrected': ('R4_density_stop_5000', {
        'train_angle_protocol': 'configured_start',
        'low_reso_geometry_mode': 'full_reference',
        'low_reso_supervision_mode': 'average_pool',
    }, 'S0 capacity allocation under the fully corrected physical protocol'),
    'G4_s0_corrected_repeat': ('G4_s0_corrected', {}, 'Exact corrected-S0 repeat'),
})
PHYSICS_PROTOCOL_2027 = [
    'A0_3dgr', 'R0_a0_repeat',
    'G1_train_angles', 'G1_train_angles_repeat',
    'G2_low_geometry', 'G2_low_geometry_repeat',
    'G3_average_pool', 'G3_average_pool_repeat',
    'G4_s0_corrected', 'G4_s0_corrected_repeat',
]
# A controlled 2x2 design: only FBP initialization and low-resolution
# supervision vary. Capacity control is identical in all four conditions.
SPECS.update({
    'I0_phase_init_interleaved': ('G4_s0_corrected', {
        'initialization_downsample_mode': 'interleaved',
        'low_reso_supervision_mode': 'interleaved',
        'med_guidance.budget_priority_enabled': False,
        'med_guidance.clone_budget_priority_enabled': False,
        'med_guidance.confidence_enabled': False,
        'med_guidance.semantic_update_iters': [],
    }, 'Shared hard-cap stable-clone control: phase000 FBP initialization and eight-phase supervision'),
    'I0_phase_init_interleaved_repeat': ('I0_phase_init_interleaved', {}, 'Exact I0 repeat'),
    'I1_pool_init_interleaved': ('I0_phase_init_interleaved', {
        'initialization_downsample_mode': 'average_pool',
    }, 'Change only FBP initialization to average pooling'),
    'I1_pool_init_interleaved_repeat': ('I1_pool_init_interleaved', {}, 'Exact I1 repeat'),
    'I2_phase_init_pool': ('I0_phase_init_interleaved', {
        'low_reso_supervision_mode': 'average_pool',
    }, 'Change only supervision to average pooling; retain phase000 initialization'),
    'I2_phase_init_pool_repeat': ('I2_phase_init_pool', {}, 'Exact I2 repeat'),
    'I3_pool_init_pool': ('I1_pool_init_interleaved', {
        'low_reso_supervision_mode': 'average_pool',
    }, 'Change only supervision to average pooling; retain pooled initialization'),
    'I3_pool_init_pool_repeat': ('I3_pool_init_pool', {}, 'Exact I3 repeat'),
})
INIT_SUPERVISION_2027 = [
    'I0_phase_init_interleaved', 'I0_phase_init_interleaved_repeat',
    'I1_pool_init_interleaved', 'I1_pool_init_interleaved_repeat',
    'I2_phase_init_pool', 'I2_phase_init_pool_repeat',
    'I3_pool_init_pool', 'I3_pool_init_pool_repeat',
]
GROUPS = {
    'early': ['A0_3dgr', 'A2_budget', 'A4_priority'],
    'core': list(SPECS)[:6],
    'semantic': list(SPECS)[5:10] + ['N_no_medgemma'],
    'targets': ['A9_full', 'T_random', 'T_structural', 'T_semantic'],
    'remove': ['A9_full'] + [name for name in SPECS if name.startswith('W_')],
    'density': ['A4_priority', 'D_no_clone', 'D_no_split', 'D_no_prune'],
    'split_priority': ['A3_probation', 'A4_priority', 'P0_op_stable',
                       'P1_clone_priority', 'P2_split_priority', 'P3_both_priority'],
    # Six configurations x three seeds = 18 jobs, exactly filling two GPUs
    # with nine concurrent early-stage workers per GPU.
    'split_quota': ['A3_probation', 'Q0_split_000', 'Q1_split_0125',
                    'Q2_split_0250', 'Q3_split_0500', 'Q4_split_1000'],
    # Stage 1 excludes recycling: six configurations x three seeds = 18 jobs.
    'medgemma_stage1': ['A3_probation', 'Q0_split_000', 'M1_gate_q0',
                        'M2_med_observe_q0', 'M3_sem_confidence_q0',
                        'M4_sem_priority_q0'],
    'semantic_priority_2027': ['Q0_split_000', 'L0_med_observe_strict'] + SEMANTIC_PRIORITY_GRID,
    'boundary_2027': BOUNDARY_2027,
    'physics_protocol_2027': PHYSICS_PROTOCOL_2027,
    'init_supervision_2027': INIT_SUPERVISION_2027,
    'all': list(SPECS),
}
METRICS = ('test/psnr_3d', 'test/ssim_3d', 'test/vol_mse')
STEPS = (2700, 3000, 3500, 3600, 3800, 5000, 5900, 6000, 6600, 9000, 12000, 13500, 15000)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_model_contract(root=None):
    """CPU-only check before preparing or launching an ablation suite.

    A source hash only detects changes AFTER prepare. It cannot detect that an
    old model was uploaded alongside a new trainer before the suite was made.
    Do not import the model here: importing it builds the CUDA renderer.
    """
    path = Path(root if root is not None else ROOT) / 'models' / 'gaussian_model.py'
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GaussianModel'), None)
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)} if cls else {}
    version = next((n.value.value for n in cls.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'GUIDANCE_API_VERSION' for t in n.targets)
        and isinstance(n.value, ast.Constant)), None) if cls else None
    missing = []
    if version != 1:
        missing.append('GUIDANCE_API_VERSION=1')
    required = {'densify_and_prune': ('begin_densification', 'end_densification'),
        'densify_and_clone': ('filter_densify_candidates',),
        'densify_and_split': ('filter_densify_candidates',),
        'densification_postfix': ('on_append',), 'prune_points': ('on_prune',)}
    for method, hooks in required.items():
        calls = {n.func.attr for n in ast.walk(methods[method])
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)} if method in methods else set()
        missing.extend(f'{method}.{hook}' for hook in hooks if hook not in calls)
    density = methods.get('densify_and_prune')
    statistics_fields = set()
    if density is not None:
        for n in ast.walk(density):
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute)
                    and t.attr == 'last_density_stats' for t in n.targets)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                    and n.value.func.id == 'dict'):
                statistics_fields.update(k.arg for k in n.value.keywords)
    needed = {'count_before', 'clone_added', 'split_parents', 'pruned', 'count_after', 'operations'}
    missing.extend(f'last_density_stats.{k}' for k in sorted(needed - statistics_fields))
    if missing:
        raise RuntimeError(f'Incompatible GaussianModel: {path}. Missing: {", ".join(missing)}. '
            'Upload models/gaussian_model.py from the copied 3dgr_medgemma_reallocation project '
            '(not the original 3DGR), then prepare a NEW suite. Do not replace the statistics with an empty dict.')


def source_hashes():
    verify_model_contract()
    paths = [ROOT / name for name in ('train_ct_recon.py', 'projection_protocol.py',
        'models/gaussian_model.py',
        'data.py', 'utils.py', 'ct_geometry_projector.py', 'gs_utils/Compute_intensity.py',
        'tools/run_seeded_training.py', 'tools/ablate_architecture.py', 'tools/ablate_mainline.py')]
    paths += sorted((ROOT / 'med_guidance').rglob('*.py'))
    paths += sorted((ROOT / 'gs_utils').glob('*.cu'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def set_path(config, key, value):
    parts = key.split('.')
    parent = config
    for part in parts[:-1]:
        parent = parent.setdefault(part, {})
    parent[parts[-1]] = value


def make_configs(base, seed, steps=15000):
    if steps <= 0 or steps % int(base['val_iter']) or steps % int(base['log_iter']):
        raise ValueError('steps must be a positive multiple of val_iter and log_iter')
    common = copy.deepcopy(base)
    common.update(max_iter=steps, early_stop_patience=0, non_xyz_lr_decay_end=15000,
                  ablation_seed=seed, ablation_diagnostics=True, do_density_control=True,
                  save_result_images=False,
                  train_angle_protocol='legacy', low_reso_geometry_mode='legacy',
                  low_reso_supervision_mode='interleaved',
                  initialization_downsample_mode='follow_supervision',
                  freeze_densify_after_low_res=True, densify_until_iter=15000,
                  transition_iters=int(base.get('transition_iters', 1000)),
                  ssim_iter=int(base['val_iter']), density_operations=dict(clone=True, split=True, prune=True))
    common['med_guidance'] = GuidanceConfig(enabled=False, phase=12, probation_enabled=False,
        confidence_enabled=False, use_confidence_gate=False, semantic_enabled=False,
        semantic_in_confidence=False, semantic_in_priority=False, recycle_enabled=False,
        preserve_semantic_rng=True, seed=seed).to_dict()
    configs = {}
    for name, (parent, changes, _) in SPECS.items():
        config = copy.deepcopy(configs[parent] if parent else common)
        for key, value in changes.items():
            set_path(config, key, value)
        GuidanceConfig.from_dict(config['med_guidance'])
        configs[name] = config
    return configs


def dump_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prepare(args):
    suite = args.suite.resolve()
    if suite.exists():
        raise FileExistsError(f'Use a NEW suite directory to preserve previous experiments: {suite}')
    base_path = ROOT / 'configs' / f'{args.anatomy}_{args.views}.yaml'
    base = yaml.safe_load(base_path.read_text(encoding='utf-8-sig'))
    dataset = ROOT / base['img_path']
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 or s >= 2**32 for s in args.seeds):
        raise ValueError('Seeds must be unique integers in [0, 2**32)')
    manifest = dict(version=1, created=time.strftime('%Y-%m-%dT%H:%M:%S'), anatomy=args.anatomy,
        views=args.views, steps=args.steps, seeds=args.seeds, dataset=base['img_path'],
        dataset_sha256=digest(dataset), source_sha256=source_hashes(), experiments=[])
    configs_by_seed = {seed: make_configs(base, seed, args.steps) for seed in args.seeds}
    (suite / 'configs').mkdir(parents=True)
    for seed, configs in configs_by_seed.items():
        for name, config in configs.items():
            config['med_guidance']['model_path'] = args.model_path
            config['med_guidance']['model_python'] = args.model_python
            path = suite / 'configs' / f'{name}_s{seed}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            parent, changes, label = SPECS[name]
            manifest['experiments'].append(dict(id=name, seed=seed, parent=parent, changes=changes,
                label=label, config=path.relative_to(suite).as_posix(), config_sha256=digest(path)))
    dump_json(suite / 'manifest.json', manifest)
    print(f'Prepared {len(manifest["experiments"])} configs in {suite}; training NOT started.')


def read_jsonl(path):
    if not path.is_file():
        return []
    records = []
    for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # A live run can be observed halfway through its final append.
            if index != len(path.read_text(encoding='utf-8-sig').splitlines()) - 1:
                raise
    return records


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def collect_run(directory, expected_steps):
    records = read_jsonl(directory / 'train_log.jsonl')
    tests = {int(r['global_step']): r for r in records if r.get('event') == 'test'
             and all(finite(r.get(k)) for k in METRICS)}
    if not tests:
        return dict(status='no_3d_evaluations', directory=str(directory))
    latest = max(tests)
    end = next((r for r in reversed(records) if r.get('event') == 'run_end'), None)
    early_completed = bool(end and end.get('stop_reason') == 'early_stop'
                           and end.get('stopped_iteration') == latest and latest <= expected_steps)
    completed = bool(end and (latest == expected_steps or early_completed))
    best = max(tests, key=lambda s: tests[s][METRICS[0]])
    initial = next((r for r in records if r.get('event') == 'initial_state'), {})
    density = [r for r in records if r.get('event') == 'density_operation']
    events = read_jsonl(directory / 'med_guidance' / 'guidance.jsonl')
    allocations = [r for r in events if r.get('event') == 'allocation_metrics']
    recycling = [r for r in events if r.get('event') == 'recycle']
    semantics = [r for r in events if r.get('event') == 'semantic_update']
    inference_slots = [r for r in events if r.get('event') == 'medgemma_inference_slot']
    semantic_failures = list((directory / 'med_guidance').glob('iter_*/semantic_error.json'))
    counters = {key: sum(r.get(key, 0) for r in allocations) for key in (
        'densify_rejected_by_budget', 'densify_rejected_by_probation',
        'densify_rejected_by_confidence', 'budget_priority_changed_selection',
        'clone_candidates', 'clone_selected', 'clone_rejected_by_budget',
        'clone_priority_changed_selection', 'split_candidates', 'split_selected',
        'split_rejected_by_budget', 'split_priority_changed_selection',
        'semantic_priority_changed_selection', 'semantic_supported_candidates')}
    counters.update(actual_recycled=sum(r.get('actual_recycled_count', 0) for r in recycling),
        recycle_events=len(recycling), no_supported_target=sum(r.get('reason') == 'no_supported_target' for r in recycling),
        semantic_updates=len(semantics), raw_roi_count=sum(r.get('raw_roi_count', r.get('roi_count', 0)) for r in semantics),
        roi_count=sum(r['roi_count'] for r in semantics),
        rejected_roi_count=sum(r.get('rejected_roi_count', 0) for r in semantics),
        full_frame_raw_rois=sum(r.get('full_frame_raw_rois', r.get('full_frame_rois', 0)) for r in semantics),
        full_frame_rois=sum(r['full_frame_rois'] for r in semantics),
        nonzero_semantic_updates=sum(r['semantic_nonzero_fraction'] > 0 for r in semantics),
        semantic_failures=len(semantic_failures), medgemma_inference_calls=len(inference_slots),
        medgemma_lock_wait_sec=sum(r.get('wait_sec', 0) for r in inference_slots),
        medgemma_lock_max_wait_sec=max((r.get('wait_sec', 0) for r in inference_slots), default=0),
        clone_added=sum(r['clone_added'] for r in density), split_parents=sum(r['split_parents'] for r in density),
        pruned=sum(r['pruned'] for r in density))
    return dict(status='complete' if completed else 'incomplete', directory=str(directory), latest_step=latest,
        stop_reason=end.get('stop_reason', 'max_iter') if completed else None,
        stopped_iteration=end.get('stopped_iteration', latest) if end else None,
        initial_parameter_sha256=initial.get('parameter_sha256'), counters=counters,
        best=dict(step=best, **{k: tests[best][k] for k in METRICS}),
        best_resources={k: tests[best].get(k) for k in ('test/gaussian_count',
            'test/reconstruction_time_sec', 'test/peak_memory_mb')},
        evaluations={str(s): {k: tests[s][k] for k in METRICS} for s in sorted(tests)},
        fixed_steps={str(s): {k: tests[s][k] for k in METRICS} for s in STEPS + (expected_steps,)
                     if s in tests})


def read_manifest(suite):
    return json.loads((suite / 'manifest.json').read_text(encoding='utf-8'))


def verify_suite(suite, manifest):
    verify_model_contract()
    for path, expected in manifest['source_sha256'].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f'Source changed since prepare: {path}; prepare a new suite')
    datasets = manifest.get('datasets') or [dict(path=manifest['dataset'], sha256=manifest['dataset_sha256'])]
    for dataset in datasets:
        if digest(ROOT / dataset['path']) != dataset['sha256']:
            raise ValueError(f'Dataset changed since prepare: {dataset["path"]}')
    for exp in manifest['experiments']:
        if digest(suite / exp['config']) != exp['config_sha256']:
            raise ValueError(f'Config changed since prepare: {exp["config"]}')


def verify_original(original_root):
    manifest = json.loads((ROOT/'docs/phase1/baseline_manifest.json').read_text(encoding='utf-8'))
    required = {'train_ct_recon.py', 'models/gaussian_model.py', 'data.py', 'utils.py',
                'ct_geometry_projector.py', 'gs_utils/Compute_intensity.py', 'gs_utils/discretize_grid.cu'}
    for item in manifest['files']:
        if item['path'] in required and digest(original_root / item['path']) != item['sha256']:
            raise ValueError(f'Original checkout differs from recorded baseline: {item["path"]}')


def latest_receipt(suite, exp):
    attempts = sorted((suite / 'runs' / f'{exp["id"]}_s{exp["seed"]}').glob('attempt_*/result.json'))
    return json.loads(attempts[-1].read_text(encoding='utf-8')) if attempts else None


def resolve_gpus(args):
    gpus = list(args.gpus or ([args.gpu] if args.gpu is not None else ['0']))
    if not gpus or any(not str(gpu).strip() or ',' in str(gpu) for gpu in gpus):
        raise ValueError('Pass separate physical GPU IDs, for example --gpus 0 1')
    gpus = [str(gpu).strip() for gpu in gpus]
    if len(gpus) != len(set(gpus)):
        raise ValueError('GPU IDs must be unique; one training process is allowed per GPU')
    return gpus


def parallel_map_by_gpu(plans, gpus, worker):
    """Run one plan per explicit GPU slot and keep other slots working after a failure."""
    queue = Queue()
    for plan in plans:
        queue.put(plan)
    failures, lock = [], threading.Lock()

    def consume(gpu):
        while True:
            try:
                plan = queue.get_nowait()
            except Empty:
                return
            try:
                worker(plan, gpu)
            except Exception as exc:
                with lock:
                    failures.append((plan, gpu, exc))
            finally:
                queue.task_done()

    slots = gpus[:max(1, min(len(gpus), len(plans)))]
    threads = [threading.Thread(target=consume, args=(gpu,), name=f'ablation-gpu-{gpu}-slot-{index}')
               for index, gpu in enumerate(slots)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failures


def training_command(args, suite, exp, attempt, gpu):
    entry = ROOT / 'train_ct_recon.py'
    if exp['id'] == 'A0_3dgr' and args.original_root:
        entry = args.original_root.resolve() / 'train_ct_recon.py'
    command = [sys.executable, str(ROOT/'tools/run_seeded_training.py'), '--entry', str(entry),
        '--config', str(suite/exp['config']), '--gpu', gpu, '--output_path', str(attempt),
        '--wandb_project', args.wandb_project, '--wandb_entity', args.wandb_entity,
        '--wandb_run_name', f'{suite.name}_{exp["id"]}_s{exp["seed"]}']
    if exp.get('resume_checkpoint'):
        checkpoint = Path(exp['resume_checkpoint'])
        if not checkpoint.is_file() or digest(checkpoint) != exp['resume_sha256']:
            raise ValueError('Prepared fork checkpoint changed or is missing')
        command += ['--resume', str(checkpoint), '--resume-sha256', exp['resume_sha256'],
                    '--fork-step', str(exp['fork_step'])]
    if exp.get('frozen_volume_prior'):
        prior = Path(exp['frozen_volume_prior'])
        if not prior.is_file() or digest(prior) != exp.get('frozen_volume_prior_sha256'):
            raise ValueError('Prepared frozen volume prior changed or is missing')
        command += ['--frozen-volume-prior', str(prior),
                    '--frozen-volume-prior-sha256', exp['frozen_volume_prior_sha256']]
    return entry, command


def run(args):
    suite = args.suite.resolve()
    manifest = read_manifest(suite)
    verify_suite(suite, manifest)
    if args.original_root:
        verify_original(args.original_root.resolve())
    selected = set(args.ids or GROUPS[args.group])
    known = {exp['id'] for exp in manifest['experiments']}
    if selected - known:
        raise ValueError(f'Experiments not prepared in this suite: {sorted(selected - known)}')
    gpus = resolve_gpus(args)
    if args.workers_per_gpu < 1:
        raise ValueError('--workers-per-gpu must be at least 1')
    if args.cpu_threads_per_worker < 1:
        raise ValueError('--cpu-threads-per-worker must be at least 1')
    gpu_slots = [gpu for _ in range(args.workers_per_gpu) for gpu in gpus]
    plans = []
    for exp in manifest['experiments']:
        if exp['id'] not in selected:
            continue
        previous = latest_receipt(suite, exp)
        if previous and previous.get('status') == 'complete':
            print(f'SKIP complete: {exp["id"]} seed {exp["seed"]}', flush=True)
            continue
        container = suite / 'runs' / f'{exp["id"]}_s{exp["seed"]}'
        existing = sorted(container.glob('attempt_*'))
        if existing and not args.retry:
            raise RuntimeError(f'Existing incomplete attempt: {container}; use --retry for a NEW attempt')
        attempt = container / f'attempt_{len(existing)+1:03d}'
        plans.append((exp, attempt))

    if args.dry_run:
        for index, (exp, attempt) in enumerate(plans):
            _, command = training_command(args, suite, exp, attempt, gpu_slots[index % len(gpu_slots)])
            print(shlex.join(command), flush=True)
        return

    def execute(plan, gpu):
        exp, attempt = plan
        entry, command = training_command(args, suite, exp, attempt, gpu)
        attempt.mkdir(parents=True, exist_ok=False)
        threads = str(args.cpu_threads_per_worker)
        env = dict(os.environ, PYTHONHASHSEED=str(exp['seed']), PYTHONUNBUFFERED='1',
                   WANDB_MODE=args.wandb_mode, OMP_NUM_THREADS=threads,
                   MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                   NUMEXPR_NUM_THREADS=threads)
        receipt = dict(id=exp['id'], seed=exp['seed'], command=command, entry=str(entry),
                       entry_sha256=digest(entry), physical_gpu=gpu, status='running',
                       started=time.strftime('%Y-%m-%dT%H:%M:%S'))
        dump_json(attempt/'result.json', receipt)
        print(f'START {exp["id"]} seed {exp["seed"]} on physical GPU {gpu}; log: {attempt / "console.log"}', flush=True)
        try:
            with (attempt/'console.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            directories = list((attempt/'outputs').glob('*'))
            receipt['exit_code'] = result.returncode
            receipt['status'] = 'failed'
            if len(directories) == 1:
                receipt['run_directory'] = directories[0].relative_to(suite).as_posix()
                if result.returncode == 0:
                    receipt['status'] = collect_run(directories[0], exp.get('expected_steps', manifest['steps']))['status']
        except Exception as exc:
            receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            receipt['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
            dump_json(attempt/'result.json', receipt)
        print(f'END {exp["id"]} seed {exp["seed"]} on physical GPU {gpu}: {receipt["status"]}', flush=True)
        if receipt['status'] != 'complete':
            raise RuntimeError(f'Run did not complete: {attempt / "console.log"}')

    print(f'Launching {len(plans)} pending run(s): physical GPUs {", ".join(gpus)}, '
          f'{args.workers_per_gpu} concurrent worker(s) per GPU, {len(gpu_slots)} total slot(s)', flush=True)
    failures = parallel_map_by_gpu(plans, gpu_slots, execute)
    if not args.defer_report:
        report(suite)
    if failures:
        details = '; '.join(f'{plan[0]["id"]} seed {plan[0]["seed"]} on GPU {gpu}: {exc}'
                            for plan, gpu, exc in failures)
        raise RuntimeError(f'{len(failures)} parallel run(s) failed; other GPUs were allowed to finish. {details}')


def report(suite):
    suite = Path(suite).resolve()
    manifest = read_manifest(suite)
    if manifest.get('kind') == 'mainline':
        from tools.ablate_mainline import report_mainline
        return report_mainline(suite)
    rows = []
    for exp in manifest['experiments']:
        receipt = latest_receipt(suite, exp)
        row = dict(id=exp['id'], seed=exp['seed'], parent=exp['parent'], status='not_run')
        if receipt:
            row['status'] = receipt['status']
            if receipt.get('run_directory'):
                row.update(collect_run(suite/receipt['run_directory'], manifest['steps']))
                if receipt.get('exit_code') != 0:
                    row['status'] = 'failed'
        rows.append(row)
    indexed = {(r['id'], r['seed']): r for r in rows}
    pairs = []
    for row in rows:
        parent = indexed.get((row['parent'], row['seed']))
        if not parent or row['status'] != 'complete' or parent['status'] != 'complete':
            continue
        lh, rh = row.get('initial_parameter_sha256'), parent.get('initial_parameter_sha256')
        valid = 'matched' if lh and rh and lh == rh else 'mismatch' if lh and rh else 'unavailable'
        common = sorted(set(row['fixed_steps']) & set(parent['fixed_steps']), key=int)
        pairs.append(dict(id=row['id'], parent=row['parent'], seed=row['seed'], initialization=valid,
            delta_at_step={s: {k: row['fixed_steps'][s][k] - parent['fixed_steps'][s][k] for k in METRICS} for s in common}))
    baseline_pairs = []
    for row in rows:
        baseline = indexed.get(('A0_3dgr', row['seed']))
        if row['id'] == 'A0_3dgr' or not baseline or row['status'] != 'complete' or baseline['status'] != 'complete':
            continue
        lh, rh = row.get('initial_parameter_sha256'), baseline.get('initial_parameter_sha256')
        common = sorted(set(row['fixed_steps']) & set(baseline['fixed_steps']), key=int)
        baseline_pairs.append(dict(id=row['id'], baseline='A0_3dgr', seed=row['seed'],
            initialization='matched' if lh and rh and lh == rh else 'mismatch' if lh and rh else 'unavailable',
            delta_at_step={s: {k: row['fixed_steps'][s][k]-baseline['fixed_steps'][s][k] for k in METRICS} for s in common}))
    aggregates = []
    for name in SPECS:
        group = [p for p in pairs if p['id'] == name and p['initialization'] == 'matched']
        for step in map(str, sorted(set(STEPS + (manifest['steps'],)))):
            matching = [p for p in group if step in p['delta_at_step']]
            if not matching:
                continue
            values = {metric: [p['delta_at_step'][step][metric] for p in matching] for metric in METRICS}
            mean_delta = {metric: statistics.mean(items) for metric, items in values.items()}
            sd_delta = {metric: statistics.stdev(items) if len(items) > 1 else None
                        for metric, items in values.items()}
            aggregates.append(dict(id=name, step=int(step), n=len(matching),
                mean_delta=mean_delta, sd_delta=sd_delta,
                # Keep the original scalar fields for downstream compatibility.
                mean_delta_psnr=mean_delta[METRICS[0]], sd_delta_psnr=sd_delta[METRICS[0]]))
    dump_json(suite/'ablation_report.json', dict(runs=rows, paired_comparisons=pairs,
        baseline_comparisons=baseline_pairs, paired_seed_summary=aggregates))
    lines = ['# 3DGR architecture ablation', '',
        'Full-volume 3D metrics only. Deltas are child minus parent at the EXACT same step; missing evaluations are not substituted.',
        'Best 3D PSNR is an oracle over the same reconstruction GT, not an independent-patient test score. One seed is exploratory.', '',
        '| Run | Seed | Status | Best PSNR (step) | Final PSNR / SSIM / MSE | Actual recycled | Nonzero maps |',
        '|---|---:|---|---|---|---:|---:|']
    for row in rows:
        best, counters = row.get('best', {}), row.get('counters', {})
        final = row.get('fixed_steps', {}).get(str(manifest['steps']), {})
        best_text = f'{best[METRICS[0]]:.4f} ({best["step"]})' if best else '-'
        final_text = ' / '.join(f'{final[k]:.6f}' for k in METRICS) if final else '-'
        lines.append(f'| {row["id"]} | {row["seed"]} | {row["status"]} | {best_text} | {final_text} | {counters.get("actual_recycled", "-")} | {counters.get("nonzero_semantic_updates", "-")} |')
    lines += ['', '## Paired comparisons', '', '| Child - parent | Seed | Initialization | Step | Delta PSNR | Delta SSIM | Delta MSE |', '|---|---:|---|---:|---:|---:|---:|']
    for pair in pairs:
        for step in ('3600', '6000', str(manifest['steps'])):
            delta = pair['delta_at_step'].get(step)
            if delta:
                cells = ' | '.join(f'{delta[k]:+.6f}' for k in METRICS)
                lines.append(f'| {pair["id"]} - {pair["parent"]} | {pair["seed"]} | {pair["initialization"]} | {step} | {cells} |')
    lines += ['', '## Paired seed summary at final step', '',
        '| Child - parent | N | Mean delta PSNR (SD) | Mean delta SSIM | Mean delta MSE |',
        '|---|---:|---:|---:|---:|']
    for item in aggregates:
        if item['step'] != manifest['steps']:
            continue
        parent = SPECS[item['id']][0]
        psnr_sd = item['sd_delta'][METRICS[0]]
        psnr = f'{item["mean_delta"][METRICS[0]]:+.6f}'
        if psnr_sd is not None:
            psnr += f' ({psnr_sd:.6f})'
        lines.append(f'| {item["id"]} - {parent} | {item["n"]} | {psnr} | '
                     f'{item["mean_delta"][METRICS[1]]:+.6f} | '
                     f'{item["mean_delta"][METRICS[2]]:+.6f} |')
    lines += ['', '## Final-step differences from original 3DGR', '',
        '| Run - A0 | Seed | Initialization | Delta PSNR | Delta SSIM | Delta MSE |', '|---|---:|---|---:|---:|---:|']
    for pair in baseline_pairs:
        delta = pair['delta_at_step'].get(str(manifest['steps']))
        if delta:
            cells = ' | '.join(f'{delta[k]:+.6f}' for k in METRICS)
            lines.append(f'| {pair["id"]} - A0 | {pair["seed"]} | {pair["initialization"]} | {cells} |')
    lines += ['', '## Execution evidence', '',
        'Zero actual recycling means that the allocation intervention was not exercised; it cannot establish a benefit or harm of moving Gaussians.',
        'A parsed nonzero map does not establish anatomical correctness. Inspect ROI/slice outputs, especially full-frame boxes.',
        'Initialization mismatches invalidate paired attribution. CUDA kernels may still be nondeterministic; confirm implicated pairs across 3 seeds.', '']
    for row in rows:
        if 'counters' in row:
            lines.append(f'- {row["id"]} seed {row["seed"]}: `{json.dumps(row["counters"], sort_keys=True)}`')
    (suite/'ablation_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Report: {suite / "ablation_report.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--anatomy', choices=['abdomen','chest','foot','head','jaw'], default='abdomen')
    p.add_argument('--views', type=int, choices=[6,8,10], default=6)
    p.add_argument('--seeds', type=int, nargs='+', default=[2026])
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--model-path', default=GuidanceConfig.model_path)
    p.add_argument('--model-python', default='')
    r = sub.add_parser('run')
    r.add_argument('--suite', type=Path, required=True)
    r.add_argument('--group', choices=GROUPS, default='core')
    r.add_argument('--ids', nargs='+', choices=SPECS)
    gpu_group = r.add_mutually_exclusive_group()
    gpu_group.add_argument('--gpu', help='One physical GPU ID (backwards-compatible sequential mode)')
    gpu_group.add_argument('--gpus', nargs='+', help='Physical GPU IDs available to the experiment scheduler')
    r.add_argument('--workers-per-gpu', type=int, default=1,
                   help='Concurrent experiment processes on each selected GPU (default: 1)')
    r.add_argument('--cpu-threads-per-worker', type=int, default=1,
                   help='CPU math threads reserved for each training process (default: 1)')
    r.add_argument('--wandb-project', default='3dgr-architecture-ablation')
    r.add_argument('--wandb-entity', default='3dgr')
    r.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='offline')
    r.add_argument('--original-root', type=Path, help='Optional read-only original checkout for A0 entry point')
    r.add_argument('--retry', action='store_true', help='New attempt for failed run; preserve old files')
    r.add_argument('--defer-report', action='store_true',
                   help='Do not write shared reports; use when separate terminals control concurrent runs')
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
