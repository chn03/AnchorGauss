"""Read existing forks/priors; decompose allocation without rerunning MedGemma.

Deletion-only and insertion-only are field counterfactuals, not fixed-budget
training arms. Only the accepted combined action and the unchanged control are
continued. Continuation disables ALL density/semantic updates in BOTH arms.
Reference voxels enter evaluation only. The data factory reproduces the existing
synthetic measured projections once, as in the main trainer.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def trainer_helpers():
    """Reuse exact metric/LR defaults without executing the training CLI."""
    import numpy as np
    import torch
    from skimage.metrics import structural_similarity
    names = {'get_psnr_3d_sax', 'get_ssim_3d_sax', 'tv_regularization', 'OptimizationParams'}
    tree = ast.parse((ROOT/'train_ct_recon.py').read_text(encoding='utf-8-sig'))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError('Trainer metric/optimization helpers changed')
    env = dict(np=np, torch=torch, compare_ssim=structural_similarity)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'trainer_helpers', 'exec'), env)
    return env


def evaluate(volume, reference, projector, observed, helpers):
    import torch
    from med_guidance.regional_allocation import project_volume
    with torch.no_grad():
        return dict(projection_mse=float((project_volume(projector, volume).double()-observed.double()).square().mean()),
            volume_mse=float((volume.double()-reference.double()).square().mean()),
            psnr_3d=helpers['get_psnr_3d_sax'](volume, reference),
            ssim_3d=helpers['get_ssim_3d_sax'](volume, reference))


def decompose(model, grid, proposal):
    """Same fitted insertion in all counterfactuals; never re-fit with GT."""
    import torch
    with torch.no_grad():
        baseline = model.grid_sample(grid)[0,...,0].detach()
        slots, replacement = proposal['slots'], proposal['replacements']
        removed = model.compute_intensity(model.get_xyz[slots], grid.unsqueeze(-2),
            model.get_intensity[slots], model.get_inv_covariance[slots], model.get_scaling[slots])[0,...,0]
        groups = model.optimizer.param_groups
        original = {g['name']:g['params'][0][slots].detach().clone() for g in groups}
        try:
            for group in groups:
                group['params'][0][slots] = replacement[group['name']]
            inserted = model.compute_intensity(model.get_xyz[slots], grid.unsqueeze(-2),
                model.get_intensity[slots], model.get_inv_covariance[slots], model.get_scaling[slots])[0,...,0]
            combined_actual = model.grid_sample(grid)[0,...,0].detach()
        finally:
            for group in groups:
                group['params'][0][slots] = original[group['name']]
        return dict(baseline=baseline, removal_only=baseline-removed, insertion_only=baseline+inserted,
            combined=combined_actual), float((combined_actual-(baseline-removed+inserted)).abs().max())


def continue_projection_training(model, config, start, steps, grid, projector, observed,
                                 low_grids, low_projector, low_observed, helpers):
    """No GT argument. Same LR, low/full blend and baseline TV; no density events."""
    import torch
    from med_guidance.regional_allocation import project_volume
    defaults = helpers['OptimizationParams']()
    base_lr = dict(intensity=defaults.intensity_lr, scaling=defaults.scaling_lr, rotation=defaults.rotation_lr)
    low_stage = int(config['low_reso_stage'])
    transition = int(config.get('transition_iters', 1000))
    decay_start = int(config.get('non_xyz_lr_decay_start', low_stage))
    decay_end = int(config.get('non_xyz_lr_decay_end', config['max_iter']))
    tv = helpers['tv_regularization']
    def objective(g, p, y):
        volume = model.grid_sample(g)
        return (project_volume(p, volume[0,...,0])-y).square().mean()+config['tv_weight']*tv(volume)
    for iteration in range(start, start+steps):
        model.optimizer.zero_grad(set_to_none=True)
        model.update_learning_rate(iteration)
        if decay_end > decay_start and iteration >= decay_start:
            fraction = min(1., (iteration-decay_start)/(decay_end-decay_start))
            multiplier = float(config.get('non_xyz_lr_decay_factor', .2))**fraction
            for group in model.optimizer.param_groups:
                if group['name'] in base_lr:
                    group['lr'] = base_lr[group['name']]*multiplier
        low_index = iteration % len(low_grids)
        if iteration < low_stage:
            loss = objective(low_grids[low_index], low_projector, low_observed[low_index])
        elif transition > 0 and iteration < low_stage+transition:
            alpha = min(1., (iteration-low_stage+1)/transition)
            loss = (1-alpha)*objective(low_grids[low_index], low_projector, low_observed[low_index])
            loss = loss+alpha*objective(grid, projector, observed)
        else:
            loss = objective(grid, projector, observed)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite diagnostic continuation objective')
        loss.backward()
        clip = float(config.get('clip_grad_norm', 1.))
        if clip > 0:
            torch.nn.utils.clip_grad_norm_([g['params'][0] for g in model.optimizer.param_groups], clip)
        model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)


def resolve_fork(suite, repeat):
    import yaml
    from tools import ablate_architecture as arch
    manifest = arch.read_manifest(suite)
    matches = [e for e in manifest['experiments'] if e['repeat']==repeat and e['condition']=='W_physical']
    if len(matches) != 1:
        raise ValueError('Expected one W_physical fork for requested repeat')
    warmup = matches[0]
    receipt = arch.latest_receipt(suite, warmup)
    if not receipt or receipt.get('status') != 'complete' or receipt.get('exit_code') != 0:
        raise ValueError('Physical warmup must be complete')
    checkpoint = suite/receipt['run_directory']/'checkpoints/last_model.pth'
    digest = arch.digest(checkpoint)
    branches = [e for e in manifest['experiments'] if e['repeat']==repeat and e['condition']!='W_physical']
    if not branches or any(e.get('resume_sha256') != digest for e in branches):
        raise ValueError('Existing branches do not pin this common checkpoint')
    physical = next((e for e in branches if e['condition']=='V1_physical_move'), branches[0])
    path = suite/physical['config']
    if arch.digest(path) != physical['config_sha256']:
        raise ValueError('Stored branch config changed')
    config = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    data = Path(config['img_path'])
    data = data if data.is_absolute() else ROOT/data
    if not any(item['sha256']==arch.digest(data) for item in manifest['datasets']):
        raise ValueError('Dataset no longer matches suite')
    config['fork_checkpoint_sha256'] = digest
    return checkpoint, config, digest


def run(args):
    import numpy as np
    import torch
    from dataclasses import replace
    from data import ImageDataset_3D
    from models.gaussian_model import GaussianModel
    from projection_protocol import configured_start_angles, make_conebeam_projector, low_resolution_views
    from med_guidance.checkpoint import restore_rng
    from med_guidance.guidance_manager import GuidanceManager
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.regional_allocation import project_volume, volume_digest
    from med_guidance.tissue_prior import build_tissue_volume, prepare_tissue_support
    from med_guidance.budgeted_allocation import propose_transport, apply_proposal
    from med_guidance.semantic_reference import reference_identity
    import tempfile

    if args.steps < 0 or args.cpu_threads < 1:
        raise ValueError('steps must be nonnegative and cpu-threads positive')
    torch.set_num_threads(args.cpu_threads)
    checkpoint, config, digest = resolve_fork(args.suite.resolve(), args.repeat)
    if config.get('train_angle_protocol') != 'configured_start' or config.get('low_reso_supervision_mode') != 'average_pool':
        raise ValueError('This diagnostic requires the new configured_start/average_pool protocol')
    if not torch.cuda.is_available():
        raise RuntimeError('Run in the existing CUDA/ODL/ASTRA training environment')
    payload = torch.load(checkpoint, map_location='cuda', weights_only=False)
    start = int(payload['iteration'])
    if not payload.get('rng_state') or not payload.get('med_guidance'):
        raise ValueError('Checkpoint must include RNG, optimizer and tracker')
    path = Path(config['img_path'])
    grid, reference = ImageDataset_3D(str(path if path.is_absolute() else ROOT/path), config['img_size'])[0]
    grid, reference = grid[None].cuda(), reference[None].cuda()
    angles = configured_start_angles(config['num_proj'], config.get('startAngle', 0), config.get('totalAngle',180))
    projector = make_conebeam_projector(config['img_size'], config['proj_size'], config['num_proj'], view_angles=angles, geometry_mode='legacy')
    low_projector = make_conebeam_projector(tuple(n//2 for n in config['img_size']),config['proj_size'],
        config['num_proj'],view_angles=angles,geometry_mode=config['low_reso_geometry_mode'],reference_image_size=config['img_size'])
    # Data factory: reproduce synthetic observations ONCE; all downstream
    # selection, acceptance and optimization receive projections, never CT voxels.
    with torch.no_grad():
        observed = project_volume(projector, reference[0,...,0]).detach()
        low_volumes, low_grids = low_resolution_views(reference,grid,config['low_reso_supervision_mode'])
        low_observed = [project_volume(low_projector,v[0,...,0]).detach() for v in low_volumes]
    del low_volumes
    truth = reference[0,...,0].detach()
    helpers = trainer_helpers()
    cache_path = args.suite.resolve()/'semantic_cache'/f'r{args.repeat:02d}.json'
    tissue, prior_hash = None, None
    if any(m != 'physical' for m in args.modes):
        cache = json.loads(cache_path.read_text(encoding='utf-8'))
        source = torch.from_numpy(np.load(cache_path.with_suffix('.volume.npy'),allow_pickle=False))
        cfg = GuidanceConfig.from_dict(config['med_guidance'])
        from types import SimpleNamespace
        identity = reference_identity(SimpleNamespace(config=cfg, training_config=config, iteration=start))
        if cache['identity'] != identity or cache['snapshot_sha256'] != volume_digest(source):
            raise ValueError('Frozen prior identity/source mismatch; do not regenerate it for this audit')
        tissue = prepare_tissue_support(source,build_tissue_volume(cache['results'],source.shape,cfg),
            replace(cfg,regularization_mode='tissue'),require_both=False)
        prior_hash = hashlib.sha256(json.dumps(cache['results'],sort_keys=True).encode()).hexdigest()
    report = dict(checkpoint=str(checkpoint),checkpoint_sha256=digest,prior_sha256=prior_hash,
        fork_step=start, continuation_steps=args.steps, baseline={}, arms=[],
        protocol='one pre-step intervention; identical projection/TV continuation; no densification or further guidance',
        gt_use='offline metrics only; synthetic projections constructed once by data factory',
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            'train_ct_recon.py','med_guidance/budgeted_allocation.py','med_guidance/kernel_allocation.py',
            'tools/audit_allocation_effects.py')})
    with tempfile.TemporaryDirectory(prefix='3dgr_allocation_audit_') as temporary:
        def fresh(operator, mode):
            model = GaussianModel()
            model.restore(copy.deepcopy(payload['model_args']),helpers['OptimizationParams']())
            cfg = copy.deepcopy(config)
            cfg['med_guidance'].update(allocation_operator=operator,allocation_mode=mode,
                                      allocation_match_semantic_dose=(operator=='local_kernel'))
            manager = GuidanceManager(model,cfg,temporary,start)
            manager.load_state_dict(copy.deepcopy(payload['med_guidance']),start)
            manager.iteration = start
            manager.tissue_volume = tissue
            manager.semantic_volume = tissue.max(0).values if tissue is not None else None
            manager.semantic_reference_sha256 = prior_hash
            restore_rng(payload['rng_state'])
            return model, manager
        def metrics(model):
            with torch.no_grad():
                return evaluate(model.grid_sample(grid)[0,...,0],truth,projector,observed,helpers)
        def continuation(model):
            continue_projection_training(model,config,start,args.steps,grid,projector,observed,
                low_grids,low_projector,low_observed,helpers)
            return metrics(model)
        model, manager = fresh('legacy_reset','physical')
        report['baseline']['before'] = metrics(model)
        report['baseline']['continued'] = continuation(model)
        print(json.dumps({k:v for k,v in report.items() if k!='arms'},ensure_ascii=False,allow_nan=False),flush=True)
        del model, manager
        import gc
        gc.collect()
        for operator in args.operators:
            for mode in args.modes:
                model, manager = fresh(operator,mode)
                event, proposal = propose_transport(manager,grid,projector,observed)
                row = dict(operator=operator,mode=mode,proposal=event)
                if proposal is not None:
                    fields, error = decompose(model,grid,proposal)
                    row['field_identity_max_error'] = error
                    row['immediate'] = {k:evaluate(v,truth,projector,observed,helpers) for k,v in fields.items()}
                    del fields
                    accepted = apply_proposal(manager,grid,projector,observed,dict(event),proposal)
                    row['acceptance'] = accepted
                    # Rejected proposals remain exactly the unchanged control.
                    row['continued'] = continuation(model)
                    row['delta_after_continuation'] = {k:row['continued'][k]-report['baseline']['continued'][k]
                                                       for k in row['continued']}
                report['arms'].append(row)
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
                del model,manager,proposal
                import gc
                gc.collect()
        print('Stage | projection MSE | volume MSE | PSNR | SSIM | delta volume MSE vs paired control',flush=True)
        for row in report['arms']:
            for stage,value in dict(row.get('immediate',{}),continued=row.get('continued')).items():
                if value is None:
                    continue
                control = report['baseline']['continued' if stage=='continued' else 'before']
                print(f'{row["operator"]}/{row["mode"]}/{stage} | {value["projection_mse"]:.9g} | '
                      f'{value["volume_mse"]:.9g} | {value["psnr_3d"]:.6f} | {value["ssim_3d"]:.6f} | '
                      f'{value["volume_mse"]-control["volume_mse"]:+.9g}')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as handle:
            json.dump(report,handle,ensure_ascii=False,indent=2,allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--repeat',type=int,default=1)
    parser.add_argument('--operators',nargs='+',choices=['legacy_reset','local_kernel'],default=['legacy_reset','local_kernel'])
    parser.add_argument('--modes',nargs='+',choices=['physical','semantic','shuffled'],default=['physical','semantic','shuffled'])
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--cpu-threads',type=int,default=1)
    parser.add_argument('--output',type=Path,help='Optional new JSON path; default prints only')
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('Output already exists; choose a new path')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.chdir(ROOT)
    run(args)


if __name__ == '__main__':
    main()
