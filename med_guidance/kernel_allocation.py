"""Local kernel-sensitive allocation; only observed projections enter this module.

The gradient passes through each actual Gaussian kernel and the CT projector.
This is a first-order proposal score, not a proof of 3D benefit. Acceptance still
measures actual observed-ray loss. Local moves preserve shape, intensity and Adam.
"""
import math
import torch

from .regional_allocation import project_volume, shuffled_prior


def kernel_candidates(manager, grid, projector, observed):
    model, c, data = manager.model, manager.config, manager.tracker.data
    with torch.enable_grad():
        volume = model.grid_sample(grid)[0, ..., 0]
        predicted = project_volume(projector, volume)
        loss = (predicted-observed.detach()).square().mean()
        gradient, = torch.autograd.grad(loss, model._xyz)
    predicted, gradient = predicted.detach(), gradient.detach()
    if not torch.isfinite(gradient).all() or not torch.isfinite(loss):
        raise ValueError('Nonfinite kernel projection gradient')
    with torch.no_grad():
        # Coordinates are z,y,x in [0,1]. Bound displacement in voxel units.
        spacing = grid.new_tensor([1/(n-1) for n in grid.shape[1:4]])
        voxel_gradient = gradient*spacing
        norm = voxel_gradient.norm(dim=-1, keepdim=True)
        delta = -voxel_gradient/norm.clamp_min(1e-30)*spacing*c.allocation_step_voxels
        xyz = (model.get_xyz+delta).clamp(0, 1)
        score = -(gradient*(xyz-model.get_xyz)).sum(-1)
        eligible = (torch.isfinite(model.get_xyz).all(-1)
            & (model.get_xyz >= 0).all(-1) & (model.get_xyz <= 1).all(-1)
            & torch.isfinite(model.get_scaling).all(-1) & (model.get_scaling >= .003).all(-1)
            & torch.isfinite(model.get_intensity).all(-1) & (model.get_intensity > 0).all(-1)
            & torch.isfinite(model._rotation).all(-1) & (model._rotation.norm(dim=-1)>0)
            & (manager.iteration-data['birth_iteration'] >= c.allocation_min_age)
            & ((data['last_recycle_iteration'] < 0)
               | (manager.iteration-data['last_recycle_iteration'] >= c.allocation_cooldown))
            & (data['recycle_count'] == 0) & (score > 0))
        slots = eligible.nonzero(as_tuple=True)[0]
        order = torch.argsort(score[slots], descending=True, stable=True)
        slots = slots[order]
        return dict(slots=slots, xyz=xyz[slots].detach(), scores=score[slots].detach(),
                    predicted=predicted, volume=volume.detach())


def tissue_at_targets(tissue, xyz):
    if tissue is None or tissue.ndim != 4 or tissue.shape[0] != 2:
        raise ValueError('Local semantic allocation requires separate bone/soft_tissue channels')
    if not torch.isfinite(tissue).all() or (tissue < 0).any() or (tissue > 1).any():
        raise ValueError('Invalid tissue support')
    if ((tissue > 0).sum(0) > 1).any():
        raise ValueError('Conflicting tissue classes must abstain before allocation')
    shape = torch.tensor(tissue.shape[1:], device=xyz.device)-1
    indices = (xyz*shape).round().long().cpu()
    return tissue.cpu()[:, indices[:,0], indices[:,1], indices[:,2]].T.to(xyz.device)


def rank_candidates(candidates, count, config, tissue=None, replacement_limit=None):
    """Semantics only reorder a fixed physical top-pool; unknown gets no bonus.

    Both class channels are retained and logged. Equal class coefficients avoid
    asserting that bone is intrinsically more valuable than soft tissue.
    """
    scores = candidates['scores']
    count = min(count, len(scores))
    base = torch.arange(count, device=scores.device)
    if tissue is None or not count:
        return base, dict(semantic_replacements=0, selected_tissue_counts=None)
    size = min(len(scores), max(count, math.ceil(count*config.regional_semantic_pool_factor)))
    support = tissue_at_targets(tissue, candidates['xyz'][:size])
    combined = scores[:size]*(1+config.regional_semantic_weight*support.sum(-1))
    extras = torch.arange(count, size, device=scores.device)
    extras = extras[support[count:].sum(-1)>0]
    extras = extras[torch.argsort(combined[extras], descending=True, stable=True)]
    removals = torch.argsort(combined[:count], stable=True)
    limit = min(len(extras), int(count*config.regional_semantic_fraction))
    if replacement_limit is not None:
        limit = min(limit, replacement_limit)
    selected = base.clone()
    changed = 0
    for extra, remove in zip(extras[:limit], removals[:limit]):
        if combined[extra] > combined[remove]:
            selected[remove] = extra
            changed += 1
    labels = support[selected]
    return selected, dict(semantic_replacements=changed,
        selected_tissue_counts=dict(bone=int((labels[:,0]>0).sum()),
            soft_tissue=int((labels[:,1]>0).sum()), unknown=int((labels.sum(-1)==0).sum())))


@torch.no_grad()
def propose_local(manager, grid, projector, observed):
    model, c = manager.model, manager.config
    n = len(model.get_xyz)
    if n != len(manager.tracker) or n != int(manager.training_config['max_gaussians']):
        raise RuntimeError('Local allocation requires exact live budget')
    candidates = kernel_candidates(manager, grid, projector, observed)
    tissue = None
    dose = {}
    replacement_limit = None
    if c.allocation_mode in ('semantic', 'shuffled'):
        tissue = manager.tissue_volume
        if tissue is None or not (tissue > 0).any():
            raise RuntimeError('Local allocation has no confirmed tissue support')
        shuffled = torch.stack([shuffled_prior(t, c.regional_bins, c.seed) for t in tissue])
        if c.allocation_match_semantic_dose:
            _, true_stats = rank_candidates(candidates, c.allocation_max_slots, c, tissue)
            _, shuffled_stats = rank_candidates(candidates, c.allocation_max_slots, c, shuffled)
            replacement_limit = min(true_stats['semantic_replacements'], shuffled_stats['semantic_replacements'])
            dose = dict(semantic_true_available=true_stats['semantic_replacements'],
                semantic_shuffled_available=shuffled_stats['semantic_replacements'],
                semantic_matched_limit=replacement_limit,
                dose_scope='matched_counterfactuals_at_current_state_not_across_diverged_trajectories')
        if c.allocation_mode == 'shuffled':
            tissue = shuffled
    chosen, diagnostics = rank_candidates(candidates, c.allocation_max_slots, c, tissue, replacement_limit)
    slots = candidates['slots'][chosen]
    before = float((observed.double()-candidates['predicted'].double()).square().mean())
    event = dict(event='budgeted_allocation', operator='local_kernel', mode=c.allocation_mode,
        iteration=manager.iteration, completed_steps=manager.iteration+1,
        count_before=n, count_after=n, eligible_donors=len(candidates['slots']),
        proposed=len(slots), moved=0, semantic_changed_proposed=diagnostics['semantic_replacements'],
        semantic_changed_accepted=0, projection_mse_before=before,
        semantic_reference_sha256=manager.semantic_reference_sha256, **diagnostics, **dose)
    if not len(slots):
        return dict(event, reason='no_positive_kernel_demand'), None
    source = model.get_xyz[slots].detach()
    old = model.compute_intensity(source, grid.unsqueeze(-2), model.get_intensity[slots],
        model.get_inv_covariance[slots], model.get_scaling[slots])[0,...,0]
    removed = project_volume(projector, old)
    for fraction in (1., .5, .25, .125):
        xyz = source+fraction*(candidates['xyz'][chosen]-source)
        new = model.compute_intensity(xyz, grid.unsqueeze(-2), model.get_intensity[slots],
            model.get_inv_covariance[slots], model.get_scaling[slots])[0,...,0]
        predicted = candidates['predicted']-removed+project_volume(projector, new)
        after = float((predicted.double()-observed.double()).square().mean())
        if math.isfinite(after) and after < before*(1-1e-6):
            replacements = {g['name']:g['params'][0][slots].detach().clone()
                            for g in model.optimizer.param_groups}
            replacements['xyz'] = xyz
            event.update(predicted_projection_mse_after=after, local_step_fraction=fraction,
                         optimizer_state_preserved=True, shape_intensity_preserved=True)
            return event, dict(slots=slots, replacements=replacements, reset_optimizer=False)
    return dict(event, reason='local_line_search_rejected'), None


@torch.no_grad()
def attach_query_demand(records, candidates, config):
    """Attach code-owned cell scores to metadata (also crosses subprocess boundary).

    Scores use only the top physical pool. Slabs around sampled centers cover
    unsampled z positions; later shared-cell planning combines adjacent slabs.
    """
    limit = min(len(candidates['scores']), math.ceil(config.allocation_max_slots*config.regional_semantic_pool_factor))
    xyz, scores = candidates['xyz'][:limit].cpu(), candidates['scores'][:limit].cpu()
    for record in records:
        meta = record['metadata']
        depth = meta['volume_shape'][0]
        z = xyz[:,0]*(depth-1)
        mask = (z-meta['slice_index']).abs() <= config.slice_stride/2
        rowcol = (xyz[:,1:]*config.tissue_grid_size).long().clamp(0, config.tissue_grid_size-1)
        cells = rowcol[:,0]*config.tissue_grid_size+rowcol[:,1]
        weights = torch.zeros(config.tissue_grid_size**2)
        weights.scatter_add_(0, cells[mask], scores[mask])
        meta['allocation_cell_scores'] = weights.tolist()
        meta['query_demand_source'] = 'actual_gaussian_xyz_observed_projection_gradient'
    return records
