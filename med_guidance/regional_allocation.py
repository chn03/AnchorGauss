"""Projection-demand regional admission; no reference volume or voxel target."""
import hashlib
import math
import torch
import torch.nn.functional as F


def volume_digest(volume):
    return hashlib.sha256(volume.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def project_volume(projector, volume):
    # Exactly the layout transformation used by train_ct_recon.py.
    return projector.forward_project(volume[None, ..., None].transpose(1, 4).squeeze(1))


def projection_demand(volume, projector, observed):
    """Negative derivative of observed-ray MSE, using the forward's own adjoint.

    A positive Gaussian can repair underestimation, not excess attenuation.
    This deliberately does not call the wrapper's differently scaled raw BP.
    """
    with torch.enable_grad():
        query = volume.detach().clone().requires_grad_(True)
        predicted = project_volume(projector, query)
        loss = F.mse_loss(predicted, observed.detach())
        derivative, = torch.autograd.grad(loss, query)
    if not torch.isfinite(derivative).all() or not torch.isfinite(loss):
        raise ValueError('Nonfinite projection demand')
    demand = (-derivative).clamp_min(0).detach().cpu().float()
    return demand, predicted.detach(), float(loss.detach())


def shuffled_prior(prior, bins, seed):
    """Permute equal spatial blocks; exactly preserve the value histogram."""
    shape = prior.shape
    if any(n % bins for n in shape):
        raise ValueError('Semantic shuffle requires shape divisible by regional_bins')
    z, y, x = (n // bins for n in shape)
    blocks = prior.reshape(bins,z,bins,y,bins,x).permute(0,2,4,1,3,5).reshape(bins**3,z,y,x)
    generator = torch.Generator(device='cpu').manual_seed(seed + 971)
    order = torch.randperm(bins**3, generator=generator)
    return blocks[order].reshape(bins,bins,bins,z,y,x).permute(0,3,1,4,2,5).reshape(shape)


def allocate_quotas(weights, capacities, count):
    """Capacity-aware largest remainder, with deterministic region tie breaks."""
    capacities = capacities.long()
    quota = torch.zeros_like(capacities)
    remaining = min(int(count), int(capacities[weights > 0].sum()))
    while remaining:
        active = (capacities > quota) & (weights > 0)
        active_weights = torch.where(active, weights.double(), 0.)
        if not active.any():
            break
        ideal = remaining * active_weights / active_weights.sum()
        extra = torch.minimum(ideal.floor().long(), capacities - quota)
        quota += extra
        remaining -= int(extra.sum())
        if remaining == 0:
            break
        active = (capacities > quota) & (weights > 0)
        rank = torch.argsort(torch.where(active, ideal - ideal.floor(), -1.), descending=True, stable=True)
        take = rank[:min(remaining, int(active.sum()))]
        quota[take] += 1
        remaining -= len(take)
    return quota


def _select_by_region(ids, scores, regions, quotas):
    chosen = []
    for region, quota in enumerate(quotas.tolist()):
        if quota:
            candidates = (regions == region).nonzero(as_tuple=True)[0]
            order = torch.argsort(scores[candidates], descending=True, stable=True)
            chosen.append(ids[candidates[order[:quota]]])
    return torch.cat(chosen) if chosen else torch.empty(0, dtype=torch.long)


def select_targets(demand, count, config, semantic=None):
    """One physical-demand maximum per small cell, then quota per coarse region.

    These regions are spatial bins, NOT claimed organ segmentations. Semantic
    support increases a region's share only where ray residuals request mass.
    """
    d = demand.detach().cpu().float()
    bins, cell = config.regional_bins, config.regional_cell_size
    if d.ndim != 3 or any(n % bins or n % cell for n in d.shape):
        raise ValueError('Demand shape must be 3D and divisible by region/cell sizes')
    if not torch.isfinite(d).all() or (d < 0).any():
        raise ValueError('Demand must be finite and nonnegative')
    shape = d.shape
    maxima, indices = F.max_pool3d(d[None,None], cell, cell, return_indices=True)
    valid = maxima.flatten() > 0
    ids = indices.flatten()[valid]
    scores = maxima.flatten()[valid]
    z, y, x = ids // (shape[1]*shape[2]), ids // shape[2] % shape[1], ids % shape[2]
    regions = (z // (shape[0]//bins) * bins + y // (shape[1]//bins)) * bins + x // (shape[2]//bins)
    capacities = torch.bincount(regions, minlength=bins**3)
    # Aggregate all positive physical demand, not just the maxima.
    region_shape = tuple(n//bins for n in shape)
    physical_mass = F.avg_pool3d(d[None,None], region_shape, region_shape).flatten().double()
    physical_quotas = allocate_quotas(physical_mass, capacities, count)
    base = _select_by_region(ids, scores, regions, physical_quotas)
    weighted_mass = physical_mass.clone()
    diagnostics = dict(candidate_count=len(ids), region_quotas=physical_quotas.tolist(),
        physical_region_mass=physical_mass.tolist(), weighted_region_mass=weighted_mass.tolist(),
        semantic_strategy='none', semantic_candidate_pool=0,
        semantic_max_replacements=0, semantic_replacements=0)
    if semantic is None:
        return base, diagnostics
    prior = semantic.detach().cpu().float()
    if prior.shape != d.shape or not torch.isfinite(prior).all():
        raise ValueError('Invalid regional semantic map')
    prior = prior.clamp(0, 1)

    if config.regional_semantic_strategy == 'regional_quota':
        support = F.avg_pool3d((d * prior)[None,None], region_shape, region_shape).flatten().double()
        weighted_mass += config.regional_semantic_weight * support
        quotas = allocate_quotas(weighted_mass, capacities, count)
        selected = _select_by_region(ids, scores, regions, quotas)
        diagnostics.update(region_quotas=quotas.tolist(), weighted_region_mass=weighted_mass.tolist(),
                           semantic_strategy='regional_quota')
        return selected, diagnostics

    # Semantics may only break ties inside a high-physical-demand pool, and may
    # replace at most a declared fraction of the physical regional selection.
    pool_size = min(len(ids), max(len(base), int(math.ceil(count * config.regional_semantic_pool_factor))))
    physical_order = torch.argsort(scores, descending=True, stable=True)
    pool_positions = physical_order[:pool_size]
    pool_ids, pool_scores = ids[pool_positions], scores[pool_positions]
    pool_semantic = prior.flatten()[pool_ids]
    combined = pool_scores * (1 + config.regional_semantic_weight * pool_semantic)
    novel = ~torch.isin(pool_ids, base) & (pool_semantic > 0)
    novel_positions = novel.nonzero(as_tuple=True)[0]
    novel_positions = novel_positions[torch.argsort(combined[novel_positions], descending=True, stable=True)]

    id_to_position = {int(value): position for position, value in enumerate(ids.tolist())}
    base_scores = torch.tensor([scores[id_to_position[int(value)]] for value in base], dtype=scores.dtype)
    base_semantic = prior.flatten()[base]
    base_combined = base_scores * (1 + config.regional_semantic_weight * base_semantic)
    removal_order = torch.argsort(base_combined, descending=False, stable=True)
    maximum = min(int(math.floor(count * config.regional_semantic_fraction)), len(novel_positions), len(base))
    additions, removals = [], []
    for add_position, remove_position in zip(novel_positions[:maximum], removal_order[:maximum]):
        if combined[add_position] <= base_combined[remove_position]:
            continue
        additions.append(pool_ids[add_position])
        removals.append(base[remove_position])
    if additions:
        removed = torch.stack(removals)
        selected = torch.cat((base[~torch.isin(base, removed)], torch.stack(additions)))
    else:
        selected = base
    diagnostics.update(semantic_strategy='physical_tiebreak', semantic_candidate_pool=pool_size,
        semantic_max_replacements=maximum, semantic_replacements=len(additions))
    return selected, diagnostics


def admission_amplitude(predicted, observed, direction, maximum, minimum):
    """Damped exact line search for the linear CT/Gaussian intensity direction."""
    residual = (observed - predicted).double()
    direction = direction.double()
    energy = (direction * direction).sum()
    if not torch.isfinite(energy) or energy <= 0:
        return 0., float((residual*residual).mean())
    optimal = float((residual * direction).sum() / energy)
    amplitude = min(max(0., optimal * .5), maximum)
    before = float((residual*residual).mean())
    after = float(((residual-amplitude*direction)**2).mean())
    if amplitude < minimum or not after < before * (1 - 1e-7):
        return 0., before
    return amplitude, after


@torch.no_grad()
def admit_regional_gaussians(manager, grid, projector, observed):
    """Append only into available slots; no source relocation or active recycling."""
    c, model, iteration = manager.config, manager.model, manager.iteration
    count_before = len(model.get_xyz)
    allowance = manager.gate.available_growth(iteration)
    event = dict(event='regional_birth', iteration=iteration, completed_steps=iteration+1,
        mode=c.regional_semantic_mode, count_before=count_before, count_after=count_before,
        scheduled_cap=manager.gate.budget_cap(iteration), allowed=allowance, added=0,
        semantic_changed=0, semantic_available=manager.semantic_volume is not None,
        semantic_reference_sha256=getattr(manager, 'semantic_reference_sha256', None))
    if allowance <= 0:
        return dict(event, reason='no_free_slots')
    # Render AFTER the optimizer step and ordinary threshold pruning.
    volume = model.grid_sample(grid)[0,...,0].detach()
    demand, predicted, before = projection_demand(volume, projector, observed)
    prior = manager.semantic_volume
    if c.regional_semantic_mode != 'none' and prior is None:
        raise RuntimeError('Regional semantic arm has no valid semantic prior; do not silently run the physical control')
    if c.regional_semantic_mode == 'none':
        prior = None
    elif c.regional_semantic_mode == 'shuffled':
        prior = shuffled_prior(prior.cpu(), c.regional_bins, c.seed)
    ids, diagnostics = select_targets(demand, allowance, c, prior)
    event.update(diagnostics, projection_mse_before=before)
    if prior is not None:
        base_ids, _ = select_targets(demand, allowance, c)
        event['semantic_changed'] = int((~torch.isin(ids, base_ids)).sum())
    if len(ids) == 0:
        return dict(event, reason='no_positive_demand')
    xyz = grid.reshape(-1, 3)[ids.to(grid.device)].detach()
    # Coordinate spacing comes from the actual query grid, not assumed axes.
    spacing = torch.stack([torch.linalg.vector_norm(grid.select(i+1,1) - grid.select(i+1,0), dim=-1).median()
                           for i in range(3)])
    scales = (spacing * c.regional_sigma_voxels).expand_as(xyz).clone()
    if float(scales.min()) < .003:
        raise ValueError('Regional birth scales would be immediately pruned by the original .003 threshold')
    rotations = torch.zeros((len(xyz),4), device=xyz.device, dtype=xyz.dtype)
    rotations[:,0] = 1
    unit_intensity = torch.ones((len(xyz),1), device=xyz.device, dtype=xyz.dtype)
    delta = model.compute_intensity(xyz, grid.unsqueeze(-2), unit_intensity,
        torch.diag_embed(scales.reciprocal().square()), scales)[0,...,0]
    direction = project_volume(projector, delta)
    alpha, after = admission_amplitude(predicted, observed, direction, c.regional_max_intensity,
                                      max(2 * manager.training_config['min_intensity'], 1e-6))
    event.update(intensity=alpha, predicted_projection_mse_after=after)
    if alpha == 0:
        return dict(event, reason='no_safe_positive_amplitude')
    intensities = model.inverse_intensity_activation(unit_intensity * alpha)
    model.densification_postfix(xyz, intensities, model.scaling_inverse_activation(scales), rotations)
    if len(model.get_xyz) > event['scheduled_cap'] or len(model.get_xyz)-count_before > allowance:
        raise RuntimeError('Regional birth violated the count budget')
    return dict(event, added=len(xyz), count_after=len(model.get_xyz), reason='accepted')
