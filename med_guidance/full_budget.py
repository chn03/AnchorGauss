"""Fill every free row with positive, field-preserving copies of surviving kernels.

This maintenance operation is distinct from gradient-threshold densification:
if its candidates cannot fill the hard budget, valid survivors are used in
stable order. No reference volume, random target, zero padding or recycling.
"""
import torch


def distribute_copies(capacities, order, needed):
    """Even rounds in stable order, capped by each parent's positive mass."""
    copies = torch.zeros_like(capacities)
    remaining = int(needed)
    active = order[capacities[order] > 0]
    while remaining and len(active):
        each = max(1, remaining // len(active))
        available = capacities[active] - copies[active]
        proposed = torch.minimum(available, torch.full_like(available, each))
        # Stable prefix truncation also handles remaining < active count.
        earlier = proposed.cumsum(0) - proposed
        proposed = torch.minimum(proposed, (remaining - earlier).clamp_min(0))
        copies[active] += proposed
        remaining -= int(proposed.sum())
        active = active[copies[active] < capacities[active]]
    return copies, remaining


@torch.no_grad()
def fill_budget(manager):
    model, tracker = manager.model, manager.tracker
    target = int(manager.training_config['max_gaussians'])
    before = len(model.get_xyz)
    if len(tracker) != before:
        raise RuntimeError('Full-budget fill: model/tracker row mismatch')
    if before > target:
        raise RuntimeError(f'Full-budget count exceeded: {before} > {target}')
    if before == target:
        return None
    if before == 0:
        raise RuntimeError('Cannot fill the Gaussian budget: no surviving kernel to clone')
    needed = target - before
    intensity = model.get_intensity.detach().reshape(-1)
    scales = model.get_scaling.detach()
    xyz = model.get_xyz.detach()
    # Keep parent and child comfortably above the ordinary pruning threshold.
    floor = max(2 * float(manager.training_config['min_intensity']), torch.finfo(intensity.dtype).eps)
    valid = (torch.isfinite(xyz).all(1) & (xyz >= 0).all(1) & (xyz <= 1).all(1)
             & torch.isfinite(scales).all(1) & (scales >= .003).all(1)
             & torch.isfinite(model._rotation).all(1) & (model._rotation.norm(dim=1) > 0)
             & torch.isfinite(intensity) & (intensity >= 2 * floor))
    capacities = torch.where(valid, (intensity / floor).floor().sub(1).clamp(0, needed), 0).long()
    ids = torch.arange(before, device=xyz.device)
    preferred_ids = manager.full_budget_candidate_ids
    preferred = torch.zeros(before, dtype=torch.bool, device=xyz.device)
    if preferred_ids is not None:
        preferred = torch.isin(tracker.data['gaussian_id'], preferred_ids) & valid
    # First reuse ordinary gradient-qualified clone candidates. If necessary,
    # fall back to other valid survivors; record that distinction explicitly.
    primary, missing = distribute_copies(capacities, ids[preferred], needed)
    fallback, missing = distribute_copies(capacities-primary, ids[valid & ~preferred], missing)
    copies = primary + fallback
    if missing:
        raise RuntimeError(f'Cannot fill {target} positive Gaussians without creating below-threshold copies; '
                           f'{missing} rows unsupported. No model parameters were changed.')
    parent_ids = ids.repeat_interleave(copies)
    affected = copies > 0
    shared = intensity / (copies.to(intensity.dtype) + 1)
    new_xyz = model._xyz[parent_ids].clone()
    new_scaling = model._scaling[parent_ids].clone()
    new_rotation = model._rotation[parent_ids].clone()
    new_intensity = model.inverse_intensity_activation(shared[parent_ids, None])
    # One parent with k children contributes (k+1) * a/(k+1) = a.
    # Existing parent Adam states are retained, as in the original clone;
    # densification_postfix supplies zero Adam states for the new rows.
    model._intensity[affected] = model.inverse_intensity_activation(shared[affected, None])
    model.densification_postfix(new_xyz, new_intensity, new_scaling, new_rotation)
    if len(model.get_xyz) != target or len(tracker) != target:
        raise RuntimeError('Full-budget fill failed its exact-count invariant')
    return dict(event='full_budget_fill', iteration=manager.iteration,
        completed_steps=manager.iteration+1, target=target, count_before=before,
        count_after=len(model.get_xyz), added=needed, qualified_copies=int(primary.sum()),
        fallback_copies=int(fallback.sum()), parent_count=int(affected.sum()),
        max_children_per_parent=int(copies.max()), min_copy_intensity=float(shared[affected].min()))
