"""Count-preserving transport, accepted only after measuring the actual ray loss.

No reference CT enters this operator. A small positive-mass proxy proposes old
slots; it is not claimed to measure their 3D importance. Source removal and
target insertion are evaluated together, with rollback before touching Adam or
tracker state. Lower observed-ray error does not guarantee better 3D quality.
"""
import torch

from .regional_allocation import projection_demand, project_volume, select_targets, shuffled_prior


def due(config, iteration):
    return (config.allocation_mode != 'off'
            and config.allocation_start_iter <= iteration < config.allocation_stop_iter
            and (iteration-config.allocation_start_iter) % config.allocation_interval == 0)


@torch.no_grad()
def donor_slots(model, tracker, iteration, config):
    d = tracker.data
    xyz,scale,intensity = model.get_xyz,model.get_scaling,model.get_intensity.reshape(-1)
    mass = intensity * scale.prod(-1)
    eligible = (torch.isfinite(xyz).all(-1) & (xyz>=0).all(-1) & (xyz<=1).all(-1)
        & torch.isfinite(scale).all(-1) & (scale>=.003).all(-1)
        & torch.isfinite(model._rotation).all(-1) & (model._rotation.norm(dim=-1)>0)
        & torch.isfinite(mass) & (mass>0)
        & (iteration-d['birth_iteration']>=config.allocation_min_age)
        & ((d['last_recycle_iteration']<0) | (iteration-d['last_recycle_iteration']>=config.allocation_cooldown))
        & (d['recycle_count']==0))
    ids = eligible.nonzero(as_tuple=True)[0]
    order = torch.argsort(mass[ids],stable=True)
    return ids[order[:config.allocation_max_slots]],len(ids)


def fit_replacement(predicted, observed, removed_direction, added_unit_direction, maximum, minimum):
    residual = (observed-predicted+removed_direction).double()
    direction = added_unit_direction.double()
    energy = direction.square().sum()
    before = float((observed.double()-predicted.double()).square().mean())
    if not torch.isfinite(energy) or energy <= 0:
        return 0.,before
    optimum = float((residual*direction).sum()/energy)
    alpha = min(maximum,max(0.,optimum))
    after = float((residual-alpha*direction).square().mean())
    if alpha < minimum or not after < before*(1-1e-6):
        return 0.,before
    return alpha,after


@torch.no_grad()
def propose_transport(manager, grid, projector, observed):
    """Read-only proposal API shared by training and the offline attribution tool."""
    if manager.config.allocation_operator == 'local_kernel':
        from .kernel_allocation import propose_local
        return propose_local(manager, grid, projector, observed)
    model,c,tracker = manager.model,manager.config,manager.tracker
    n = len(model.get_xyz)
    if n != len(tracker) or n != int(manager.training_config['max_gaussians']):
        raise RuntimeError('Transport requires the exact live Gaussian budget')
    event = dict(event='budgeted_allocation',iteration=manager.iteration,
        completed_steps=manager.iteration+1,mode=c.allocation_mode,count_before=n,count_after=n,
        proposed=0,moved=0,semantic_changed_proposed=0,semantic_changed_accepted=0,
        semantic_reference_sha256=manager.semantic_reference_sha256)
    slots,available = donor_slots(model,tracker,manager.iteration,c)
    event['eligible_donors']=available
    if not len(slots):
        return dict(event,reason='no_mature_donor'), None
    volume = model.grid_sample(grid)[0,...,0].detach()
    demand,predicted,_ = projection_demand(volume,projector,observed)
    before = float((observed.double()-predicted.double()).square().mean())
    prior = None
    if c.allocation_mode in ('semantic','shuffled'):
        if manager.semantic_volume is None or not (manager.semantic_volume>0).any():
            raise RuntimeError('Semantic transport has no nonzero confirmed anatomical support')
        prior = manager.semantic_volume.cpu()
        if c.allocation_mode == 'shuffled':
            prior = shuffled_prior(prior,c.regional_bins,c.seed)
    ids,diagnostics = select_targets(demand,len(slots),c,prior)
    slots = slots[:len(ids)]
    event.update(proposed=len(ids),projection_mse_before=before,
        semantic_replacements=diagnostics['semantic_replacements'])
    if prior is not None:
        base_ids,_ = select_targets(demand,len(slots),c)
        event['semantic_changed_proposed']=int((~torch.isin(ids,base_ids)).sum())
        event['selected_semantic_mean']=float(prior.flatten()[ids].mean()) if len(ids) else 0.
    if not len(ids):
        return dict(event,reason='no_positive_projection_demand'), None
    xyz = grid.reshape(-1,3)[ids.to(grid.device)].detach()
    spacing = torch.stack([torch.linalg.vector_norm(grid.select(i+1,1)-grid.select(i+1,0),dim=-1).median()
                           for i in range(3)])
    scales = (spacing*c.regional_sigma_voxels).expand_as(xyz).clone()
    if not torch.isfinite(scales).all() or float(scales.min()) < .003:
        raise ValueError('Transport target scales must survive ordinary pruning')
    old_field = model.compute_intensity(model.get_xyz[slots],grid.unsqueeze(-2),model.get_intensity[slots],
        model.get_inv_covariance[slots],model.get_scaling[slots])[0,...,0]
    unit = torch.ones((len(slots),1),device=xyz.device,dtype=xyz.dtype)
    new_field = model.compute_intensity(xyz,grid.unsqueeze(-2),unit,
        torch.diag_embed(scales.reciprocal().square()),scales)[0,...,0]
    alpha,estimated = fit_replacement(predicted,observed,project_volume(projector,old_field),
        project_volume(projector,new_field),c.regional_max_intensity,
        max(2*float(manager.training_config['min_intensity']),1e-6))
    event.update(proposed_intensity=alpha,predicted_projection_mse_after=estimated)
    if alpha == 0:
        return dict(event,reason='joint_source_target_loss_not_improved'), None
    rotation = torch.zeros((len(slots),4),device=xyz.device,dtype=xyz.dtype)
    rotation[:,0]=1
    replacements = dict(xyz=xyz,intensity=model.inverse_intensity_activation(unit*alpha),
        scaling=model.scaling_inverse_activation(scales),rotation=rotation)
    return event, dict(slots=slots, replacements=replacements, reset_optimizer=True)


@torch.no_grad()
def apply_proposal(manager, grid, projector, observed, event, proposal):
    """Measured-ray acceptance only. No GT or offline metric is accepted here."""
    if proposal is None:
        return event
    model, tracker = manager.model, manager.tracker
    n = len(model.get_xyz)
    slots, replacements = proposal['slots'], proposal['replacements']
    xyz = replacements['xyz']
    before = event['projection_mse_before']
    if not all(torch.isfinite(v).all() for v in replacements.values()):
        raise ValueError('Nonfinite transport proposal; model unchanged')
    groups = model.optimizer.param_groups
    if {g['name'] for g in groups} != set(replacements) or any(len(g['params']) != 1 for g in groups):
        raise ValueError('Unexpected Gaussian optimizer layout; transport not applied')
    originals = {g['name']:g['params'][0][slots].detach().clone() for g in groups}
    accepted = False
    try:
        for group in groups:
            group['params'][0][slots] = replacements[group['name']]
        # Check the full actual renderer, not just the linear estimate. Roll back
        # on rejection or exceptions without disturbing gradients/Adam/tracker.
        actual = project_volume(projector,model.grid_sample(grid)[0,...,0])
        after = float((actual.double()-observed.double()).square().mean())
        accepted = bool(torch.isfinite(actual).all()) and after < before*(1-1e-6)
        event['actual_projection_mse_after']=after
    finally:
        if not accepted:
            for group in groups:
                group['params'][0][slots] = originals[group['name']]
    if not accepted:
        return dict(event,reason='actual_projection_check_rejected')
    for group in groups if proposal['reset_optimizer'] else []:
        param = group['params'][0]
        if param.grad is not None:
            param.grad[slots]=0
        state = model.optimizer.state.get(param,{})
        for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
            if key in state:
                state[key][slots]=0
    before_xyz = originals['xyz']
    tracker.reset_slots(slots,xyz,manager.iteration)
    if len(model.get_xyz) != n or len(tracker) != n:
        raise RuntimeError('Transport changed the Gaussian budget')
    event.update(moved=len(slots),semantic_changed_accepted=event['semantic_changed_proposed'],
        mean_displacement=float((xyz-before_xyz).norm(dim=-1).mean()),
        donor_mass_proxy_sum=float((model.intensity_activation(originals['intensity']).reshape(-1)
                                   * originals['scaling'].exp().prod(-1)).sum()),
        reason='accepted')
    return event


@torch.no_grad()
def transport(manager, grid, projector, observed):
    event, proposal = propose_transport(manager, grid, projector, observed)
    return apply_proposal(manager, grid, projector, observed, event, proposal)
