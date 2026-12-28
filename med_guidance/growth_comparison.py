"""Strict-cap progressive 3DGR control, without semantic or priority feedback.

Keep original gradient thresholds, clone/split/prune and stable candidate order.
At the common stage boundary, fill any shortfall with positive mass-preserving
copies, and explicitly log this extra budget operation. This is a strict-budget
variant of the original algorithm, not an unchanged published reproduction.
"""
import torch

from .frozen_volume_regularizer import FrozenVolumeRegularizer, assert_fixed_count
from .full_budget import distribute_copies


CONFIG_KEYS = ('growth_comparison_initialization', 'growth_comparison_full_step',
    'num_gaussian', 'max_gaussians', 'low_reso_stage', 'transition_iters',
    'non_xyz_lr_decay_end', 'max_iter', 'densification_interval', 'densify_from_iter',
    'densify_until_iter', 'max_grad', 'min_intensity', 'sigma_extent',
    'freeze_densify_after_low_res', 'density_operations', 'frozen_gradient_fraction')


def validate_config(config):
    if config.get('growth_comparison_initialization') not in ('low', 'full'):
        raise ValueError('Growth comparison initialization must be low or full')
    if (config.get('fixed_gaussian_count', 0) or not config.get('do_density_control')
            or config.get('med_guidance', {}).get('enabled')
            or config.get('tv_weight', 0) or config.get('early_stop_patience', 0)):
        raise ValueError('Progressive control requires density on, fixed-count/MedGemma/base TV/early stop off')
    if not 0 < config['num_gaussian'] < config['max_gaussians']:
        raise ValueError('Start with a nonzero Gaussian set below the final budget')
    if (config['growth_comparison_full_step'] != config['low_reso_stage']
            or not config['freeze_densify_after_low_res']):
        raise ValueError('Growth must end at the common low-resolution boundary')
    if config.get('density_operations') != dict(clone=True, split=True, prune=True):
        raise ValueError('Keep all three original density operations for this comparison')
    if config.get('export_frozen_volume_prior'):
        raise ValueError('Use the shared external N/D float prior; do not extract separate growing priors')


class GrowthComparison:
    # GaussianModel uses these callbacks only to enforce a cap on candidate
    # selection. No GaussianTracker, GuidanceManager, ranking or VLM is created.
    strict_budget = True

    def __init__(self, model, config, log, resume_payload=None):
        validate_config(config)
        self.model, self.config, self.log = model, config, log
        self.cap = int(config['max_gaussians'])
        self.full_step = int(config['growth_comparison_full_step'])
        self.state = dict(initial_count=int(config['num_gaussian']), observed_steps=0,
            count_sum=0, peak_count=len(model.get_xyz), first_cap_step=None,
            density_events=0, rejected_candidates=0, topup_added=0, exact_checks=0)
        if resume_payload is not None:
            for key in CONFIG_KEYS:
                if config.get(key) != resume_payload['config'].get(key):
                    raise ValueError(f'Growth resume protocol mismatch: {key}')
            state = resume_payload.get('training_state', {}).get('growth_comparison')
            if not state or state['observed_steps'] != resume_payload['iteration']:
                raise ValueError('Missing or inconsistent growth-history checkpoint state')
            self.state = dict(state)
        elif len(model.get_xyz) != config['num_gaussian']:
            raise ValueError('Progressive initialization count mismatch')
        self.check()
        if resume_payload is not None and resume_payload['iteration'] >= self.full_step:
            assert_fixed_count(model, self.cap)
        model.guidance_manager = self

    def check(self):
        count = len(self.model.get_xyz)
        if not 0 < count <= self.cap:
            raise RuntimeError(f'Progressive Gaussian cap violated: {count}/{self.cap}')
        assert_fixed_count(self.model, count)
        self.state['peak_count'] = max(self.state['peak_count'], count)

    def begin_densification(self, grads, threshold):
        self.check()
        self.state['density_events'] += 1

    def filter_densify_candidates(self, mask, cost=1):
        if cost < 1:
            raise ValueError('Density row cost must be positive')
        slots = max(0, (self.cap-len(self.model.get_xyz)) // cost)
        ids = torch.nonzero(mask, as_tuple=False).flatten()
        self.state['rejected_candidates'] += max(0, len(ids)-slots)
        result = torch.zeros_like(mask)
        result[ids[:slots]] = True
        return result

    def on_append(self, xyz):
        self.check()

    def on_prune(self, valid_mask):
        # Split removes parents before inserting their children. Check the cap
        # after append/end, since a temporary empty set is valid in that operation.
        if len(self.model.get_xyz) > self.cap:
            raise RuntimeError('Pruning exceeded the Gaussian cap')

    def end_densification(self):
        self.check()

    @torch.no_grad()
    def top_up(self, step):
        model = self.model
        before = len(model.get_xyz)
        needed = self.cap-before
        if not needed:
            return
        amplitude = model.get_intensity.detach().reshape(-1)
        valid = (torch.isfinite(model.get_xyz).all(1)
            & torch.isfinite(model.get_scaling).all(1) & (model.get_scaling > 0).all(1)
            & torch.isfinite(model._rotation).all(1) & (model._rotation.norm(dim=1) > 0)
            & torch.isfinite(amplitude) & (amplitude > 0))
        floor = torch.finfo(amplitude.dtype).eps
        capacity = torch.where(valid, (amplitude/floor).floor().sub(1).clamp(0, needed), 0).long()
        ids = torch.arange(before, device=amplitude.device)
        copies, missing = distribute_copies(capacity, ids[valid], needed)
        if missing:
            raise RuntimeError(f'Cannot fill {missing} rows with finite positive copies; no parameters changed')
        parent_ids = ids.repeat_interleave(copies)
        affected = copies > 0
        shared = amplitude/(copies.to(amplitude.dtype)+1)
        xyz, scaling = model._xyz[parent_ids].clone(), model._scaling[parent_ids].clone()
        rotation = model._rotation[parent_ids].clone()
        intensity = model.inverse_intensity_activation(shared[parent_ids, None])
        model._intensity[affected] = model.inverse_intensity_activation(shared[affected, None])
        model.densification_postfix(xyz, intensity, scaling, rotation)
        assert_fixed_count(model, self.cap)
        self.state['topup_added'] += needed
        self.log(dict(event='growth_boundary_topup', global_step=step, count_before=before,
            count_after=self.cap, added=needed, min_copy_intensity=float(shared[affected].min()),
            reason='exact_final_budget', operator='same_shape_positive_mass_division'))

    def observe(self, step):
        if step != self.state['observed_steps']+1:
            raise RuntimeError('Growth count checks must cover every completed training step')
        if step == self.full_step:
            self.top_up(step)
        self.check()
        count = len(self.model.get_xyz)
        if step >= self.full_step:
            assert_fixed_count(self.model, self.cap)
            self.state['exact_checks'] += 1
        if count == self.cap and self.state['first_cap_step'] is None:
            self.state['first_cap_step'] = step
        self.state['observed_steps'] = step
        self.state['count_sum'] += count

    def state_dict(self):
        return dict(self.state)

    def evidence(self):
        return dict(event='growth_budget_verified', **self.state, cap=self.cap,
            full_step=self.full_step, initialization=self.config['growth_comparison_initialization'],
            final_count=len(self.model.get_xyz), cap_violations=0,
            mean_count=self.state['count_sum']/max(1, self.state['observed_steps']))


def load_shared_regularizer(config, opts, resume_payload, start_step):
    """Same external frozen prior as D1; NOT the growing arm's own checkpoint.

Reference-gradient calibration/normalization are intentionally held identical,
so the actual gradient ratio on a different growing reconstruction may differ.
"""
    if resume_payload is None:
        if opts.frozen_volume_prior or config['frozen_regularization_mode'] != 'none':
            raise ValueError('Warmup cannot use a TV prior')
        return None
    if (start_step != config['growth_comparison_full_step'] or opts.fork_step != start_step
            or not opts.resume_sha256 or not opts.frozen_volume_prior):
        raise ValueError('Growth branches require a verified boundary checkpoint and shared prior')
    reg = FrozenVolumeRegularizer(opts.frozen_volume_prior, opts.frozen_volume_prior_sha256,
        config['shared_prior_checkpoint_sha256'], config['max_gaussians'],
        config['frozen_regularization_mode'], start_step, config['frozen_regularization_ramp'])
    reg.evidence.update(training_fork_sha256=opts.resume_sha256,
        prior_scope='external_common_fixed_backbone_reference',
        prior_reference_checkpoint_sha256=config['shared_prior_checkpoint_sha256'])
    return reg
