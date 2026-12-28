"""Conservative in-place slot replacement; no change to Gaussian count or parameter objects."""
import math
import torch
from .coordinate_mapper import sample_volume, voxel_to_normalized


class GaussianReallocator:
    def __init__(self, config):
        self.config = config
        self.generator = torch.Generator(device='cpu').manual_seed(config.seed)

    def due(self, iteration):
        c = self.config
        return (c.recycle_enabled and c.confidence_enabled and c.phase >= 10
                and c.recycle_start_iter <= iteration < c.recycle_stop_iter
                and (iteration - c.recycle_start_iter) % c.recycle_interval == 0)

    @torch.no_grad()
    def select_slots(self, tracker, iteration):
        c, d = self.config, tracker.data
        eligible = (d['confidence_initialized'] & (d['confidence_score'] < c.recycle_threshold)
                    & (d['allocation_priority'] < c.recycle_priority_threshold)
                    & ((iteration - d['birth_iteration']) >= max(c.recycle_min_age, c.probation_iters))
                    & (d['uncertain_since'] >= 0)
                    & ((iteration - d['uncertain_since']) >= c.uncertain_patience)
                    & (d['uncertain_windows'] >= 2)
                    & ((d['last_recycle_iteration'] < 0) | ((iteration - d['last_recycle_iteration']) >= c.recycle_cooldown))
                    & (d['recycle_count'] < c.max_recycle_count))
        ids = eligible.nonzero(as_tuple=True)[0]
        candidate_count = len(ids)
        budget = math.floor(len(tracker) * c.recycle_ratio * c.semantic_factor(iteration))
        if len(ids):
            # Confidence first; priority only breaks ties among otherwise low-utility rows.
            rank = torch.argsort(d['confidence_score'][ids] + c.epsilon * d['allocation_priority'][ids], stable=True)
            ids = ids[rank[:budget]]
        return ids, candidate_count

    def sample_targets(self, count, shape, structure=None, semantic=None):
        c = self.config
        if c.recycle_mode == 'random':
            return torch.rand((count, 3), generator=self.generator)
        if structure is None:
            return None
        weights = structure.detach().cpu().float().clone()
        weights[weights < c.target_min_structure] = 0
        if c.recycle_mode in ('semantic', 'semantic_structural'):
            if semantic is None:
                return None
            semantics = semantic.detach().cpu().float().clone()
            semantics[semantics < c.target_min_semantic] = 0
            # B5 retains a structural evidence floor; B6 also weights by its strength.
            weights = semantics * (weights > 0) if c.recycle_mode == 'semantic' else semantics * weights
            return self._sample_weighted(count, shape, weights, structure, semantics)
        return self._sample_weighted(count, shape, weights, structure)

    def _sample_weighted(self, count, shape, weights, structure, semantic=None):
        c = self.config
        weights = torch.nan_to_num(weights, nan=0., posinf=0., neginf=0.).clamp_min(0)
        if float(weights.sum()) <= c.epsilon:
            return None
        flat = torch.multinomial(weights.reshape(-1), count, replacement=True, generator=self.generator)
        _, height, width = shape
        voxels = torch.stack((flat // (height*width), (flat // width) % height, flat % width), -1).float()
        jitter = (torch.rand((count, 3), generator=self.generator) * 2 - 1) * c.target_jitter_voxels
        jittered = torch.minimum((voxels+jitter).clamp_min(0), torch.tensor(shape).float()-1)
        targets = voxel_to_normalized(jittered, shape)
        valid = sample_volume(structure.cpu(), targets) >= c.target_min_structure
        if semantic is not None:
            valid &= sample_volume(semantic.cpu(), targets) >= c.target_min_semantic
        targets[~valid] = voxel_to_normalized(voxels[~valid], shape)
        return targets

    @torch.no_grad()
    def recycle(self, model, tracker, iteration, volume, structure=None, semantic=None):
        slots, candidate_count = self.select_slots(tracker, iteration)
        event = dict(event='recycle', iteration=iteration, mode=self.config.recycle_mode,
                     recycle_candidates=candidate_count, actual_recycled_count=0,
                     gaussian_count_before=len(model.get_xyz), gaussian_count_after_recycle=len(model.get_xyz))
        if not len(slots):
            return event
        targets = self.sample_targets(len(slots), volume.shape, structure, semantic)
        if targets is None or not len(targets):
            event['reason'] = 'no_supported_target'
            return event
        targets = targets.to(model.get_xyz)
        slots = slots[:len(targets)]
        c = self.config
        intensity = (sample_volume(volume, targets) * c.recycle_intensity_factor + c.recycle_intensity_floor)
        intensity = intensity.clamp(c.recycle_intensity_floor, 1-max(c.epsilon, torch.finfo(targets.dtype).eps)).unsqueeze(1)
        scales = torch.full_like(targets, c.recycle_scale)
        rotations = torch.zeros((len(slots), 4), device=targets.device, dtype=targets.dtype)
        rotations[:, 0] = 1
        replacements = dict(xyz=targets, intensity=model.inverse_intensity_activation(intensity),
                            scaling=model.scaling_inverse_activation(scales), rotation=rotations)
        if not all(torch.isfinite(value).all() for value in replacements.values()):
            raise ValueError('Nonfinite recycle initialization; slots unchanged')
        event['old_ids'] = tracker.data['gaussian_id'][slots].cpu().tolist()
        event['before_zyx'] = model.get_xyz[slots].detach().cpu().tolist()
        for group in model.optimizer.param_groups:
            name, param = group['name'], group['params'][0]
            param[slots] = replacements[name]
            if param.grad is not None:
                param.grad[slots] = 0
            state = model.optimizer.state.get(param, {})
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                if key in state:
                    state[key][slots] = 0
        tracker.reset_slots(slots, targets, iteration)
        event.update(actual_recycled_count=len(slots), new_ids=tracker.data['gaussian_id'][slots].cpu().tolist(),
                     after_zyx=targets.cpu().tolist())
        assert len(model.get_xyz) == event['gaussian_count_before']
        return event

    def state_dict(self):
        return dict(generator_state=self.generator.get_state())

    def load_state_dict(self, state):
        self.generator.set_state(state['generator_state'].cpu())
