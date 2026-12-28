import torch
from .coordinate_mapper import sample_volume


def normalize_signal(values, quantile, epsilon):
    clean = torch.nan_to_num(values, nan=0., posinf=0., neginf=0.).clamp_min(0)
    positive = clean[clean > 0]
    if not positive.numel():
        return torch.zeros_like(clean)
    scale = torch.quantile(positive.float(), quantile).clamp_min(epsilon)
    return (clean / scale).clamp(0, 1)


@torch.no_grad()
def structural_volume(volume, config):
    gradients = torch.gradient(volume.float(), dim=(0, 1, 2))
    magnitude = torch.sqrt(sum(component.square() for component in gradients))
    return normalize_signal(magnitude, config.normalization_quantile, config.epsilon)


@torch.no_grad()
def evaluate_confidence(tracker, positions, structure, semantic, importance, config, iteration):
    d = tracker.data
    stability = torch.exp(-d['movement_ema'] / config.stability_scale).clamp(0, 1)
    structural = sample_volume(structure, positions) if structure is not None else torch.zeros_like(stability)
    semantic_score = sample_volume(semantic, positions) if semantic is not None else torch.zeros_like(stability)
    importance_score = sample_volume(importance, positions) if importance is not None else torch.zeros_like(stability)
    factor = config.semantic_factor(iteration)
    confidence_semantic = semantic_score if config.semantic_in_confidence else torch.zeros_like(semantic_score)
    priority_semantic = importance_score if config.semantic_in_priority else torch.zeros_like(importance_score)
    raw = (config.temporal_weight * stability + config.structural_confidence_weight * structural
           + config.semantic_confidence_weight * confidence_semantic * factor).clamp(0, 1)
    valid_positions = torch.isfinite(positions).all(-1) & (positions >= 0).all(-1) & (positions <= 1).all(-1)
    raw = torch.where(valid_positions, raw, torch.zeros_like(raw))
    ema = config.confidence_ema_decay * d['confidence_ema'] + (1-config.confidence_ema_decay) * raw
    score = torch.where(d['confidence_initialized'], ema, raw)
    d['confidence_ema'].copy_(score)
    d['confidence_score'].copy_(score)
    d['confidence_initialized'].fill_(True)
    d['temporal_stability'].copy_(stability)
    d['semantic_score'].copy_(semantic_score)
    d['structural_score'].copy_(structural)
    gradients = normalize_signal(d['gradient_ema'], config.normalization_quantile, config.epsilon)
    if not config.temporal_priority_enabled:
        gradients = torch.zeros_like(gradients)
    priority_structural = structural if config.structural_priority_enabled else torch.zeros_like(structural)
    d['allocation_priority'] = gradients + config.semantic_weight * factor * priority_semantic + config.structure_weight * priority_structural
    # Counterfactual scores for diagnostics on the SAME eligible candidates.
    # Keep the original arithmetic above to preserve existing trajectories.
    d['allocation_priority_base'] = gradients + config.structure_weight * priority_structural
    d['allocation_priority_semantic'] = config.semantic_weight * factor * priority_semantic
    low = score < config.recycle_threshold
    d['uncertain_since'] = torch.where(low, torch.where(d['uncertain_since'] < 0, iteration, d['uncertain_since']), -1)
    d['uncertain_windows'] = torch.where(low, d['uncertain_windows'] + 1, 0)
