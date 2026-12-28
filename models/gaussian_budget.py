"""Utilities for enforcing a hard Gaussian-count budget."""

import torch


def limit_candidates_to_budget(candidate_mask, scores, remaining_slots, growth_per_candidate=1):
    """Keep the highest-score candidates that fit in the remaining budget."""
    if candidate_mask.ndim != 1:
        raise ValueError("candidate_mask must be one-dimensional")
    scores = scores.reshape(-1)
    if scores.numel() != candidate_mask.numel():
        raise ValueError("scores and candidate_mask must have the same length")
    if growth_per_candidate <= 0:
        raise ValueError("growth_per_candidate must be positive")

    allowed = max(0, int(remaining_slots)) // int(growth_per_candidate)
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
    if candidate_indices.numel() <= allowed:
        return candidate_mask
    if allowed == 0:
        return torch.zeros_like(candidate_mask, dtype=torch.bool)

    candidate_scores = scores[candidate_indices]
    chosen_local = torch.topk(
        candidate_scores,
        k=allowed,
        largest=True,
        sorted=False,
    ).indices
    limited_mask = torch.zeros_like(candidate_mask, dtype=torch.bool)
    limited_mask[candidate_indices[chosen_local]] = True
    return limited_mask
