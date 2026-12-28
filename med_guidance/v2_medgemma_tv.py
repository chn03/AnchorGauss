"""Offline tissue modulation of the exact, already validated v2 T4 prior.

No training hooks change. The existing frozen-volume loss reads these bundles.
Tissue confidence is coarse model evidence, not segmentation ground truth.
"""
import copy
import math

import numpy as np
import torch

from .regional_allocation import volume_digest
from .semantic_regularizer import weighted_tv

VARIANTS = ('medgemma', 'swapped', 'intensity')
DESIGN_VERSION = 1


def validate_edge(source):
    meta = source['metadata']
    if (source['version'] != 1 or meta.get('component_variant') != 'gradient_edge'
            or meta.get('checkpoint_step') != 5000 or meta.get('gaussian_count') != 300000
            or meta.get('projection_loss_normalization') != 'voxel'
            or meta['normalization']['method'] != 'global_affine_min_max_no_clipping'):
        raise ValueError('Need the completed v2 T4 gradient-edge prior at fixed-reference step 5000')
    for key, digest in meta['feature_hashes'].items():
        if volume_digest(source['features'][key]) != digest:
            raise ValueError('Reference feature digest mismatch: ' + key)
    if [volume_digest(w) for w in source['weights']['structure']] != meta['component_weight_sha256']:
        raise ValueError('T4 edge weights changed')
    for value in (meta['normalization']['scale'], meta['data_gradient_norm'], meta['gradient_fraction']):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid saved reference calibration')


def reference_volume(source):
    validate_edge(source)
    norm = source['metadata']['normalization']
    return (source['features']['normalized_reference'] * norm['scale'] + norm['lower']).float()


def tissue_support(source, predicted, variant, guidance):
    from dataclasses import replace
    from .tissue_prior import prepare_tissue_support
    if variant not in VARIANTS:
        raise ValueError('Unknown tissue control')
    mode = dict(medgemma='tissue', swapped='tissue_swapped', intensity='tissue_intensity')[variant]
    return prepare_tissue_support(reference_volume(source), predicted,
                                  replace(guidance, regularization_mode=mode))


def derive_bundle(source, source_sha256, tissue, variant, strength=.25, provenance=None):
    """Keep T4 weights; modulate gently and match its *reference* gradient budget.

    e is the same smoothed-gradient response used by T4 before axis normalization.
    w_new = mean_normalize(w_T4 * exp(a * (soft*(1-e) - bone*e))).
    Unknown tissue has zero residual (global mean/coefficient scaling still applies).
    """
    from scipy import ndimage as ndi
    validate_edge(source)
    if variant not in VARIANTS or not 0 <= strength <= .5:
        raise ValueError('Invalid tissue variant or strength')
    u = source['features']['normalized_reference']
    if (tuple(tissue.shape) != (2, *u.shape) or not torch.isfinite(tissue).all()
            or (tissue < 0).any() or (tissue > 1).any()
            or ((tissue > 0).sum(0) > 1).any()
            or not all(bool((v > 0).any()) for v in tissue)):
        raise ValueError('Need finite, nonoverlapping bone and soft-tissue support')
    smooth = ndi.gaussian_filter(u.numpy(), source['metadata']['gaussian_scales'][1], mode='reflect')
    g = np.linalg.norm(np.stack(np.gradient(smooth), axis=-1), axis=-1)
    fg = source['features']['foreground'].numpy() > .5
    selected = g[fg & (g > 1e-12)]
    scale = max(float(np.quantile(selected, .9)), 1e-12) if selected.size else 1.
    edge = torch.from_numpy(np.ascontiguousarray(1 - np.exp(-(g / scale)**2))).to(u)
    edge *= source['features']['foreground']
    weights = []
    for axis, base in enumerate(source['weights']['structure']):
        def faces(value):
            return (value.narrow(axis, 0, u.shape[axis]-1)
                    + value.narrow(axis, 1, u.shape[axis]-1)) * .5
        e, bone, soft = faces(edge), faces(tissue[0]), faces(tissue[1])
        raw = base * torch.exp(strength * (soft * (1-e) - bone * e))
        weights.append((raw / raw.mean()).detach())
    meta = copy.deepcopy(source['metadata'])
    with torch.enable_grad():
        reference = u.clone().requires_grad_(True)
        gradient, = torch.autograd.grad(weighted_tv(reference, weights), reference)
    norm = float(gradient.double().norm()) / meta['normalization']['scale']
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('Cannot calibrate tissue-TV gradient')
    coefficient = meta['gradient_fraction'] * meta['data_gradient_norm'] / norm
    meta.update(component_variant='medgemma_edge_' + variant,
        component_formula='w_T4 * exp(a * (soft*(1-edge) - bone*edge)); divide by per-axis mean',
        component_weight_sha256=[volume_digest(w) for w in weights],
        semantic_design_version=DESIGN_VERSION, semantic_variant=variant, semantic_strength=strength,
        edge_source_sha256=source_sha256, tissue_support_sha256=volume_digest(tissue),
        tissue_coverage=[float((v > 0).float().mean()) for v in tissue],
        semantic_provenance=copy.deepcopy(provenance or {}))
    calibration = dict(raw_volume_tv_gradient_norm=norm,
        actual_reference_gradient_fraction=coefficient * norm / meta['data_gradient_norm'],
        min_weights=[float(w.min()) for w in weights],
        mean_weights=[float(w.mean()) for w in weights],
        max_weights=[float(w.max()) for w in weights])
    return dict(version=1, metadata=meta, features=source['features'],
        weights={'structure': weights}, coefficients={'structure': coefficient},
        calibration={'structure': calibration})
