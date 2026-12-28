"""Component ablations derived from an unchanged N-suite floating-volume prior.

The existing trainer consumes a frozen face-weight map. All variants use its
``structure`` slot; component_variant in the bundle identifies the actual rule.
No observation, GT volume, PNG, MedGemma inference or renderer is needed here.
"""
import copy

import numpy as np
import torch

from .frozen_volume_regularizer import FEATURE_VERSION, _bounded_response
from .regional_allocation import volume_digest
from .semantic_regularizer import weighted_tv


VARIANTS = ('gradient_edge', 'no_confidence', 'no_direction')
FORMULAS = {
    'gradient_edge': 'w_i=1-0.75*face_i(F*(1-exp(-(g/k)^2))); g=|grad G_1.4*u|; k=foreground q90(g)',
    'no_confidence': 'w_i=1-0.75*face_i(E*n_i^2); E=F*geomean(multiscale edge responses); reliability gates removed',
    'no_direction': 'w_i=1-0.75*face_i(C/3); confidence unchanged; explicit squared-normal factors replaced by 1/3',
}


def validate_source(bundle):
    if bundle.get('version') != FEATURE_VERSION or bundle['metadata'].get('component_variant'):
        raise ValueError('Expected an original N-suite frozen feature bundle')
    features, meta = bundle['features'], bundle['metadata']
    for key, value in features.items():
        if not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError(f'Invalid frozen feature: {key}')
        if volume_digest(value) != meta['feature_hashes'].get(key):
            raise ValueError(f'Frozen feature digest mismatch: {key}')
    u = features['normalized_reference']
    if u.ndim != 3 or min(u.shape) < 5 or not u.is_floating_point():
        raise ValueError('Need a floating-point 3D frozen reconstruction')
    for key in ('foreground', 'structure_confidence'):
        value = features[key]
        if value.shape != u.shape or value.min() < 0 or value.max() > 1:
            raise ValueError(f'Invalid feature range/shape: {key}')
    normal = features['structure_normal']
    if normal.shape != u.shape + (3,) or not torch.allclose(
            normal.square().sum(-1), torch.ones_like(u), atol=2e-5, rtol=2e-5):
        raise ValueError('Frozen boundary normals must be unit vectors')
    if meta['normalization']['method'] != 'global_affine_min_max_no_clipping':
        raise ValueError('Source normalization differs from the N protocol')
    values = [meta['normalization']['scale'], meta['data_gradient_norm'], meta['gradient_fraction']]
    if not np.isfinite(values).all() or min(values) <= 0 or values[-1] > 1:
        raise ValueError('Invalid source gradient calibration')
    if list(meta['gaussian_scales']) != [.7, 1.4, 2.1]:
        raise ValueError('Source multiscale definition differs from the N protocol')


def component_weights(features, variant, scales=(.7, 1.4, 2.1)):
    """Positive, per-axis mean-one weights. No mutation of the shared features."""
    from scipy import ndimage as ndi
    if variant not in VARIANTS:
        raise ValueError(f'Unknown component variant: {variant}')
    u = features['normalized_reference']
    if variant != 'no_direction':
        array = u.detach().cpu().numpy()
        support = features['foreground'].cpu().numpy() > .5
        responses = []
        for sigma in ([scales[1]] if variant == 'gradient_edge' else scales):
            smooth = ndi.gaussian_filter(array, sigma, mode='reflect')
            magnitude = np.linalg.norm(np.stack(np.gradient(smooth), axis=-1), axis=-1)
            if variant == 'gradient_edge':
                selected = magnitude[support & (magnitude > 1e-12)]
                scale = max(float(np.quantile(selected, .9)), 1e-12) if selected.size else 1.
                response = 1 - np.exp(-(magnitude / scale)**2)
            else:
                response = _bounded_response(magnitude, support)
            responses.append(response)
        edge = np.prod(np.stack(responses), axis=0) ** (1 / len(responses))
        evidence = torch.from_numpy(np.ascontiguousarray(edge)).to(u) * features['foreground']
    else:
        evidence = features['structure_confidence']
    weights = []
    for axis in range(3):
        value = evidence
        if variant == 'no_confidence':
            value = value * features['structure_normal'][..., axis].square()
        elif variant == 'no_direction':
            value = value / 3
        faces = (value.narrow(axis, 0, u.shape[axis]-1)
                 + value.narrow(axis, 1, u.shape[axis]-1)) * .5
        raw = 1 - .75 * faces
        weights.append((raw / raw.mean()).detach())
    return weights


def derive_bundle(source, source_sha256, variant):
    """Recalibrate against the SAME saved observed-ray gradient norm as N1/N3."""
    validate_source(source)
    weights = component_weights(source['features'], variant, source['metadata']['gaussian_scales'])
    meta = copy.deepcopy(source['metadata'])
    with torch.enable_grad():
        u = source['features']['normalized_reference'].clone().requires_grad_(True)
        gradient, = torch.autograd.grad(weighted_tv(u, weights), u)
    norm = float(torch.linalg.vector_norm(gradient.double())) / meta['normalization']['scale']
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f'Cannot calibrate {variant} TV gradient')
    coefficient = meta['gradient_fraction'] * meta['data_gradient_norm'] / norm
    calibration = dict(raw_volume_tv_gradient_norm=norm,
        actual_reference_gradient_fraction=coefficient*norm/meta['data_gradient_norm'],
        min_weights=[float(w.min()) for w in weights],
        mean_weights=[float(w.mean()) for w in weights],
        max_weights=[float(w.max()) for w in weights])
    meta.update(component_variant=variant, feature_source_sha256=source_sha256,
        component_formula=FORMULAS[variant],
        component_weight_sha256=[volume_digest(w) for w in weights])
    return dict(version=FEATURE_VERSION, metadata=meta, features=source['features'],
        weights={'structure': weights}, coefficients={'structure': coefficient},
        calibration={'structure': calibration})
