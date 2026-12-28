"""Fixed-checkpoint 3D regularization. No images, VLM, segmentation GT or voxel targets.

Feature extraction is CPU-only and performed once per common checkpoint. Training
reads pinned float tensors. Confidence is a heuristic, not an anatomical label.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from .regional_allocation import project_volume, volume_digest
from .semantic_regularizer import weighted_tv


MODES = ('none', 'uniform', 'intensity', 'structure', 'structure_demand')
FEATURE_VERSION = 1


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_fixed_config(config):
    target = int(config.get('fixed_gaussian_count', 0))
    if not target:
        return 0
    if target < 1 or config['num_gaussian'] != target or config['max_gaussians'] != target:
        raise ValueError('Fixed count requires num_gaussian == max_gaussians == fixed_gaussian_count')
    if config.get('do_density_control', True) or config.get('med_guidance', {}).get('enabled', False):
        raise ValueError('Fixed-count regularization forbids density/guidance/relocation operations')
    if config.get('fixed_budget_initialization') != 'full_resolution_fbp':
        raise ValueError('Fixed budget requires explicit full_resolution_fbp initialization')
    available = int(np.prod(config['img_size']))
    if int(float(config['start']) * available) + target > available:
        raise ValueError('Full-resolution FBP lattice cannot supply requested distinct Gaussian centers')
    if float(config.get('tv_weight', 0)) != 0 or int(config.get('early_stop_patience', 0)) != 0:
        raise ValueError('Controlled suite requires baseline TV off and GT early stopping disabled')
    return target


def assert_fixed_count(model, target):
    if not target:
        return
    counts = [len(getattr(model, name)) for name in ('_xyz', '_intensity', '_scaling', '_rotation')]
    if any(n != target for n in counts):
        raise RuntimeError(f'Exact Gaussian budget violated: {counts}; expected {target}')


def normalize_reference(reference):
    reference = np.asarray(reference)
    if reference.ndim != 3 or min(reference.shape) < 5 or reference.dtype.kind != 'f':
        raise ValueError('Features require a floating-point 3D reconstruction, not PNG/integer pixels')
    if not np.isfinite(reference).all():
        raise ValueError('Nonfinite frozen reconstruction')
    lower = float(reference.min())
    scale = float(reference.max()) - lower
    if scale <= np.finfo(np.float32).eps:
        raise ValueError('Constant reconstruction cannot support frozen feature calibration')
    # A single affine transform, no windowing, percentile clipping or slice normalization.
    normalized = ((reference.astype(np.float32) - lower) / scale).astype(np.float32)
    return normalized, dict(method='global_affine_min_max_no_clipping', lower=lower, scale=scale)


def _bounded_response(values, support):
    selected = values[support & (values > 1e-12)]
    if not selected.size:
        return np.zeros_like(values, dtype=np.float32)
    scale = max(float(np.quantile(selected, .9)), 1e-12)
    return np.clip(values / scale, 0, 1).astype(np.float32)


def extract_features(reference, ray_gradient):
    from scipy import ndimage as ndi
    from skimage.feature import structure_tensor
    normalized, normalization = normalize_reference(reference)
    ray_gradient = np.asarray(ray_gradient, dtype=np.float32)
    if ray_gradient.shape != normalized.shape or not np.isfinite(ray_gradient).all():
        raise ValueError('Need finite observed-ray gradient on the same 3D lattice')
    coarse = ndi.gaussian_filter(normalized, .8, mode='reflect')
    foreground = coarse > .025
    labels, count = ndi.label(foreground)
    if count:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= max(8, int(sizes[1:].max() * .0001))
        keep[0] = False
        foreground = keep[labels]
    foreground = ndi.binary_closing(foreground, iterations=1)
    foreground = ndi.binary_fill_holes(foreground)
    foreground = ndi.binary_dilation(foreground, iterations=2)
    if not foreground.any():
        raise ValueError('No conservative foreground found in frozen volume')
    low, high = np.quantile(normalized[foreground], [.25, .75])
    contrast = max(float(high-low), .05)
    bright = 1 / (1 + np.exp(np.clip(-4 * (normalized-float((low+high)/2))/contrast, -40, 40)))

    strengths, coherences, directions = [], [], []
    scales = (.7, 1.4, 2.1)
    for sigma in scales:
        smooth = ndi.gaussian_filter(normalized, sigma, mode='reflect')
        gradient = np.stack(np.gradient(smooth), axis=-1)
        strength = np.linalg.norm(gradient, axis=-1)
        # skimage N-D tensors use array axis order, here z,y,x (not 2D xy order).
        elems = structure_tensor(smooth, sigma=1., mode='reflect', order='rc')
        tensor = np.empty(normalized.shape + (3, 3), dtype=np.float32)
        for values, (a, b) in zip(elems, ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))):
            tensor[..., a, b] = tensor[..., b, a] = values
        flat = tensor.reshape(-1, 3, 3)
        coherence = np.empty(len(flat), dtype=np.float32)
        direction = np.empty((len(flat), 3), dtype=np.float32)
        for start in range(0, len(flat), 65536):
            end = min(start+65536, len(flat))
            # Use the training runtime's LAPACK; avoid loading a second NumPy
            # OpenMP runtime alongside PyTorch on Windows installations.
            eigenvalues, eigenvectors = torch.linalg.eigh(torch.from_numpy(flat[start:end]))
            eigenvalues, eigenvectors = eigenvalues.numpy(), eigenvectors.numpy()
            largest = np.maximum(eigenvalues[:, 2], 0)
            coherence[start:end] = np.clip((largest-eigenvalues[:, 1])/(largest+1e-12), 0, 1)
            direction[start:end] = eigenvectors[:, :, 2]
        strengths.append(_bounded_response(strength, foreground))
        coherences.append(coherence.reshape(normalized.shape))
        directions.append(direction.reshape(normalized.shape+(3,)))
    orientation = directions[1]
    agreement = np.ones_like(normalized)
    for direction in directions:
        agreement *= np.clip(np.abs((direction*orientation).sum(-1)), 0, 1)
    repeated = np.prod(np.stack(strengths), axis=0) ** (1/3)
    coherent = np.mean(coherences, axis=0)
    local_evidence = repeated * coherent
    # All three spatial dimensions contribute; isolated peaks lose confidence.
    neighbor_mean = np.maximum((ndi.uniform_filter(local_evidence, size=3, mode='reflect')*27
                                - local_evidence)/26, 0)
    continuity = np.clip(neighbor_mean/(local_evidence+1e-8), 0, 1)
    confidence = np.clip(foreground*repeated*coherent*agreement*continuity, 0, 1)
    demand = _bounded_response(ndi.gaussian_filter(np.abs(ray_gradient), .8, mode='reflect'), foreground)
    # Kept for interpretation/future allocation. This suite DOES NOT move/delete Gaussians.
    priority = .1 + .9*foreground*confidence*demand
    features = dict(normalized_reference=normalized, foreground=foreground.astype(np.float32),
        brightness=bright.astype(np.float32), structure_confidence=confidence.astype(np.float32),
        structure_normal=orientation.astype(np.float32), demand=demand,
        allocation_priority=priority.astype(np.float32))
    metadata = dict(normalization=normalization, gaussian_scales=list(scales),
        tensor_integration_sigma=1., array_axis_order='z,y,x',
        foreground_threshold=.025, foreground_fraction=float(foreground.mean()),
        brightness_quantiles=[float(low), float(high)],
        mean_structure_confidence=float(confidence[foreground].mean()),
        confidence_above_point_1=float((confidence > .1).mean()),
        structure_is_ground_truth=False, checkpoint_consistency_used=False,
        demand_source='absolute_gradient_of_observed_full_resolution_projection_mse',
        priority_applied_to_gaussians=False)
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k,v in features.items()}, metadata


def make_frozen_weights(features, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown frozen regularization mode: {mode}')
    reference = features['normalized_reference']
    weights = []
    for axis in range(3):
        def face(value):
            return (value.narrow(axis, 0, reference.shape[axis]-1)
                    + value.narrow(axis, 1, reference.shape[axis]-1))*.5
        if mode in ('none', 'uniform'):
            weight = torch.ones_like(reference.diff(dim=axis))
        elif mode == 'intensity':
            # Bright gets weaker TV, dark gets stronger TV; no tissue label is inferred.
            weight = 1 + .5*face(features['foreground']*(1-2*features['brightness']))
        else:
            confidence = features['structure_confidence']
            if mode == 'structure_demand':
                confidence = confidence*features['demand']
            # Protect derivatives across a credible boundary, not tangential texture.
            oriented = confidence*features['structure_normal'][..., axis].square()
            weight = 1 - .75*face(oriented)
        # Every face remains active. Equal mean weights alone is not gradient matching.
        weights.append((weight/weight.mean()).detach())
    return weights


def prepare_bundle(reference, projector, observed, checkpoint_path, checkpoint_step,
                   target_count, gradient_fraction=.1):
    if not 0 < gradient_fraction <= 1:
        raise ValueError('gradient_fraction must be in (0,1]')
    with torch.enable_grad():
        query = reference.detach().float().clone().requires_grad_(True)
        ray_loss = (project_volume(projector, query)-observed.detach()).square().mean()
        derivative, = torch.autograd.grad(ray_loss, query)
    data_norm = float(torch.linalg.vector_norm(derivative.double()))
    if not np.isfinite(data_norm) or data_norm <= 0:
        raise ValueError('Cannot calibrate from zero/nonfinite observed-ray gradient')
    features, metadata = extract_features(reference.detach().cpu().float().numpy(),
                                          derivative.detach().cpu().numpy())
    scale = metadata['normalization']['scale']
    weights, coefficients, calibration = {}, {}, {}
    for mode in MODES[1:]:
        weights[mode] = make_frozen_weights(features, mode)
        with torch.enable_grad():
            normalized = features['normalized_reference'].clone().requires_grad_(True)
            gradient, = torch.autograd.grad(weighted_tv(normalized, weights[mode]), normalized)
        gradient_norm = float(torch.linalg.vector_norm(gradient.double())) / scale
        if not np.isfinite(gradient_norm) or gradient_norm <= 0:
            raise ValueError(f'Cannot calibrate {mode} TV gradient')
        coefficients[mode] = gradient_fraction*data_norm/gradient_norm
        calibration[mode] = dict(raw_volume_tv_gradient_norm=gradient_norm,
            actual_reference_gradient_fraction=coefficients[mode]*gradient_norm/data_norm,
            min_weights=[float(w.min()) for w in weights[mode]],
            mean_weights=[float(w.mean()) for w in weights[mode]],
            max_weights=[float(w.max()) for w in weights[mode]])
    metadata.update(reference_sha256=volume_digest(reference),
        checkpoint_sha256=file_digest(checkpoint_path), checkpoint_step=int(checkpoint_step),
        gaussian_count=int(target_count), data_gradient_norm=data_norm,
        observed_projection_mse=float(ray_loss.detach()), gradient_fraction=gradient_fraction,
        gradient_match_scope='one_common_reference_full_resolution_ray_objective_before_ramp',
        feature_hashes={k:volume_digest(v) for k,v in features.items()})
    return dict(version=FEATURE_VERSION, metadata=metadata, features=features,
                weights=weights, coefficients=coefficients, calibration=calibration)


def save_bundle(path, bundle):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Frozen prior already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(bundle, temporary)
    temporary.replace(path)


class FrozenVolumeRegularizer:
    def __init__(self, path, expected_sha256, checkpoint_sha256, target_count, mode, start_step, ramp=200):
        if mode not in MODES or not expected_sha256 or file_digest(path) != expected_sha256:
            raise ValueError('Frozen feature file changed or invalid regularizer mode')
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        meta = bundle['metadata']
        if (bundle['version'] != FEATURE_VERSION or meta['checkpoint_sha256'] != checkpoint_sha256
                or meta['gaussian_count'] != target_count or meta['checkpoint_step'] != start_step):
            raise ValueError('Frozen features do not match this exact-count common fork')
        self.mode, self.start_step, self.ramp = mode, start_step, ramp
        self.normalization = meta['normalization']
        self.shape = tuple(bundle['features']['normalized_reference'].shape)
        self.weights = bundle['weights'].get(mode)
        self.coefficient = bundle['coefficients'].get(mode, 0.)
        self.device_weights = None
        self.evidence = dict(event='frozen_regularization', mode=mode, prior_sha256=expected_sha256,
            coefficient=self.coefficient, **meta, calibration=bundle['calibration'].get(mode))

    def loss(self, volume, iteration):
        if self.mode == 'none' or iteration < self.start_step:
            return volume.new_zeros(())
        if tuple(volume.shape) != self.shape:
            raise ValueError('Frozen prior and current 3D volume grids differ')
        if self.device_weights is None or self.device_weights[0].device != volume.device:
            self.device_weights = [w.to(volume) for w in self.weights]
        normalized = (volume-self.normalization['lower'])/self.normalization['scale']
        ramp = min(1., (iteration-self.start_step+1)/max(self.ramp, 1))
        return self.coefficient*ramp*weighted_tv(normalized, self.device_weights)
