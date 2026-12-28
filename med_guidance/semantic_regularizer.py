"""Frozen region-conditioned TV. Inputs are reconstruction and measured rays only.

Legacy arms share a coefficient calibrated against UNIFORM TV on the common
reference. Tissue arms additionally match the initial gradient norm of the
structural baseline, isolating spatial allocation from overall strength at
that reference (not a claim of equal gradients throughout training).
No predicted CT target is invented.
"""
import torch
import torch.nn.functional as F
from .regional_allocation import project_volume, shuffled_prior, volume_digest


def differences(volume):
    return [volume.diff(dim=axis) for axis in range(3)]


def weighted_tv(volume, weights=None):
    delta = differences(volume)
    return sum((d.abs() if weights is None else d.abs()*weights[i]).mean()
               for i,d in enumerate(delta))


@torch.no_grad()
def make_weights(reference, support, config):
    reference = reference.detach().float()
    mode = config.regularization_mode
    if mode in ('none', 'uniform'):
        return [torch.ones_like(d) for d in differences(reference)]
    # Fixed reconstructed edges, gently smoothed to reduce isolated speckles.
    padded = F.pad(reference[None,None], (1,1,1,1,1,1), mode='replicate')
    smooth = F.avg_pool3d(padded, 3, stride=1)[0,0]
    tissue = None
    if mode.startswith('tissue'):
        from .tissue_prior import prepare_tissue_support
        tissue = prepare_tissue_support(reference, support, config)
        region = torch.ones_like(reference)
    elif mode == 'structure':
        region = torch.ones_like(reference)
    else:
        if support is None or tuple(support.shape) != tuple(reference.shape):
            raise ValueError('Semantic regularization needs a matching ROI support volume')
        region = support.detach().to(reference).clamp(0,1)
        if not torch.isfinite(region).all() or not (region > 0).any():
            raise ValueError('Semantic regularization cannot use empty/nonfinite support')
        if mode == 'shuffled':
            region = shuffled_prior(region.cpu(), config.regional_bins, config.seed).to(reference)
    weights = []
    for axis, delta in enumerate(differences(smooth)):
        magnitude = delta.abs()
        positive = magnitude[magnitude > 1e-8]
        scale = torch.quantile(positive, .9) if positive.numel() else magnitude.new_tensor(1.)
        edge = magnitude / (magnitude + scale.clamp_min(1e-8))
        edge_region = (region.narrow(axis,0,region.shape[axis]-1)
                     + region.narrow(axis,1,region.shape[axis]-1))*.5
        weight = 1-config.regularization_edge_strength*edge_region*edge
        if tissue is not None and config.tissue_regularization_strength > 0:
            # Keep the global structural base. Tissue is a bounded residual,
            # never a mask that removes protection outside recognized anatomy.
            faces = (tissue.narrow(axis+1,0,reference.shape[axis]-1)
                   + tissue.narrow(axis+1,1,reference.shape[axis]-1))*.5
            bone, soft = faces.unbind(0)
            residual = config.tissue_regularization_strength * (soft*(1-edge) - bone*edge)
            weight = weight * residual.exp()
        weights.append((weight/weight.mean()).detach())
    return weights


def calibrate_coefficient(reference, projector, observed, fraction):
    with torch.enable_grad():
        query = reference.detach().clone().requires_grad_(True)
        data = F.mse_loss(project_volume(projector, query), observed.detach())
        data_gradient, = torch.autograd.grad(data, query)
        tv_gradient, = torch.autograd.grad(weighted_tv(query), query)
    data_norm = float(torch.linalg.vector_norm(data_gradient.double()))
    tv_norm = float(torch.linalg.vector_norm(tv_gradient.double()))
    if not torch.isfinite(torch.tensor([data_norm,tv_norm])).all() or data_norm <= 0 or tv_norm <= 0:
        raise ValueError('Cannot calibrate regularization from zero/nonfinite gradients')
    coefficient = fraction*data_norm/tv_norm
    return coefficient, dict(data_gradient_norm=data_norm, uniform_tv_gradient_norm=tv_norm,
                             requested_gradient_fraction=fraction)


def weighted_gradient_norm(reference, weights):
    with torch.enable_grad():
        query = reference.detach().clone().requires_grad_(True)
        gradient, = torch.autograd.grad(weighted_tv(query, [w.to(query) for w in weights]), query)
    return float(torch.linalg.vector_norm(gradient.double()))


class SemanticRegularizer:
    def __init__(self, config):
        self.config = config
        self.coefficient = None
        self.weights = None
        self.evidence = None
        self._device_weights = None

    def state_dict(self):
        return dict(coefficient=self.coefficient, weights=self.weights, evidence=self.evidence)

    def load_state_dict(self, state):
        if state:
            self.coefficient = state.get('coefficient')
            self.weights = state.get('weights')
            self.evidence = state.get('evidence')
        self._device_weights = None

    def loss(self, volume, reference, support, projector, observed, iteration, logger):
        c = self.config
        if c.regularization_mode == 'none' or iteration < c.regularization_start_iter:
            return volume.new_zeros(())
        if self.coefficient is None:
            if reference is None or tuple(reference.shape) != tuple(volume.shape):
                raise ValueError('Missing common frozen reconstruction for regularization')
            reference = reference.to(volume)
            self.coefficient, calibration = calibrate_coefficient(
                reference, projector, observed, c.regularization_gradient_fraction)
            self.weights = [w.cpu() for w in make_weights(reference, support, c)]
            weighted_norm = weighted_gradient_norm(reference, self.weights)
            base = None
            if c.regularization_mode.startswith('tissue'):
                from dataclasses import replace
                base = make_weights(reference, None, replace(c, regularization_mode='structure'))
                base_norm = weighted_gradient_norm(reference, base)
                if weighted_norm <= 0 or not torch.isfinite(torch.tensor([base_norm,weighted_norm])).all():
                    raise ValueError('Cannot match tissue and structural regularization gradients')
                calibration.update(uniform_calibrated_coefficient=self.coefficient,
                    structure_tv_gradient_norm=base_norm, weighted_tv_gradient_norm=weighted_norm,
                    structure_gradient_matching_factor=base_norm/weighted_norm)
                self.coefficient *= base_norm/weighted_norm
            actual_fraction = self.coefficient*weighted_norm/calibration['data_gradient_norm']
            self.evidence = dict(mode=c.regularization_mode, coefficient=self.coefficient,
                reference_sha256=volume_digest(reference),
                weight_sha256=[volume_digest(w) for w in self.weights],
                mean_weights=[float(w.mean()) for w in self.weights],
                mean_absolute_weight_changes=[float((w-1).abs().mean()) for w in self.weights],
                support_coverage=float((support>0).float().mean()) if support is not None else None,
                min_weights=[float(w.min()) for w in self.weights],
                max_weights=[float(w.max()) for w in self.weights], **calibration)
            self.evidence['actual_reference_gradient_fraction'] = actual_fraction
            if c.regularization_mode.startswith('tissue'):
                from .tissue_prior import prepare_tissue_support
                tissue = prepare_tissue_support(reference, support, c)
                self.evidence.update(tissue_coverage=[float((t>0).float().mean()) for t in tissue],
                    tissue_sha256=[volume_digest(t) for t in tissue],
                    mean_absolute_residual_from_structure=[float((w.to(reference)-b).abs().mean())
                        for w,b in zip(self.weights,base)])
            logger.event(dict(event='regularization_prepared', iteration=iteration, **self.evidence))
        if self._device_weights is None or self._device_weights[0].device != volume.device:
            self._device_weights = [w.to(volume) for w in self.weights]
        ramp = min(1., (iteration-c.regularization_start_iter+1)/max(c.regularization_ramp_iters,1))
        return self.coefficient*ramp*weighted_tv(volume, self._device_weights)
