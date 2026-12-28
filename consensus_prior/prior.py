"""Observed-ray SART-TV initialization and two-prox consensus for Gaussian CT."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


class LockedExternalAwTV:
    """Apply the exact saved R arrays/coefficient, with the deployed AwTV loss."""
    def __init__(self, path, binding, log):
        from comparison import file_digest
        from med_guidance.regional_allocation import volume_digest
        if file_digest(path) != binding['artifact_sha256']:
            raise ValueError('Shared R artifact changed')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        self.evidence = payload['binding']
        expected = {k: v for k, v in binding.items() if k != 'artifact_sha256'}
        if self.evidence != expected:
            raise ValueError('Shared R binding differs from prepared inputs')
        self.settings = self.evidence['settings']
        if self.settings != dict(method='awtv', reference='external', update_interval=0,
                                 eta=.03, parameter=.03, coefficient='matched'):
            raise ValueError('Only the frozen external AwTV eta=.03/delta=.03 recipe is supported')
        reference, self.weights = payload['reference'], payload['weights']
        if (len(self.weights) != 3 or reference.ndim != 3 or not torch.isfinite(reference).all()
                or any(w.shape != reference.shape or not torch.isfinite(w).all()
                       or (w < 0).any() or (w > 1).any() for w in self.weights)
                or volume_digest(reference) != binding['reference_sha256']
                or [volume_digest(w) for w in self.weights] != binding['initial_weight_sha256']):
            raise ValueError('Shared R reference/weights differ from their numeric hashes')
        self.coefficient = binding['coefficient']
        self.normalization = binding['normalization']
        if (not 0 < self.coefficient < float('inf')
                or not 0 < self.normalization['scale'] < float('inf')):
            raise ValueError('Invalid locked lambda/normalization')
        self.shape, self.updates, self.log = tuple(reference.shape), 0, log

    def loss(self, volume, iteration):
        if iteration < 5000:
            return volume.new_zeros(())
        from tools.run_v2_full_parallel import ComparisonTV
        # No constructor/calibration or weight refresh runs inside either arm.
        return ComparisonTV.loss(self, volume, iteration)


def _adjoint(projector, rays):
    module = projector.forward_projector
    if hasattr(module, "module"):  # DataParallel in the existing trainer
        module = module.module
    return module.back_projection(rays)


def _grad(x):
    return (x.diff(dim=-3), x.diff(dim=-2), x.diff(dim=-1))


def _div(p):
    result = torch.zeros_like(p[0][..., :1, :, :]).expand(
        *p[0].shape[:-3], p[0].shape[-3] + 1, p[0].shape[-2], p[0].shape[-1]
    ).clone()
    for axis, component in enumerate(p):
        dim = axis - 3
        begin = [slice(None)] * result.ndim
        end = [slice(None)] * result.ndim
        begin[dim] = slice(0, -1)
        end[dim] = slice(1, None)
        result[tuple(begin)] += component
        result[tuple(end)] -= component
    return result


@torch.no_grad()
def tv_prox(volume, strength, steps, weights=None):
    """Anisotropic 3D TV proximal using projected dual ascent."""
    if strength <= 0 or steps <= 0:
        return volume.clone()
    p = [torch.zeros_like(d) for d in _grad(volume)]
    bounds = [torch.ones_like(d) for d in p] if weights is None else weights
    for _ in range(steps):
        current = volume + strength * _div(p)
        derivatives = _grad(current)
        p = [torch.maximum(torch.minimum(q + d * (0.15 / strength), b), -b)
             for q, d, b in zip(p, derivatives, bounds)]
    return volume + strength * _div(p)


@torch.no_grad()
def sart_tv(projector, observed, initial, *, sweeps, relaxation,
            tv_strength, tv_steps, clamp_min=0.0, clamp_max=1.0):
    """Per-view normalized SART followed by a 3D TV proximal each sweep.

    Volumes use [B,Y,X,Z] and projections use [B,view,H,W], exactly as the
    unified_ct_v2 training projector. No held-out views or voxel GT are used.
    """
    if initial.ndim != 4 or observed.ndim != 4 or initial.shape[0] != observed.shape[0]:
        raise ValueError("Expected matching batched 3D volumes and projections")
    if not 0 < relaxation <= 1 or sweeps < 1 or tv_steps < 0 or tv_strength < 0:
        raise ValueError("Invalid SART-TV settings")
    if not torch.isfinite(initial).all() or not torch.isfinite(observed).all():
        raise ValueError("SART-TV inputs must be finite")
    x = initial.detach().float().clone().clamp(clamp_min, clamp_max)
    row = projector.forward_project(torch.ones_like(x)).detach()
    row_floor = max(float(row.abs().amax()) * 1e-6, 1e-12)
    for _ in range(sweeps):
        for view in range(observed.shape[1]):
            pred = projector.forward_project(x)
            residual = torch.zeros_like(observed)
            residual[:, view] = torch.where(
                row[:, view] > row_floor,
                (observed[:, view] - pred[:, view]) / row[:, view].clamp_min(row_floor),
                0.0,
            )
            selector = torch.zeros_like(observed)
            selector[:, view] = (row[:, view] > row_floor).to(observed.dtype)
            column = _adjoint(projector, selector)
            update = _adjoint(projector, residual)
            column_floor = max(float(column.abs().amax()) * 1e-6, 1e-12)
            x = (x + relaxation * torch.where(
                column > column_floor, update / column.clamp_min(column_floor), 0.0
            )).clamp(clamp_min, clamp_max)
        x = tv_prox(x, tv_strength, tv_steps).clamp(clamp_min, clamp_max)
        if not torch.isfinite(x).all():
            raise RuntimeError("SART-TV produced a nonfinite volume")
    return x


@torch.no_grad()
def edge_weights(reference, edge_scale, minimum):
    """Frozen weights computed from this treatment's initializer, never voxel GT."""
    if edge_scale <= 0 or not 0 < minimum <= 1:
        raise ValueError("Invalid edge weight settings")
    smooth = F.avg_pool3d(F.pad(reference[:, None], (1, 1, 1, 1, 1, 1),
                                mode="replicate"), 3, stride=1)[:, 0]
    return [minimum + (1 - minimum) * torch.exp(-d.abs() / edge_scale)
            for d in _grad(smooth)]


@dataclass(frozen=True)
class ConsensusSettings:
    strength: float = 0.01
    weight: float = 0.05
    steps: int = 12
    interval: int = 10
    edge_scale: float = 0.04
    edge_minimum: float = 0.2
    tv_fraction: float = 0.5

    @classmethod
    def from_dict(cls, data):
        settings = cls(**data)
        if (settings.strength <= 0 or settings.weight < 0 or settings.steps < 1
                or settings.interval < 1 or settings.edge_scale <= 0
                or not 0 < settings.edge_minimum <= 1
                or not 0 <= settings.tv_fraction <= 1):
            raise ValueError("Invalid consensus settings")
        return settings


class DualRegularizationConsensus:
    """TV and frozen-edge-TV proximal branches share one detached target.

    At each refresh z = a prox_TV(x) + (1-a) prox_edgeTV(x). Gaussian
    parameters receive weight * mean((x-z)^2); z itself has no gradient.
    """

    def __init__(self, initial_full, initial_low_phases, settings):
        self.settings = settings
        self.shapes = {"full": tuple(initial_full.shape)}
        self.weights = {"full": edge_weights(initial_full.detach(), settings.edge_scale,
                                               settings.edge_minimum)}
        for phase, initial_low in enumerate(initial_low_phases):
            key = f"low_{phase}"
            self.shapes[key] = tuple(initial_low.shape)
            self.weights[key] = edge_weights(initial_low.detach(), settings.edge_scale,
                                             settings.edge_minimum)
        self.cache = {}
        self.last_refresh = {}

    def state_dict(self):
        return dict(version=2, targets={key: value.detach().cpu() for key, value in self.cache.items()},
                    last_refresh=dict(self.last_refresh))

    def load_state_dict(self, state):
        if state is None or state.get('version') != 2:
            raise ValueError("Consensus checkpoint is missing versioned cached targets")
        if set(state['targets']) != set(state['last_refresh']):
            raise ValueError("Consensus checkpoint refresh clocks do not match targets")
        for key, value in state['targets'].items():
            if key not in self.shapes or tuple(value.shape) != self.shapes[key]:
                raise ValueError("Consensus checkpoint target shape mismatch")
            self.cache[key] = value.to(self.weights[key][0].device)
        self.last_refresh = dict(state['last_refresh'])

    def loss(self, volume, step, resolution):
        if isinstance(resolution, int):
            resolution = f"low_{resolution}"
        if resolution not in self.weights or volume.ndim != 4:
            raise ValueError("Consensus expects [B,Z,Y,X] on a known lattice")
        if tuple(volume.shape) != self.shapes[resolution]:
            raise ValueError("Consensus prior and Gaussian volume shapes differ")
        if resolution not in self.cache or step-self.last_refresh[resolution] >= self.settings.interval:
            with torch.no_grad():
                source = volume.detach().float()
                plain = tv_prox(source, self.settings.strength,
                                self.settings.steps)
                weighted = tv_prox(source, self.settings.strength,
                                   self.settings.steps, self.weights[resolution])
                a = self.settings.tv_fraction
                self.cache[resolution] = (a * plain + (1 - a) * weighted).detach()
                self.last_refresh[resolution] = int(step)
        return self.settings.weight * F.mse_loss(volume, self.cache[resolution])
