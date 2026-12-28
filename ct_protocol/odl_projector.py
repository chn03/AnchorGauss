"""Common differentiable projector for 3DGR and SAGA.

The legacy Gaussian call sites pass volumes as B,Y,X,Z. Internally these are
converted to ODL's B,X,Y,Z convention. Output is B,view,H,W; attenuation is
integrated over metres.
Changing voxel resolution NEVER changes the physical box or scanner distances.
"""
import warnings

import numpy as np
import odl
from odl.contrib import torch as odl_torch
import torch.nn as nn

from . import PROTOCOL_ID, angle_arrays, protocol_record
from .geometry import build_odl_geometry


class _Forward(nn.Module):
    def __init__(self, ray_trafo):
        super().__init__()
        self.ray_trafo = ray_trafo
        self.trafo = odl_torch.OperatorModule(ray_trafo)
        self.adjoint = odl_torch.OperatorModule(ray_trafo.adjoint)

    def forward(self, volume):
        volume_xyz = volume.transpose(1, 2).contiguous()
        return self.trafo(volume_xyz).transpose(-1, -2).contiguous()

    def back_projection(self, projections):
        volume_xyz = self.adjoint(projections.transpose(-1, -2).contiguous())
        return volume_xyz.transpose(1, 2).contiguous()


class _Backproject(nn.Module):
    def __init__(self, operator):
        super().__init__()
        self.operator = odl_torch.OperatorModule(operator)

    def forward(self, projections):
        volume_xyz = self.operator(projections.transpose(-1, -2).contiguous())
        return volume_xyz.transpose(1, 2).contiguous()


class ConeBeam3DProjector:
    def __init__(self, image_size, proj_size, num_proj, view_angles=None):
        self.image_size = tuple(image_size)
        self.proj_size = tuple(proj_size)
        self.view_angles = (angle_arrays(num_proj)[0] if view_angles is None
                            else np.asarray(view_angles, dtype=np.float32).reshape(-1))
        if (not self.view_angles.size or not np.isfinite(self.view_angles).all()
                or np.any(self.view_angles < 0) or np.any(self.view_angles >= np.pi)
                or np.any(np.diff(self.view_angles) <= 0)):
            raise ValueError("Explicit projection angles must be sorted and unique in [0, pi)")
        if int(num_proj) != len(self.view_angles):
            raise ValueError("num_proj does not match explicit angles")
        self.num_proj = len(self.view_angles)
        self.protocol = protocol_record()
        space, geometry = build_odl_geometry(self.image_size, self.proj_size, self.view_angles)
        self.geometry = geometry
        ray_trafo = odl.tomo.RayTransform(space, geometry, impl="astra_cuda")
        self.forward_projector = _Forward(ray_trafo)
        try:
            fbp = odl.tomo.fbp_op(ray_trafo, filter_type="Ram-Lak", frequency_scaling=1.0)
            self.fbp = _Backproject(fbp)
        except (NotImplementedError, ValueError) as exc:
            warnings.warn(f"{PROTOCOL_ID}: FBP unavailable; using adjoint: {exc}")
            self.fbp = _Backproject(ray_trafo.adjoint)

    def forward_project(self, volume):
        return self.forward_projector(volume)

    def backward_project(self, projs):
        return self.fbp(projs)
