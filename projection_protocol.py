"""Explicit projection/low-resolution protocols with legacy-safe defaults."""
import warnings
import numpy as np
import torch
import torch.nn.functional as F


def configured_midpoint_angles(num_proj, start_deg=0.0, total_deg=180.0):
    num_proj = int(num_proj)
    total_deg = float(total_deg)
    if num_proj <= 0 or total_deg <= 0:
        raise ValueError('num_proj and total_deg must be positive')
    step = np.deg2rad(total_deg) / num_proj
    start = np.deg2rad(float(start_deg))
    return (start + (np.arange(num_proj, dtype=np.float32) + 0.5) * step).astype(np.float32)


def configured_start_angles(num_proj, start_deg=0.0, total_deg=180.0):
    """Uniform endpoint-exclusive views beginning exactly at ``start_deg``."""
    num_proj = int(num_proj)
    total_deg = float(total_deg)
    if num_proj <= 0 or total_deg <= 0:
        raise ValueError('num_proj and total_deg must be positive')
    step = np.deg2rad(total_deg) / num_proj
    start = np.deg2rad(float(start_deg))
    return (start + np.arange(num_proj, dtype=np.float32) * step).astype(np.float32)


def low_resolution_views(image, grid, mode='interleaved'):
    """Return matched low-resolution volume/grid lists.

    ``interleaved`` exactly preserves the original eight phase lattices.
    ``average_pool`` returns the same anti-aliased volume on eight schedule slots.
    The repeated references preserve the original ``iteration % 8`` training
    schedule while removing phase-dependent targets.
    Both inputs use [B, Z, H, W, C].
    """
    if mode == 'interleaved':
        images, grids = [], []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    images.append(image[:, i::2, j::2, k::2, :])
                    grids.append(grid[:, i::2, j::2, k::2, :])
        return images, grids
    if mode != 'average_pool':
        raise ValueError(f'Unknown low-resolution supervision mode: {mode}')
    spatial = image.shape[1:4]
    if any(size % 2 for size in spatial):
        raise ValueError('average_pool low-resolution supervision requires even spatial dimensions')
    image_low = F.avg_pool3d(image.permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1)
    grid_low = F.avg_pool3d(grid.permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1)
    return [image_low] * 8, [grid_low] * 8


def resolve_initialization_mode(config):
    """Keep old configs coupled; explicit modes isolate FBP initialization."""
    mode = config.get('initialization_downsample_mode', 'follow_supervision')
    if mode == 'follow_supervision':
        mode = config.get('low_reso_supervision_mode', 'interleaved')
    if mode not in ('interleaved', 'average_pool'):
        raise ValueError(f'Unknown initialization_downsample_mode: {mode}')
    return mode


def downsample_initial_volume(volume, mode='interleaved'):
    """Downsample FBP using the independently selected initialization mode."""
    if mode == 'interleaved':
        return volume[:, ::2, ::2, ::2, :]
    if mode == 'average_pool':
        return F.avg_pool3d(volume.permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1)
    raise ValueError(f'Unknown low-resolution supervision mode: {mode}')


def make_conebeam_projector(image_size, proj_size, num_proj, view_angles=None,
                            geometry_mode='legacy', reference_image_size=None):
    """Build the original projector or a low-resolution projector sharing full geometry.

    The legacy path calls the original constructor unchanged. ``full_reference``
    preserves the current low-resolution voxel size/object extent, while source
    distance, detector distance and projection normalization use the full-grid
    reference resolution.
    """
    from ct_geometry_projector import (ConeBeam3DProjector, Initialization_ConeBeam,
                                       Projection_ConeBeam, FBP_ConeBeam)
    if geometry_mode == 'legacy':
        return ConeBeam3DProjector(image_size, proj_size, num_proj, view_angles=view_angles)
    if geometry_mode != 'full_reference':
        raise ValueError(f'Unknown projection geometry mode: {geometry_mode}')
    if reference_image_size is None:
        raise ValueError('reference_image_size is required for full_reference geometry')

    class Projector:
        pass
    projector = Projector()
    projector.image_size = tuple(image_size)
    projector.proj_size = tuple(proj_size)
    projector.view_angles = None if view_angles is None else np.asarray(view_angles, dtype=np.float32)
    projector.num_proj = len(projector.view_angles) if view_angles is not None else int(num_proj)
    projector.start_angle = (float(projector.view_angles[0]) if view_angles is not None
                             else np.pi / float(projector.num_proj * 2.0) * (projector.num_proj - 1.0))
    projector.raw_reso = 0.7
    geo = Initialization_ConeBeam(projector.image_size, projector.num_proj,
                                  projector.start_angle, projector.proj_size,
                                  raw_reso=projector.raw_reso,
                                  view_angles=projector.view_angles)
    reference_reso = 512.0 / float(reference_image_size[1]) * projector.raw_reso
    geo.param['dde'] = 500.0 * reference_reso
    geo.param['dso'] = 1000.0 * reference_reso
    projector.forward_projector = Projection_ConeBeam(geo)
    # Projection_ConeBeam divides ray integrals by this field. Keep its scale
    # identical to the full-resolution projector instead of halving amplitudes.
    projector.forward_projector.reso = reference_reso
    try:
        projector.fbp = FBP_ConeBeam(geo)
    except Exception as exc:
        warnings.warn(f'FBP initialization failed ({exc}); fallback to adjoint backprojection.',
                      RuntimeWarning)
        projector.fbp = None

    def forward_project(volume):
        return projector.forward_projector(volume)

    def backward_project(projs):
        if projector.fbp is not None:
            return projector.fbp(projs)
        return projector.forward_projector.back_projection(projs)

    projector.forward_project = forward_project
    projector.backward_project = backward_project
    return projector
