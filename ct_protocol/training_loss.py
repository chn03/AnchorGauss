"""Training-only normalization for metre-valued CT projections."""

import torch
import torch.nn.functional as F

from . import PROTOCOL, voxel_projection_scale


class ProjectionMSELoss(torch.nn.Module):
    """Compute MSE in the voxel-sum units used by the original 3DGR loss.

    ``unified_ct_v2`` deliberately keeps projector outputs and evaluation data
    as physical line integrals (attenuation times metres).  The original 3DGR
    projector divided its line integral by the voxel spacing before computing
    MSE, so its densification threshold was tuned for voxel-sum units.  This
    class restores those training-only units without changing the projector,
    FBP input, saved projections, or evaluation metrics.
    """

    def __init__(self, image_size_zyx, normalization="voxel"):
        super().__init__()
        if normalization not in ("voxel", "none"):
            raise ValueError(
                "projection_loss_normalization must be 'voxel' or 'none'"
            )
        if (
            len(image_size_zyx) != 3
            or any(int(size) != size or size <= 0 for size in image_size_zyx)
        ):
            raise ValueError(
                "image_size_zyx must contain three positive integer dimensions"
            )

        self.normalization = normalization
        # The legacy 3DGR projector used its X-axis voxel spacing for the
        # forward-projection normalization.  Current comparison volumes are
        # isotropic, and image_size_zyx[2] is the X dimension.
        volume_size_x_m = float(PROTOCOL["geometry"]["volume_size_xyz_m"][0])
        self.voxel_size_m = volume_size_x_m / int(image_size_zyx[2])
        self.projection_scale = (
            voxel_projection_scale(image_size_zyx)
            if normalization == "voxel" else 1.0
        )

    def forward(self, prediction, target):
        return F.mse_loss(
            prediction * self.projection_scale,
            target * self.projection_scale,
        )
