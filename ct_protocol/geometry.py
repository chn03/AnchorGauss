"""ODL geometry matching SAX/TIGRE rays, with all distances in metres."""
import numpy as np

from . import PROTOCOL


def build_odl_geometry(image_size_zyx, proj_size_hw, angles):
    import odl

    g = PROTOCOL["geometry"]
    if list(proj_size_hw) != g["detector_shape_hw"]:
        raise ValueError("unified_ct_v2 requires proj_size=[512, 512]")
    shape_xyz = tuple(int(n) for n in image_size_zyx[::-1])
    extent_xyz = np.asarray(g["volume_size_xyz_m"])
    space = odl.uniform_discr(-extent_xyz / 2, extent_xyz / 2, shape_xyz, dtype="float32")
    # ODL detector is indexed U,V; public projections are indexed H(V),W(U).
    extent_uv = np.asarray(g["detector_size_hw_m"])[::-1]
    detector = odl.uniform_partition(-extent_uv / 2, extent_uv / 2, proj_size_hw[::-1])
    apart = odl.nonuniform_partition(np.asarray(angles, dtype=np.float64))
    geometry = odl.tomo.ConeBeamGeometry(
        apart, detector, src_radius=g["dso_m"], det_radius=g["dsd_m"] - g["dso_m"],
        axis=(0, 0, 1), src_to_det_init=(-1, 0, 0),
        det_axes_init=((0, 1, 0), (0, 0, -1)))
    return space, geometry
