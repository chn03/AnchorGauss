"""GPU geometry checks, independent of PyTorch or trained networks."""
import json
from pathlib import Path
import sys

import numpy as np

from . import angle_arrays, protocol_record
from .prepare_data import project_astra, project_cpu


def main():
    import astra
    import odl
    from odl.tomo.backends.astra_cuda import ASTRA_CUDA_AVAILABLE
    from odl.tomo.operators.ray_trafo import RAY_TRAFO_IMPLS

    backend_status = {
        "python": sys.executable,
        "astra_module": astra.__file__,
        "astra_version": getattr(astra, "__version__", "unknown"),
        "astra_use_cuda": bool(astra.astra.use_cuda()),
        "odl_module": odl.__file__,
        "odl_version": getattr(odl, "__version__", "unknown"),
        "odl_astra_cuda_available": bool(ASTRA_CUDA_AVAILABLE),
        "odl_ray_trafo_impls": list(RAY_TRAFO_IMPLS.keys()),
    }
    print(json.dumps(backend_status, indent=2), flush=True)
    if not backend_status["astra_use_cuda"] or "astra_cuda" not in RAY_TRAFO_IMPLS:
        raise RuntimeError(
            "ASTRA imported, but its CUDA build is unavailable to ODL. Check "
            "`conda list -n 3dgr | grep -E 'astra|cuda|cufft|odl'`; the "
            "comparison environment requires the CUDA libastra build."
        )

    angles = angle_arrays(6)[0]
    cube = np.ones((32, 32, 32), np.float32)
    cube_projection = project_astra(cube, angles)
    center = float(cube_projection[0, 256, 256])
    if not np.isclose(center, .128, rtol=.005):
        raise AssertionError(f"Wrong line-integral scale: cube centre={center}, expected .128")

    blob = np.zeros((32, 32, 32), np.float32)
    blob[20:27, 20:27, 18:25] = 1
    gpu = project_astra(blob, angles)
    cpu = project_cpu(blob, angles)
    relative_rmse = float(np.linalg.norm(gpu - cpu) / np.linalg.norm(cpu))
    rows, cols = np.indices(gpu.shape[1:])
    centroids = []
    for i in (0, 3):
        centroids.append([float((gpu[i] * rows).sum() / gpu[i].sum()),
                          float((gpu[i] * cols).sum() / gpu[i].sum())])
    if not (centroids[0][0] < 255.5 and centroids[0][1] > 255.5 and centroids[1][1] < 255.5):
        raise AssertionError(f"Detector orientation mismatch: {centroids}")
    # ASTRA and the reference use different interpolation/ray step discretizations.
    if relative_rmse > .08:
        raise AssertionError(f"Projector/reference discrepancy too large: {relative_rmse}")
    low = project_astra(np.ones((64, 64, 64), np.float32), angles)
    high = project_astra(np.ones((128, 128, 128), np.float32), angles)
    low_high_rel_rmse = float(np.linalg.norm(low - high) / np.linalg.norm(high))
    if low_high_rel_rmse > .025:
        raise AssertionError(f"Changing resolution changes physical projections: {low_high_rel_rmse}")
    record = dict(acquisition_protocol=protocol_record(), cube_center_integral_m=center,
                  asymmetric_phantom_centroids_hw=centroids,
                  astra_vs_cpu_relative_rmse=relative_rmse,
                  low_vs_high_resolution_relative_rmse=low_high_rel_rmse)
    output = Path(__file__).with_name("gpu_validation.json")
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
