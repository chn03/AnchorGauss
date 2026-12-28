"""Regenerate projections from canonical NPZ volumes; never relabel old rays.

Run from the workspace: python -m ct_protocol.prepare_data --backend astra
The scipy backend is a slower CPU reference integrator using the same rays.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from . import PROTOCOL, angle_arrays, ray_vectors, sax_metadata, validate_sax_data

ROOT = Path(__file__).resolve().parents[1]
NATIVE_3DGR_ROOT = ROOT / "3DGR-CT" if (ROOT / "3DGR-CT/train_ct_recon.py").is_file() else ROOT


def project_cpu(image_zyx, angles, shape_hw=None, step_m=0.0005):
    """Midpoint ray integration of a trilinearly interpolated voxel volume."""
    from scipy.ndimage import map_coordinates

    extent = np.asarray(PROTOCOL["geometry"]["volume_size_xyz_m"])
    spacing_xyz = extent / np.asarray(image_zyx.shape[::-1])
    h, w = shape_hw or PROTOCOL["geometry"]["detector_shape_hw"]
    result = np.zeros((len(angles), h, w), dtype=np.float32)
    for i, angle in enumerate(angles):
        source, directions = ray_vectors(float(angle), (h, w))
        directions = directions.reshape(-1, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (-extent / 2 - source) / directions
            t1 = (extent / 2 - source) / directions
        lo = np.maximum(np.min([t0, t1], axis=0).max(axis=-1), 0)
        hi = np.max([t0, t1], axis=0).min(axis=-1)
        hits = np.flatnonzero(hi > lo)
        norm = np.linalg.norm(directions, axis=-1)
        for start in range(0, len(hits), 1024):
            idx = hits[start:start + 1024]
            # Batch by a common sample count while keeping each ray's exact limits.
            count = max(1, int(np.ceil(np.max((hi[idx] - lo[idx]) * norm[idx]) / step_m)))
            t = lo[idx, None] + (hi[idx] - lo[idx])[:, None] * ((np.arange(count) + .5) / count)
            xyz = source + t[..., None] * directions[idx, None]
            coords = (xyz + extent / 2) / spacing_xyz - .5
            samples = map_coordinates(image_zyx, coords[..., ::-1].reshape(-1, 3).T,
                                      order=1, mode="nearest", prefilter=False).reshape(len(idx), count)
            result[i].reshape(-1)[idx] = samples.mean(axis=1) * (hi[idx] - lo[idx]) * norm[idx]
    return result


def project_tigre(image_zyx, angles, meta):
    import tigre
    from tigre.utilities.geometry import Geometry

    geo = Geometry()
    geo.DSO, geo.DSD = meta["DSO"] / 1000, meta["DSD"] / 1000
    geo.nVoxel = np.asarray(meta["nVoxel"])[::-1]
    geo.dVoxel = np.asarray(meta["dVoxel"])[::-1] / 1000
    geo.sVoxel = geo.nVoxel * geo.dVoxel
    geo.nDetector = np.asarray(meta["nDetector"])
    geo.dDetector = np.asarray(meta["dDetector"]) / 1000
    geo.sDetector = geo.nDetector * geo.dDetector
    geo.offOrigin = np.zeros(3)
    geo.offDetector = np.zeros(2)
    geo.rotDetector = np.zeros(3)
    geo.accuracy, geo.mode = 0.5, "cone"
    # TIGRE rows increase +Z; SAX/our public detector rows increase -Z.
    return tigre.Ax(np.ascontiguousarray(image_zyx), geo, angles)[:, ::-1, :].copy()


def project_astra(image_zyx, angles):
    """Exactly the same ODL/ASTRA forward operator as Gaussian training."""
    try:
        import astra
        import odl
    except ImportError as exc:
        raise RuntimeError(
            "The ASTRA data backend is unavailable in interpreter "
            f"{sys.executable!r}. Run generation from the 3dgr environment: "
            "conda run -n 3dgr python -m ct_protocol.verify_gpu, then "
            "conda run -n 3dgr python -m ct_protocol.prepare_data --backend astra."
        ) from exc
    from .geometry import build_odl_geometry

    space, geometry = build_odl_geometry(image_zyx.shape, (512, 512), angles)
    try:
        forward = odl.tomo.RayTransform(space, geometry, impl="astra_cuda")
    except (ImportError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            "ODL did not register the required astra_cuda backend in interpreter "
            f"{sys.executable!r} (ODL={getattr(odl, '__version__', 'unknown')}, "
            f"ASTRA={getattr(astra, '__version__', 'unknown')}). "
            "Do not use the scipy fallback for comparison data. Activate the "
            "3dgr environment and run `python -m ct_protocol.verify_gpu` first."
        ) from exc
    return np.asarray(forward(np.ascontiguousarray(image_zyx.transpose(2, 1, 0)))).transpose(0, 2, 1).copy()


def prepare(scenes, backend="astra", dry_run=False, views=(6, 8, 10)):
    views = sorted(set(views))
    if not views or any(n not in (6, 8, 10) for n in views):
        raise ValueError("views must contain one or more of 6, 8, 10")
    source_dir = NATIVE_3DGR_ROOT / "data/strict_comparison_128x128x128"
    out_dir = ROOT / f"SAX-NeRF/data/{PROTOCOL['id']}"
    print(f"[Source] canonical 3DGR volumes: {source_dir}", flush=True)
    for scene in scenes:
        source = source_dir / f"{scene}.npz"
        with np.load(source) as npz:
            volume = np.asarray(npz["data"], dtype=np.float32)
        if volume.shape != (128, 128, 128) or not np.isfinite(volume).all():
            raise ValueError(f"Invalid canonical volume: {source}")
        lo, hi = float(volume.min()), float(volume.max())
        if hi > lo:
            volume = (volume - lo) / (hi - lo)
        split_angles = {n: angle_arrays(n) for n in views}
        angle_union = np.unique(np.concatenate([
            angles for pair in split_angles.values() for angles in pair
        ]))
        print(
            f"{scene}: {len(angle_union)} unique rays for "
            f"{', '.join(f'{n}/{n}' for n in views)} splits; {backend}",
            flush=True,
        )
        if dry_run:
            continue
        meta = sax_metadata(volume.shape, views[0])
        if backend == "astra":
            projections = project_astra(volume, angle_union)
        elif backend == "tigre":
            projections = project_tigre(volume, angle_union, meta)
        else:
            projections = []
            for i, angle in enumerate(angle_union):
                projections.append(project_cpu(volume, [angle])[0])
                if i % 10 == 0:
                    print(f"  {scene}: projected {i + 1}/{len(angle_union)}", flush=True)
            projections = np.asarray(projections, dtype=np.float32)
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in views:
            train, val = split_angles[n]
            data = sax_metadata(volume.shape, n)
            data.update(image=np.ascontiguousarray(volume.transpose(2, 1, 0)),
                        projection_backend=backend,
                        source_volume_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        train={"angles": train, "projections": projections[np.searchsorted(angle_union, train)]},
                        val={"angles": val, "projections": projections[np.searchsorted(angle_union, val)]})
            validate_sax_data(data)
            output = out_dir / f"{scene}_{n}.pickle"
            tmp = output.with_suffix(".pickle.tmp")
            with tmp.open("wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, output)
            sidecar = {k: v for k, v in data.items() if k not in ("image", "train", "val")}
            sidecar.update(train_angles_deg=np.rad2deg(train).tolist(), val_angles_deg=np.rad2deg(val).tolist())
            output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
            print(f"  saved {output.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", default="abdomen,chest,foot,head,jaw")
    parser.add_argument("--backend", choices=("astra", "tigre", "scipy"), default="astra")
    parser.add_argument("--views", nargs="+", type=int, choices=(6, 8, 10), default=[6, 8, 10],
                        help="View counts to generate; use e.g. --views 8 to repair only an 8-view dataset")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scenes = [s.strip() for s in args.scenes.split(",")]
    if any(s not in {"abdomen", "chest", "foot", "head", "jaw", "pelvis"} for s in scenes):
        parser.error("Unsupported scene name")
    prepare(scenes, args.backend, args.dry_run, views=args.views)


if __name__ == "__main__":
    main()
