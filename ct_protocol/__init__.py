"""Shared, versioned CT acquisition protocol (NumPy only)."""
import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST_PATH = Path(__file__).with_name("unified_v2.json")
PROTOCOL = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
PROTOCOL_ID = PROTOCOL["id"]
PROTOCOL_SHA256 = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
SUPPORTED_VIEWS = tuple(sorted(int(key) for key in PROTOCOL["train_angles_deg"]))
VAL_VIEWS_BY_TRAIN = {
    n: len(PROTOCOL["val_angles_deg"][str(n)]) for n in SUPPORTED_VIEWS
}


def voxel_projection_scale(image_size_zyx):
    """Return the metre-to-voxel-sum scale used by legacy 3DGR training."""
    if (
        len(image_size_zyx) != 3
        or any(int(size) != size or size <= 0 for size in image_size_zyx)
    ):
        raise ValueError(
            "image_size_zyx must contain three positive integer dimensions"
        )
    volume_size_x_m = float(PROTOCOL["geometry"]["volume_size_xyz_m"][0])
    voxel_size_x_m = volume_size_x_m / int(image_size_zyx[2])
    return 1.0 / voxel_size_x_m


def val_views_for(train_views):
    key = int(train_views)
    if key not in VAL_VIEWS_BY_TRAIN:
        raise ValueError("unified_ct_v2 supports 6, 8, or 10 training views")
    return VAL_VIEWS_BY_TRAIN[key]


def angle_arrays(train_views, val_views=None, split_seed=2026,
                 start_angle_deg=0.0, total_angle_deg=180.0,
                 random_train_angle=False):
    """Read exact angles, independent of RNG state, scene, and training seed."""
    if (float(start_angle_deg) != 0.0 or float(total_angle_deg) != 180.0
            or bool(random_train_angle) or int(split_seed) != 2026):
        raise ValueError("unified_ct_v2 requires start=0, span=180, uniform training and split_seed=2026")
    key = str(int(train_views))
    if key not in PROTOCOL["train_angles_deg"]:
        raise ValueError("unified_ct_v2 supports 6, 8, or 10 training views")
    expected_val_views = val_views_for(train_views)
    if val_views is None:
        val_views = expected_val_views
    if int(val_views) != expected_val_views:
        raise ValueError(
            f"unified_ct_v2 requires {expected_val_views} fixed test views for "
            f"{int(train_views)} training views; update val_proj_num/--val_nview"
        )
    train = np.deg2rad(PROTOCOL["train_angles_deg"][key]).astype(np.float32)
    val = np.deg2rad(PROTOCOL["val_angles_deg"][key]).astype(np.float32)
    validate_angles(train, val)
    return train, val


def validate_angles(train, val):
    for name, angles in (("train", train), ("val", val)):
        a = np.asarray(angles, dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError(f"Invalid {name} angles")
        if np.any(a < 0) or np.any(a >= np.pi) or np.any(np.diff(a) <= 0):
            raise ValueError(f"{name} angles must be sorted, unique and within [0, pi)")
    if np.isclose(np.asarray(train)[:, None], val, atol=1e-6, rtol=0).any():
        raise ValueError("Training and held-out projection angles overlap")


def protocol_record():
    return {"id": PROTOCOL_ID, "sha256": PROTOCOL_SHA256,
            "geometry": dict(PROTOCOL["geometry"]),
            "projector": dict(PROTOCOL["projector"])}


def sax_metadata(shape_zyx, train_views):
    g = PROTOCOL["geometry"]
    xyz = np.asarray(shape_zyx, dtype=int)[::-1]
    if xyz.shape != (3,) or np.any(xyz <= 0):
        raise ValueError("shape_zyx must contain three positive dimensions")
    return dict(numTrain=int(train_views), numVal=val_views_for(train_views),
                DSO=g["dso_m"] * 1000, DSD=g["dsd_m"] * 1000,
                nDetector=list(g["detector_shape_hw"]),
                dDetector=(np.asarray(g["detector_size_hw_m"]) * 1000 /
                           g["detector_shape_hw"]).tolist(),
                nVoxel=xyz.tolist(),
                dVoxel=(np.asarray(g["volume_size_xyz_m"]) * 1000 / xyz).tolist(),
                offOrigin=[0, 0, 0], offDetector=[0, 0],
                accuracy=0.5, mode="cone", filter=None,
                totalAngle=180.0, startAngle=0.0, randomAngle=False,
                normalize=True, noise=0, convert=False,
                acquisition_protocol=protocol_record())


def validate_sax_data(data, required_backend=None):
    """Reject stale geometry/angle labels instead of silently reinterpreting data."""
    if data.get("acquisition_protocol") != protocol_record():
        raise ValueError("Legacy or mismatched CT pickle. Run from workspace root: "
                         "python -m ct_protocol.prepare_data --backend astra")
    if required_backend is not None and data.get("projection_backend") != required_backend:
        raise ValueError(
            f"unified_ct_v2 comparison requires projection_backend={required_backend!r}, "
            f"got {data.get('projection_backend')!r}. Regenerate with --backend {required_backend}."
        )
    expected = sax_metadata(np.asarray(data["image"]).shape[::-1], data["numTrain"])
    for key in ("DSO", "DSD", "nDetector", "dDetector", "nVoxel", "dVoxel",
                "offOrigin", "offDetector", "mode", "numVal"):
        if isinstance(expected[key], str):
            matches = data[key] == expected[key]
        else:
            matches = np.allclose(data[key], expected[key], rtol=0, atol=1e-7)
        if not matches:
            raise ValueError(f"CT geometry mismatch: {key}")
    train, val = angle_arrays(data["numTrain"], data["numVal"])
    h, w = expected["nDetector"]
    for split, angles in (("train", train), ("val", val)):
        actual = np.asarray(data[split]["angles"])
        if actual.shape != angles.shape or not np.allclose(actual, angles, rtol=0, atol=1e-7):
            raise ValueError(f"CT angle mismatch: {split}")
        if np.shape(data[split]["projections"]) != (len(angles), h, w):
            raise ValueError(f"CT projection shape mismatch: {split}")


def ray_vectors(angle, shape_hw=None):
    """SAX convention: source +X at zero, columns +Y, rows -Z, metres."""
    g = PROTOCOL["geometry"]
    h, w = shape_hw or g["detector_shape_hw"]
    sh, sw = g["detector_size_hw_m"]
    u, v = np.meshgrid((np.arange(w) + .5 - w / 2) * sw / w,
                       (np.arange(h) + .5 - h / 2) * sh / h)
    c, s = np.cos(angle), np.sin(angle)
    source = np.array([g["dso_m"] * c, g["dso_m"] * s, 0.0])
    directions = np.stack([-c - s * u / g["dsd_m"],
                           -s + c * u / g["dsd_m"], -v / g["dsd_m"]], axis=-1)
    return source, directions
