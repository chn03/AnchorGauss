import torch
import torch.nn.functional as F
from .coordinate_mapper import bbox_to_slice


def _box_iou(a, b):
    low, high = torch.maximum(a[:2], b[:2]), torch.minimum(a[2:], b[2:])
    overlap = float((high-low).clamp_min(0).prod())
    union = float((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod()) - overlap
    return overlap / max(union, 1e-8)


def axial_consensus_support(results, shape, config):
    """Coarse ROI support, never a claimed organ mask or organ contour.

    Match same-label instances by overlap on adjacent sampled slices. This
    keeps both kidneys and rejects jumps between different spatial objects.
    Missing/failed sampled slices break tracks. No extrapolation past a track.
    """
    slices = sorted((r for r in results if r['metadata']['axis'] == 'axial'),
                    key=lambda r: r['metadata']['slice_index'])
    tracks, active = [], []
    allowed = {name.casefold().strip() for name in config.semantic_allowed_structures}
    for item in slices:
        meta = item['metadata']
        if tuple(meta['volume_shape']) != tuple(shape):
            raise ValueError('ROI metadata volume shape differs from reconstruction')
        z = int(meta['slice_index'])
        if not 0 <= z < shape[0]:
            raise ValueError('Axial index outside reconstruction')
        observations = []
        for roi in item.get('rois', []) if item.get('status') == 'ok' else []:
            name = roi.get('structure_name', '').strip().casefold()
            if not name or (allowed and name not in allowed):
                continue
            try:
                box = torch.tensor(bbox_to_slice(roi['bbox_2d'], meta), dtype=torch.float32)
            except ValueError:
                continue
            observations.append((name, z, box, float(roi['confidence'])))
        candidates = []
        for ti, track in enumerate(active):
            old = track[-1]
            if not 0 < z-old[1] <= config.slice_stride:
                continue
            for oi, observation in enumerate(observations):
                if old[0] == observation[0]:
                    iou = _box_iou(old[2], observation[2])
                    if iou >= config.semantic_consensus_min_iou:
                        candidates.append((-iou, ti, oi))
        used_tracks, used_observations, next_active = set(), set(), []
        for _, ti, oi in sorted(candidates):
            if ti not in used_tracks and oi not in used_observations:
                active[ti].append(observations[oi])
                next_active.append(active[ti])
                used_tracks.add(ti)
                used_observations.add(oi)
        tracks.extend(track for ti, track in enumerate(active) if ti not in used_tracks)
        next_active.extend([obs] for oi, obs in enumerate(observations) if oi not in used_observations)
        active = next_active
    tracks.extend(active)
    support = torch.zeros(shape, dtype=torch.float32)
    rows, cols = torch.arange(shape[1])+.5, torch.arange(shape[2])+.5
    for track in tracks:
        if len(track) < config.semantic_min_adjacent_support:
            continue
        for a, b in zip(track, track[1:]):
            for z in range(a[1], b[1]+1):
                t = (z-a[1]) / (b[1]-a[1])
                y0,x0,y1,x1 = a[2]*(1-t)+b[2]*t
                # Soft box support; the edge of this box is NOT extracted.
                yr = (5*(1-((rows-(y0+y1)/2)/((y1-y0)/2)).abs())).clamp(0,1)
                xr = (5*(1-((cols-(x0+x1)/2)/((x1-x0)/2)).abs())).clamp(0,1)
                field = yr[:,None]*xr[None,:]*min(a[3],b[3])*config.semantic_peak
                support[z] = torch.maximum(support[z], field)
    return support, support.clone()


def _axial_consensus_boundary(results, shape, config):
    """Fuse only labels repeated on adjacent sampled axial center slices.

    Boxes are linearly connected between observations, then converted to a
    narrow 3D boundary band.  Self-reported medical importance is intentionally
    ignored: the prior says where capacity may be useful, not which organ is
    intrinsically important.
    """
    axial = [item for item in results if item.get('metadata', {}).get('axis') == 'axial']
    sampled = sorted({int(item['metadata']['slice_index']) for item in axial})
    rank = {index: position for position, index in enumerate(sampled)}
    observations = {}
    for result in axial:
        meta = result['metadata']
        if tuple(meta['volume_shape']) != tuple(shape):
            raise ValueError('ROI metadata volume shape differs from current reconstruction')
        if result.get('status') != 'ok':
            continue
        for roi in result.get('rois', []):
            name = roi.get('structure_name', '').strip().casefold()
            if not name:
                continue
            try:
                box = bbox_to_slice(roi['bbox_2d'], meta)
            except ValueError:
                continue
            key = name, int(meta['slice_index'])
            candidate = (torch.tensor(box, dtype=torch.float32), float(roi['confidence']))
            if key not in observations or candidate[1] > observations[key][1]:
                observations[key] = candidate

    volume = torch.zeros(shape, dtype=torch.float32)
    labels = sorted({name for name, _ in observations})
    for name in labels:
        points = sorted((index, *observations[name, index])
                        for label, index in observations if label == name)
        runs, current = [], []
        for point in points:
            if current and rank[point[0]] != rank[current[-1][0]] + 1:
                runs.append(current)
                current = []
            current.append(point)
        if current:
            runs.append(current)
        for run in runs:
            if len(run) < config.semantic_min_adjacent_support:
                continue
            for (z0, box0, confidence0), (z1, box1, confidence1) in zip(run, run[1:]):
                for z in range(z0, z1 + 1):
                    fraction = (z-z0) / max(z1-z0, 1)
                    box = box0 * (1-fraction) + box1 * fraction
                    y0, x0, y1, x1 = box.tolist()
                    yi0, xi0 = max(0, int(y0)), max(0, int(x0))
                    yi1, xi1 = min(shape[1], int(torch.ceil(torch.tensor(y1)))), min(shape[2], int(torch.ceil(torch.tensor(x1))))
                    if yi1 <= yi0 or xi1 <= xi0:
                        continue
                    confidence = confidence0 * (1-fraction) + confidence1 * fraction
                    volume[z, yi0:yi1, xi0:xi1] = torch.maximum(
                        volume[z, yi0:yi1, xi0:xi1], torch.tensor(confidence))

    width = config.semantic_boundary_width
    kernel = 2 * width + 1
    field = volume[None, None]
    dilated = F.max_pool3d(field, kernel, stride=1, padding=width)
    eroded = -F.max_pool3d(-field, kernel, stride=1, padding=width)
    boundary = (dilated - eroded).clamp_min(0)[0, 0] * config.semantic_peak
    boundary = boundary.clamp(0, 1)
    return boundary, boundary.clone()


def build_semantic_volume(results, shape, config):
    """Soft tent ROIs; at most one vote per plane, three-plane mean fusion."""
    if config.semantic_fusion == 'tissue_grid':
        from .tissue_prior import build_tissue_volume
        support = build_tissue_volume(results, shape, config).max(0).values
        return support, support.clone()
    if config.semantic_fusion == 'axial_consensus_support':
        return axial_consensus_support(results, shape, config)
    if config.semantic_fusion == 'axial_consensus_boundary':
        return _axial_consensus_boundary(results, shape, config)
    supports = torch.zeros((3, *shape), dtype=torch.float32)
    importances = torch.zeros_like(supports)
    for result in results:
        if result['status'] != 'ok':
            continue
        meta = result['metadata']
        if tuple(meta['volume_shape']) != tuple(shape):
            raise ValueError("ROI metadata volume shape differs from current reconstruction")
        axis = ('axial', 'coronal', 'sagittal').index(meta['axis'])
        depth = (1 - (torch.arange(shape[axis]) - meta['slice_index']).abs() / config.semantic_plane_radius).clamp(0, 1)
        h, w = meta['original_slice_shape']
        rows, cols = torch.arange(h) + 0.5, torch.arange(w) + 0.5
        for roi in result['rois']:
            try:
                y0, x0, y1, x1 = bbox_to_slice(roi['bbox_2d'], meta)
            except ValueError:
                continue
            y = (1 - ((rows - (y0+y1)/2) / ((y1-y0)/2)).abs()).clamp(0, 1)
            x = (1 - ((cols - (x0+x1)/2) / ((x1-x0)/2)).abs()).clamp(0, 1)
            if config.semantic_fusion == 'plateau_max':
                # Broad anatomical support, with a soft 20% edge. Neither an
                # organ segmentation nor a calibrated uncertainty estimate.
                y, x = (y * 5).clamp_max(1), (x * 5).clamp_max(1)
            plane = y[:, None] * x[None, :]
            if axis == 0:
                field = depth[:, None, None] * plane[None, :, :]
            elif axis == 1:
                field = plane[:, None, :] * depth[None, :, None]
            else:
                field = plane[:, :, None] * depth[None, None, :]
            weighted = field * roi['confidence'] * config.semantic_peak
            supports[axis] = torch.maximum(supports[axis], weighted)
            importances[axis] = torch.maximum(importances[axis], weighted * roi['importance'])
    if config.semantic_fusion == 'plateau_max':
        return supports.max(0).values.clamp(0, 1), importances.max(0).values.clamp(0, 1)
    return supports.mean(0).clamp(0, 1), importances.mean(0).clamp(0, 1)
