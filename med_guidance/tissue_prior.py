"""Two tissue classes with abstention, not a voxel segmentation or HU classifier.

The VLM labels fixed cells rather than inventing organ names or box coordinates.
Only repeated labels on neighboring sampled axial centers are fused. Unknown,
mixed cells and air have zero tissue feedback; soft tissue is never 1 - bone.
"""
import json
import math

import torch
from PIL import Image, ImageDraw

LABELS = ('bone', 'soft_tissue')
TISSUE_PROTOCOL_VERSION = 5
TISSUE_PROMPT = '''The first {count} images are ordered axial slices of an intermediate sparse-view
{region} CT reconstruction; image {center} is the CENTER slice. The LAST image is a numbered grid
copy of that same center slice. Use the unmarked images to see anatomy; use the last image
only to locate cells. The RGB channels are relative attenuation contrasts, NOT calibrated HU.
Classify the center image into only two tissue classes; do not identify individual organs.
The grid has {grid} rows and {grid} columns. Cell IDs run 0..{last}, row-major, top-left first.
Read the printed ID on the LAST image. Do not enumerate cells starting at 1.
The upper-left cell is 0; cell_id = row * {grid} + column, using zero-based rows/columns.
For each confidently recognized cell use:
- bone: visible osseous structure is the principal tissue feature; a bright streak alone is not bone.
- soft_tissue: predominantly nonosseous tissue (including fat, muscle or visceral tissue), no clear bone.
Use neighboring slices to check continuity. Mixed bone/soft-tissue cells without a clear principal
feature, air, background, severe artifacts or uncertainty must be omitted or labeled unknown.
Never classify all non-bone cells as soft_tissue. These are coarse local labels, not segmentation.
Return ONLY ONE JSON OBJECT with keys index_base and cells. Set index_base to 0.
Each cells entry must have exactly cell_id, label and confidence. For example:
{{"index_base": 0, "cells": [{{"cell_id": 0, "label": "bone", "confidence": 0.8}},
{{"cell_id": 1, "label": "soft_tissue", "confidence": 0.75}}]}}
This is a valid JSON FORMAT example only, not actual labels; do not copy its IDs or classifications.
cell_id must be an integer; confidence a number in [0,1]; each cell occurs at most once.
label must be exactly bone, soft_tissue or unknown. Confidence is confidence in the SELECTED label.
Do not return a list of bone probabilities or entries such as {{"cell_id": 1, "bone": 0.0}}.
Absence of bone does not establish soft tissue: air, artifacts and uncertainty remain unknown.
Return {{"index_base": 0, "cells": []}} if no cell can be classified confidently.'''


def grid_image(image, grid):
    """A separate index key; the original context images remain unmarked."""
    canvas = image.resize((512, 512), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(canvas)
    for index in range(1, grid):
        edge = round(index * 512 / grid)
        draw.line((edge, 0, edge, 511), fill=(120, 180, 180), width=1)
        draw.line((0, edge, 511, edge), fill=(120, 180, 180), width=1)
    for cell in range(grid * grid):
        row, col = divmod(cell, grid)
        x, y = round(col * 512 / grid) + 2, round(row * 512 / grid) + 2
        label = str(cell)
        draw.rectangle((x, y, x + 7 * len(label), y + 12), fill=(0, 0, 0))
        draw.text((x, y), label, fill=(255, 255, 255))
    return canvas


def tissue_prompt(record, config):
    from .scene_context import scene_context, region_name
    count = len(record.get('context_images') or [record['image']])
    case = record['metadata'].get('case_name')
    return scene_context(case) + '\n\n' + TISSUE_PROMPT.format(count=count,
        region=region_name(case),
        center=record['metadata'].get('center_context_position', count // 2) + 1,
        grid=config.tissue_grid_size, last=config.tissue_grid_size ** 2 - 1)


def parse_cells(raw, config):
    from .medgemma_localizer import extract_final_answer
    value = json.loads(extract_final_answer(raw))
    if isinstance(value, list) and any(isinstance(item, dict) and 'bone' in item for item in value):
        raise ValueError('Bone-score-only output cannot establish bone/soft_tissue labels or index base; '
                         'require index_base and explicit cell_id/label/confidence. bone=0 is not soft_tissue')
    if (not isinstance(value, dict) or set(value) not in ({'cells'}, {'index_base', 'cells'})
            or not isinstance(value.get('cells'), list)):
        raise ValueError('Expected a JSON object with cells and explicit label/confidence, not a probability list')
    index_base = value.get('index_base', 0)
    if type(index_base) is not int or index_base not in (0, 1):
        raise ValueError('index_base must be the integer 0 or 1')
    rois, accepted, rejected, seen = [], [], [], set()
    grid = config.tissue_grid_size
    for item in value['cells']:
        if isinstance(item, dict):
            if 'index_base' not in value:
                raise ValueError('Object tissue cells require an explicit index_base to avoid coordinate ambiguity')
            if set(item) != {'cell_id', 'label', 'confidence'}:
                raise ValueError('Tissue cells require explicit cell_id, label and confidence; no bone-score complement')
            cell, label, confidence = item['cell_id'], item['label'], item['confidence']
        elif isinstance(item, list) and len(item) == 3:
            # Preserve the previous zero-based triples contract.
            cell, label, confidence = item
        else:
            raise ValueError('Invalid tissue cell schema')
        if type(cell) is not int:
            raise ValueError('Tissue cell ID must be an integer')
        cell -= index_base  # Conversion is allowed ONLY when explicitly declared.
        if type(cell) is not int or not 0 <= cell < grid * grid or cell in seen:
            raise ValueError('Invalid or duplicate tissue cell ID')
        if not isinstance(label, str) or label not in LABELS + ('unknown',):
            raise ValueError('Invalid tissue label')
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid tissue confidence')
        seen.add(cell)
        row, col = divmod(cell, grid)
        # Deterministic boxes retain compatibility with existing inspection tools.
        # These are grid cells, NOT model-generated anatomical bounding boxes.
        roi = dict(cell_id=cell, structure_name=label, confidence=confidence,
            category='anatomy', importance=1.,
            bbox_2d=[1000*row/grid, 1000*col/grid, 1000*(row+1)/grid, 1000*(col+1)/grid])
        rois.append(roi)
        reasons = []
        if label == 'unknown':
            reasons.append('abstained')
        if confidence < config.roi_min_confidence:
            reasons.append('low_confidence')
        if reasons:
            rejected.append(dict(roi=roi, reasons=reasons))
        else:
            accepted.append(roi)
    return rois, accepted, rejected


def inspect_tissue_output(raw, grid):
    """Describe complete stored output without inferring labels or coordinates."""
    from .medgemma_localizer import extract_final_answer
    try:
        value = json.loads(extract_final_answer(raw))
    except (ValueError, TypeError) as exc:
        return dict(json_valid=False, error=str(exc))
    cells = value if isinstance(value, list) else value.get('cells', []) if isinstance(value, dict) else []
    if not isinstance(cells, list):
        return dict(json_valid=True, envelope=type(value).__name__, error='cells is not a list')
    ids, scores, labels = [], [], []
    for item in cells:
        if isinstance(item, dict):
            cell = item.get('cell_id')
            if item.get('label') is not None:
                labels.append(item['label'])
            score = item.get('bone')
            if type(score) in (int, float) and math.isfinite(score):
                scores.append(score)
        elif isinstance(item, list) and len(item) == 3:
            cell = item[0]
            labels.append(item[1])
        else:
            cell = None
        if type(cell) is int:
            ids.append(cell)
    return dict(json_valid=True, envelope=type(value).__name__, cells=len(cells),
        declared_index_base=value.get('index_base') if isinstance(value, dict) else None,
        id_min=min(ids) if ids else None, id_max=max(ids) if ids else None,
        complete_one_based_ids=len(ids)==grid*grid and set(ids)==set(range(1,grid*grid+1)),
        explicit_label_count=len(labels), bone_score_count=len(scores),
        positive_bone_score_count=sum(score>0 for score in scores),
        bone_score_max=max(scores) if scores else None)


def build_tissue_volume(results, shape, config):
    """Return [class, z, y, x] support (bone first, soft second), no extrapolation."""
    grid = config.tissue_grid_size
    if len(shape) != 3 or min(shape[1:]) < grid:
        raise ValueError('Tissue grid exceeds reconstruction dimensions')
    planes = {}
    for result in results:
        meta = result['metadata']
        if (meta['axis'] != 'axial' or tuple(meta['volume_shape']) != tuple(shape)
                or meta.get('tissue_grid_size') != grid):
            raise ValueError('Tissue grid metadata does not match reconstruction')
        z = meta['slice_index']
        if type(z) is not int or not 0 <= z < shape[0] or z in planes:
            raise ValueError('Invalid or duplicate tissue slice')
        cells = {}
        for roi in result.get('rois', []) if result.get('status') == 'ok' else []:
            cell, label = roi['cell_id'], roi['structure_name']
            if label not in LABELS or type(cell) is not int or not 0 <= cell < grid * grid or cell in cells:
                raise ValueError('Invalid accepted tissue cell')
            confidence = float(roi['confidence'])
            if not math.isfinite(confidence) or not config.roi_min_confidence <= confidence <= 1:
                raise ValueError('Invalid accepted tissue confidence')
            cells[cell] = (LABELS.index(label), confidence)
        planes[z] = cells
    tissue = torch.zeros((2, *shape), dtype=torch.float32)
    centers = sorted(planes)
    for z0, z1 in zip(centers, centers[1:]):
        if z1 - z0 > config.slice_stride:
            continue
        for cell in planes[z0].keys() & planes[z1].keys():
            label0, c0 = planes[z0][cell]
            label1, c1 = planes[z1][cell]
            if label0 != label1:
                continue
            row, col = divmod(cell, grid)
            y0, y1 = row * shape[1] // grid, (row + 1) * shape[1] // grid
            x0, x1 = col * shape[2] // grid, (col + 1) * shape[2] // grid
            view = tissue[label0, z0:z1+1, y0:y1, x0:x1]
            view.copy_(torch.maximum(view, view.new_tensor(min(c0, c1) * config.semantic_peak)))
    # A conflict is an abstention, never assigned by label order.
    tissue[:, (tissue > 0).sum(0) > 1] = 0
    return tissue


@torch.no_grad()
def foreground_mask(reference, config):
    value = reference.detach().float()
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite tissue reference')
    low, high = torch.quantile(value, value.new_tensor(config.normalization_percentiles) / 100)
    relative = (value - low) / (high - low).clamp_min(config.epsilon)
    return relative > config.relative_foreground_threshold


@torch.no_grad()
def prepare_tissue_support(reference, support, config, require_both=True):
    """Apply the same reconstruction-only air gate to all tissue arms."""
    foreground = foreground_mask(reference, config)
    if config.regularization_mode == 'tissue_intensity':
        values = reference[foreground]
        if values.numel() < 2:
            raise ValueError('Empty foreground for intensity tissue proxy')
        # A deliberately simple no-VLM intensity proxy, not HU-based anatomy.
        soft_limit, bone_limit = torch.quantile(values, values.new_tensor([.70, .90]))
        bone = foreground & (reference > bone_limit)
        soft = foreground & (reference <= soft_limit) & ~bone
        tissue = torch.stack((bone, soft)).float() * config.semantic_peak
    else:
        if support is None or tuple(support.shape) != (2, *reference.shape):
            raise ValueError('Tissue regularization requires two matching class maps')
        tissue = support.detach().to(reference).clone()
        if not torch.isfinite(tissue).all() or (tissue < 0).any() or (tissue > 1).any():
            raise ValueError('Invalid tissue confidence map')
        tissue[:, (tissue > 0).sum(0) > 1] = 0
        tissue *= foreground.unsqueeze(0)
        if config.regularization_mode == 'tissue_swapped':
            tissue = tissue.flip(0)
    if require_both and not all(bool((channel > 0).any()) for channel in tissue):
        raise ValueError('Both bone and soft_tissue need nonzero support after consensus and air gating')
    if not (tissue > 0).any():
        raise ValueError('No confirmed tissue support after consensus and air gating')
    return tissue
