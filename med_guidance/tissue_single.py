"""One wide grayscale crop per query, with code-owned positions across slices."""
import json

from PIL import Image, ImageDraw

from .tissue_patches import describe_cells, select_cells
from .tissue_prior import parse_cells

SINGLE_PATCH_PROTOCOL_VERSION = 2
GROUP_SIZE = 3

SINGLE_PROMPT = '''This is ONE grayscale local crop from an intermediate sparse-view CT
reconstruction of the {region} region. Classify ONLY the tissue INSIDE the white rectangle
with black edging. The rectangle is an annotation, not a tissue boundary. The surroundings
provide context. This is a single wide relative display range, not calibrated HU.
Use bone only for clearly recognizable osseous structure that is the principal tissue
feature inside the target. Use soft_tissue for clearly nonosseous tissue, including fat,
muscle or visceral tissue. Use unknown for mixed or unclear tissue, air, background or
reconstruction artifacts. A bright spot alone does not establish bone. Do not diagnose disease.
Return ONLY one JSON object with exactly label and confidence. Label must be bone,
soft_tissue or unknown; confidence must be a number in [0,1]. Do not return indices,
coordinates, lists or explanations. Abstention format: {{"label":"unknown","confidence":0.0}}.'''


def plan_records(records, config):
    """Share anchor-selected cells within consecutive groups of at most three.

    This aligns *positions*, not anatomy or predictions. Each slice is classified
    independently. Insufficient foreground is omitted, never relabeled as soft.
    Planning happens after diagnostic subset selection, identically for preview
    and inference. Full-volume sampling uses the same grouping rule.
    """
    records = list(records)
    ordered = sorted(records, key=lambda r:r['metadata']['slice_index'])
    seen, groups = set(), []
    for record in ordered:
        meta = record['metadata']
        z = meta['slice_index']
        if type(z) is not int or z in seen or meta['axis'] != 'axial':
            raise ValueError('Single patch planning requires unique integer axial centers')
        if tuple(meta['original_slice_shape']) != (record['image'].height,record['image'].width):
            raise ValueError('Single patch planning requires native slice pixels')
        if ordered and any(meta[k] != ordered[0]['metadata'][k]
                           for k in ('case_name','volume_shape','original_slice_shape')):
            raise ValueError('Shared patch candidates require one matching volume geometry')
        seen.add(z)
        if (not groups or len(groups[-1]) == GROUP_SIZE
                or z - groups[-1][-1]['metadata']['slice_index'] > config.slice_stride):
            groups.append([])
        groups[-1].append(record)
    planned = {}
    for group in groups:
        anchor = group[len(group)//2]
        if config.tissue_patch_selection == 'kernel_demand':
            import numpy as np
            vectors = [r['metadata'].get('allocation_cell_scores') for r in group]
            if any(v is None for v in vectors):
                raise ValueError('Kernel-demand planning requires observed-projection candidate scores')
            scores = np.asarray(vectors, dtype=np.float64)
            if scores.shape != (len(group), config.tissue_grid_size**2) or not np.isfinite(scores).all() or (scores<0).any():
                raise ValueError('Invalid physical cell scores')
            score = scores.sum(0)
            cells = [dict(c, query_stratum='kernel_demand', query_demand=float(score[c['cell_id']]))
                     for c in describe_cells(anchor,config)
                     if c['foreground_fraction'] >= config.tissue_patch_min_foreground and score[c['cell_id']]>0]
            cells = sorted(cells, key=lambda c:(-c['query_demand'],c['cell_id']))[:config.tissue_patch_max_cells]
        else:
            cells = select_cells(anchor,config)
        plan = dict(policy='center_anchor_groups_of_three',
            centers=[r['metadata']['slice_index'] for r in group],
            anchor_center=anchor['metadata']['slice_index'],cell_ids=[c['cell_id'] for c in cells])
        for record in group:
            local = {c['cell_id']:c for c in describe_cells(record,config)}
            targets = [dict(local[c['cell_id']],query_stratum=c['query_stratum'],
                            query_eligible=local[c['cell_id']]['foreground_fraction'] >= config.tissue_patch_min_foreground)
                       for c in cells]
            meta = dict(record['metadata'],tissue_query_mode='single_patch',
                single_patch_protocol_version=SINGLE_PATCH_PROTOCOL_VERSION,
                shared_candidate_group=plan,
                planned_cell_ids=plan['cell_ids'],
                unqueried_cells=[dict(cell_id=c['cell_id'],reason='insufficient_foreground',
                                     foreground_fraction=c['foreground_fraction'])
                                for c in targets if not c['query_eligible']])
            planned[meta['slice_index']] = dict(record,metadata=meta,single_patch_cells=targets)
    return [planned[r['metadata']['slice_index']] for r in records]


def single_image(image, cell, grid):
    """Wide channel only; one-cell context margin, aspect-preserving display."""
    y0,x0,y1,x1 = cell['bounds_yx']
    my,mx = max(1,image.height//grid),max(1,image.width//grid)
    cy0,cx0 = max(0,y0-my),max(0,x0-mx)
    cy1,cx1 = min(image.height,y1+my),min(image.width,x1+mx)
    crop = image.getchannel(0).crop((cx0,cy0,cx1,cy1)).convert('RGB')
    size = 384
    scale = size/max(crop.size)
    w,h = round(crop.width*scale),round(crop.height*scale)
    left,top = (size-w)//2,(size-h)//2
    canvas = Image.new('RGB',(size,size),'black')
    canvas.paste(crop.resize((w,h),Image.Resampling.BILINEAR),(left,top))
    a,b,c,d = ((x0-cx0)*w/crop.width+left,(y0-cy0)*h/crop.height+top,
               (x1-cx0)*w/crop.width+left,(y1-cy0)*h/crop.height+top)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((a-2,b-2,c+2,d+2),outline='black',width=4)
    draw.rectangle((a,b,c,d),outline='white',width=2)
    transform = dict(channel='wide',crop_box_yx=[cy0,cx0,cy1,cx1],
        resized_shape=[h,w],padding=[top,left,size-h-top,size-w-left],
        target_box_input_yx=[b,a,d,c],native_target_bounds_yx=[y0,x0,y1,x1],
        model_input_shape=[size,size])
    return canvas,transform


def prepare_single_queries(record, config):
    if 'single_patch_cells' not in record:
        raise ValueError('Plan shared slice candidates before preparing single patch queries')
    queries = []
    source = record['metadata']
    for cell in record['single_patch_cells']:
        if not cell['query_eligible']:
            continue
        display_image = record['image']
        if config.single_patch_display == 'full_range':
            if 'single_patch_display_image' not in record:
                raise ValueError('Full-range display requires pixels from the original float reconstruction')
            display_image = record['single_patch_display_image']
        image,transform = single_image(display_image,cell,config.tissue_grid_size)
        transform['display'] = config.single_patch_display
        if config.single_patch_display == 'full_range':
            transform['normalization'] = source['single_patch_display_normalization']
        import numpy as np
        y0,x0,y1,x1 = cell['bounds_yx']
        target = np.asarray(display_image)[y0:y1,x0:x1,0]
        transform['target_full_scale_fraction_all_pixels'] = float((target==255).mean())
        meta = dict(source,source_context_indices=list(source.get('context_indices',[])),
            source_context_image_files=list(source.get('context_image_files',[])),
            source_center_context_position=source.get('center_context_position'),
            context_indices=[source['slice_index']],context_image_files=[],
            center_context_position=0,single_patch_input=transform)
        queries.append(dict(image=image,context_images=[image],metadata=meta,
                            patch_cells=[cell],patch_context_count=0))
    return queries


def single_prompt(record):
    from .scene_context import scene_context, region_name
    case = record['metadata'].get('case_name')
    return scene_context(case) + '\n\n' + SINGLE_PROMPT.format(region=region_name(case))


def parse_single_reply(raw, cells, config):
    from .medgemma_localizer import extract_final_answer
    value = json.loads(extract_final_answer(raw))
    if not isinstance(value,dict) or set(value) != {'label','confidence'}:
        raise ValueError('Single patch reply requires exactly label and confidence; no indices')
    if len(cells) != 1:
        raise ValueError('Single patch reply must map to exactly one code-owned target')
    return parse_cells(json.dumps(dict(index_base=0,cells=[
        [cells[0]['cell_id'],value['label'],value['confidence']]])),config)
