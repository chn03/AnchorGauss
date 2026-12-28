"""Bounded local tissue queries. No organ localization, HU claim or GT input.

Positions are selected and mapped by code. Relative display channels become
separate monochrome panels, rather than colors that can be mistaken for tissue.
The candidate intensity strata reduce query cost; they are NOT tissue labels.
"""
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from .tissue_prior import LABELS, parse_cells

PATCH_PROMPT = '''These images come from an intermediate sparse-view CT reconstruction of the {region} region.
The first {count} images are monochrome axial context views; image {center} is the center slice.
The LAST image is a table of {patch_count} local regions from that same center slice.
Each table ROW is one patch. The row header gives its patch_index. Columns show the SAME
region with wide, middle-attenuation and high-attenuation relative display ranges.
Every panel is grayscale, stored as RGB with identical channels. Display ranges are
derived from the reconstructed volume, NOT calibrated HU. Brightness alone is not a tissue label.
In each panel classify ONLY the area INSIDE the white rectangle with black edging.
The rectangle is an annotation, NOT a tissue boundary. Surroundings are context.
Positions and global grid cells are assigned by code; do not invent coordinates or organ names.
Select bone for clear osseous structure, soft_tissue for clear nonosseous tissue including fat,
muscle or visceral tissue, and unknown for air, background, mixed/unclear tissue or artifacts.
If the supplied region or structure cannot be recognized, use unknown; do not force a classification.
Return ONLY JSON: an object with patches as its sole key. Each entry must have exactly
patch_index (an integer from 0 to {last}), label (bone, soft_tissue or unknown), and confidence
(a number in [0,1] expressing confidence in THAT label). Each index occurs at most once.
An abstention has this valid format: {{"patches":[{{"patch_index":0,"label":"unknown","confidence":0.0}}]}}.
The example illustrates only the format. Do not alternate labels or copy a pattern across rows.
Use the image evidence separately for each row. Return {{"patches":[]}} if all regions are uncertain.'''


def describe_cells(record, config):
    image = np.asarray(record['image'], dtype=np.float32)
    wide = image[..., 0] / 255.
    height, width = wide.shape
    grid = config.tissue_grid_size
    if min(height, width) < grid:
        raise ValueError('Tissue patches need at least one source pixel per grid cell')
    candidates = []
    for cell in range(grid * grid):
        row, col = divmod(cell, grid)
        box = [row*height//grid, col*width//grid, (row+1)*height//grid, (col+1)*width//grid]
        y0,x0,y1,x1 = box
        values = wide[y0:y1,x0:x1]
        foreground = values > config.relative_foreground_threshold
        fraction = float(foreground.mean())
        # Inspect the actual quantized model input, over the same foreground
        # pixels in all channels. Full scale is a display statistic, not HU or
        # evidence of bone. Keep the unmarked source image unchanged.
        display_channels = {}
        for channel, name in enumerate(('wide', 'middle', 'high')):
            shown = image[y0:y1, x0:x1, channel][foreground] / 255.
            display_channels[name] = dict(zero_fraction=float((shown == 0).mean()) if shown.size else None,
                full_scale_fraction=float((shown == 1).mean()) if shown.size else None,
                q05=float(np.quantile(shown, .05)) if shown.size else None,
                q95=float(np.quantile(shown, .95)) if shown.size else None)
        candidates.append(dict(cell_id=cell, bounds_yx=box, foreground_fraction=fraction,
            display_mean=float(values[foreground].mean()) if foreground.any() else 0.,
            display_q95=float(np.quantile(values[foreground],.95)) if foreground.any() else 0.,
            bright_fraction=float((values[foreground]>=.95).mean()) if foreground.any() else 0.,
            display_channels=display_channels,
            query_stratum='foreground'))
    return candidates


def select_cells(record, config):
    candidates = [c for c in describe_cells(record,config)
                  if c['foreground_fraction'] >= config.tissue_patch_min_foreground]
    grid = config.tissue_grid_size
    count = min(config.tissue_patch_max_cells, len(candidates))
    if count == len(candidates):
        return sorted(candidates, key=lambda c:c['cell_id'])
    if not count:
        return []
    # Both algorithms select query strata, never assign tissue labels. The
    # opt-in tail rule reduces dilution of small bright structures by a cell
    # mean. Such structures can also be contrast material or reconstruction noise.
    median = float(np.median([c['display_mean'] for c in candidates]))
    tail = config.tissue_patch_selection=='tail_diverse'
    if tail:
        dense = sorted(candidates,key=lambda c:(-c['display_q95'],-c['bright_fraction'],
                                               -c['display_mean'],c['cell_id']))
    else:
        dense = sorted(candidates, key=lambda c:(-c['display_mean'],c['cell_id']))
    chosen = []
    def admit(ranked, slots, stratum):
        pool = [c for c in ranked if c['cell_id'] not in {v['cell_id'] for v in chosen}]
        if tail:
            for candidate in list(pool):
                row,col = divmod(candidate['cell_id'],grid)
                if any(abs(row-divmod(v['cell_id'],grid)[0])+abs(col-divmod(v['cell_id'],grid)[1])<2
                       for v in chosen):
                    continue
                candidate['query_stratum']=stratum
                chosen.append(candidate)
                pool.remove(candidate)
                slots-=1
                if not slots:
                    return
        # If the foreground is compact, fill from the original rank instead
        # of inventing off-body queries or silently changing the query count.
        for candidate in pool[:slots]:
            candidate['query_stratum']=stratum
            chosen.append(candidate)
    admit(dense,max(1,count//2),'upper_tail' if tail else 'high_mean')
    used = {c['cell_id'] for c in chosen}
    middle = sorted((c for c in candidates if c['cell_id'] not in used),
                    key=lambda c:(abs(c['display_mean']-median),c['cell_id']))
    if count>len(chosen):
        admit(middle,count-len(chosen),'middle_mean')
    return sorted(chosen, key=lambda c:c['cell_id'])


def patch_table(image, cells, grid):
    """One table row per known target, with a surrounding one-cell margin."""
    height, width = image.height, image.width
    panel, header = 160, 24
    table = Image.new('RGB', (3*panel, len(cells)*(panel+header)), 'black')
    draw = ImageDraw.Draw(table)
    for index, cell in enumerate(cells):
        y0,x0,y1,x1 = cell['bounds_yx']
        margin_y, margin_x = max(1,height//grid), max(1,width//grid)
        cy0,cx0 = max(0,y0-margin_y),max(0,x0-margin_x)
        cy1,cx1 = min(height,y1+margin_y),min(width,x1+margin_x)
        top = index*(panel+header)
        for channel, name in enumerate(('wide', 'middle', 'high')):
            gray = image.getchannel(channel).crop((cx0,cy0,cx1,cy1))
            view = gray.convert('RGB').resize((panel,panel),Image.Resampling.BILINEAR)
            painter = ImageDraw.Draw(view)
            left, upper, right, lower = (
                (x0-cx0)*panel/(cx1-cx0), (y0-cy0)*panel/(cy1-cy0),
                (x1-cx0)*panel/(cx1-cx0), (y1-cy0)*panel/(cy1-cy0))
            # The old white-only border disappeared on saturated middle panels.
            # Draw a black halo outside it, retaining the same target coordinates.
            painter.rectangle((left-2, upper-2, right+2, lower+2),outline='black',width=4)
            painter.rectangle((left, upper, right, lower),outline='white',width=2)
            table.paste(view,(channel*panel,top+header))
            draw.text((channel*panel+3,top+4),f'patch {index} | {name}',fill='white')
    return table


def prepare_queries(record, config):
    if config.tissue_query_mode == 'single_patch':
        from .tissue_single import prepare_single_queries
        return prepare_single_queries(record, config)
    cells = select_cells(record, config)
    images = record.get('context_images') or [record['image']]
    center = int(record['metadata'].get('center_context_position',len(images)//2))
    positions = sorted({0,center,len(images)-1})
    # Wide-channel context is monochrome. The three center contrasts remain
    # separate columns in the patch table; no pseudo-color image reaches VLM.
    context = [images[i].getchannel(0).convert('RGB') for i in positions]
    queries = []
    for start in range(0,len(cells),config.tissue_patch_batch_size):
        batch = cells[start:start+config.tissue_patch_batch_size]
        table = patch_table(record['image'],batch,config.tissue_grid_size)
        source_indices = record['metadata'].get('context_indices',[])
        source_files = record['metadata'].get('context_image_files',[])
        meta = dict(record['metadata'],source_context_indices=list(source_indices),
            source_context_image_files=list(source_files),source_center_context_position=center,
            context_indices=[source_indices[i] for i in positions] if source_indices else [],
            context_image_files=[source_files[i] for i in positions] if source_files else [],
            center_context_position=positions.index(center),query_context_positions=positions,
            patch_table_image_position=len(context),tissue_query_mode='patch_batches',
            tissue_patch_selection=config.tissue_patch_selection)
        queries.append(dict(image=context[positions.index(center)],context_images=context+[table],
            metadata=meta, patch_cells=batch, patch_context_count=len(context)))
    return queries


def patch_prompt(record):
    if record['metadata'].get('tissue_query_mode') == 'single_patch':
        from .tissue_single import single_prompt
        return single_prompt(record)
    from .scene_context import scene_context, region_name
    case = record['metadata'].get('case_name')
    return scene_context(case) + '\n\n' + PATCH_PROMPT.format(region=region_name(case),
        count=record['patch_context_count'],center=record['metadata']['center_context_position']+1,
        patch_count=len(record['patch_cells']),last=len(record['patch_cells'])-1)


def parse_patch_reply(raw, cells, config):
    from .medgemma_localizer import extract_final_answer
    value = json.loads(extract_final_answer(raw))
    if not isinstance(value,dict) or set(value)!={'patches'} or not isinstance(value['patches'],list):
        raise ValueError('Expected {patches: [{patch_index,label,confidence}, ...]}')
    output,seen = [],set()
    for item in value['patches']:
        if not isinstance(item,dict) or set(item)!={'patch_index','label','confidence'}:
            raise ValueError('Patch reply needs explicit patch_index, label and confidence')
        index,label,confidence = item['patch_index'],item['label'],item['confidence']
        if type(index) is not int or not 0<=index<len(cells) or index in seen:
            raise ValueError('Invalid or duplicate patch_index; global cell positions are assigned by code')
        if label not in LABELS+('unknown',) or type(confidence) not in (int,float) or not math.isfinite(confidence) or not 0<=confidence<=1:
            raise ValueError('Invalid patch label/confidence')
        seen.add(index)
        output.append([cells[index]['cell_id'],label,confidence])
    # Reuse the same confidence/abstention rules and deterministic global boxes.
    return parse_cells(json.dumps(dict(index_base=0,cells=output)),config)
