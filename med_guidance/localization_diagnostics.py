"""Persist VLM evidence before acceptance checks, including unsuccessful answers."""
from collections import Counter
import json
from pathlib import Path


def summarize_results(results):
    statuses, stages, errors, labels, rejections = (Counter() for _ in range(5))
    valid = empty = accepted = raw_count = token_limits = queries = failed_queries = 0
    for result in results:
        statuses[result.get('status', 'missing')] += 1
        if result.get('status') == 'ok':
            valid += 1
            raw = result.get('raw_rois', [])
            rois = result.get('rois', [])
            raw_count += len(raw)
            accepted += len(rois)
            empty += not raw
            labels.update(roi.get('structure_name', 'missing') for roi in rois)
        if result.get('error'):
            stages[result.get('error_stage', 'unspecified')] += 1
            errors[result['error']] += 1
        for rejected in result.get('rejected_rois', []):
            rejections.update(rejected.get('reasons', []))
        token_limits += bool(result.get('metadata', {}).get('generation_token_limit_reached'))
        for query in result.get('queries', []):
            queries += 1
            failed_queries += query.get('status') != 'ok'
            token_limits += bool(query.get('metadata',{}).get('generation_token_limit_reached'))
            if query.get('error'):
                stages[query.get('error_stage','unspecified')] += 1
                errors[query['error']] += 1
    return dict(total_slices=len(results), valid_json_slices=valid,
        empty_valid_slices=empty, accepted_rois=accepted, raw_rois=raw_count,
        status_counts=dict(statuses), error_stages=dict(stages),
        top_errors=dict(errors.most_common(3)), accepted_labels=dict(labels),
        rejection_reasons=dict(rejections), token_limit_slices=token_limits,
        patch_queries=queries, failed_patch_queries=failed_queries)


def foreground_evidence(volume, results, config):
    """Image-only spatial check; foreground occupancy does not prove anatomy."""
    import torch
    from .tissue_prior import foreground_mask
    mask = foreground_mask(torch.as_tensor(volume),config)
    evidence = []
    grid = config.tissue_grid_size
    height,width = mask.shape[1:]
    for result in results:
        z = result['metadata']['slice_index']
        targets = {t['cell_id']:t for query in result.get('queries',[]) for t in query.get('targets',[])}
        cells = []
        for roi in result.get('rois',[]):
            if 'cell_id' not in roi:
                continue
            row,col = divmod(roi['cell_id'],grid)
            y0,y1 = row*height//grid,(row+1)*height//grid
            x0,x1 = col*width//grid,(col+1)*width//grid
            item = dict(cell_id=roi['cell_id'],label=roi['structure_name'],
                confidence=roi['confidence'],bounds_yx=[y0,x0,y1,x1],
                foreground_fraction=float(mask[z,y0:y1,x0:x1].float().mean()))
            target = targets.get(roi['cell_id'],{})
            item.update({key:target[key] for key in ('query_stratum','display_mean','display_q95','bright_fraction','display_channels')
                         if key in target})
            cells.append(item)
        evidence.append(dict(slice_index=z,cells=cells))
    return evidence


def query_evidence(result):
    """Compact parsed outcomes, including abstentions and per-query failures."""
    return [dict(cell_ids=[c['cell_id'] for c in q.get('targets',[])],
        status=q.get('status'),error_stage=q.get('error_stage'),error=q.get('error'),
        labels=[dict(cell_id=r['cell_id'],label=r['structure_name'],confidence=r['confidence'])
                for r in q.get('raw_rois',[])],
        accepted_cell_ids=[r['cell_id'] for r in q.get('rois',[])],
        input_display=q.get('metadata',{}).get('single_patch_input'),
        processor_image_count=q.get('metadata',{}).get('processor_image_count'))
        for q in result.get('queries',[])]


def adjacent_tissue_consistency(results, config):
    """Same-grid agreement is eligibility for fusion, not anatomical accuracy."""
    ordered = sorted(results,key=lambda r:r['metadata']['slice_index'])
    pairs = []
    for first,second in zip(ordered,ordered[1:]):
        m0,m1 = first['metadata'],second['metadata']
        if m0['axis'] != 'axial' or m1['axis'] != 'axial':
            continue
        if m1['slice_index']-m0['slice_index'] > config.slice_stride:
            continue
        q0,q1 = (set(m.get('queried_cell_ids',[])) for m in (m0,m1))
        p0,p1 = (set(m.get('planned_cell_ids',m.get('queried_cell_ids',[]))) for m in (m0,m1))
        a0,a1 = ({r['cell_id']:r['structure_name'] for r in result.get('rois',[])
                  if 'cell_id' in r} if result.get('status')=='ok' else {}
                 for result in (first,second))
        shared = sorted(a0.keys() & a1.keys())
        pairs.append(dict(centers=[m0['slice_index'],m1['slice_index']],
            common_planned_cell_ids=sorted(p0 & p1),common_queried_cell_ids=sorted(q0 & q1),
            common_accepted_cell_ids=shared,
            matched_labels=[dict(cell_id=c,label=a0[c]) for c in shared if a0[c]==a1[c]],
            conflicting_labels=[dict(cell_id=c,labels=[a0[c],a1[c]]) for c in shared if a0[c]!=a1[c]]))
    return pairs


def save_results(directory, results):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'medgemma_raw.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    parsed = [{k: v for k, v in result.items() if k not in ('raw', 'raw_with_special_tokens')}
              for result in results]
    for result in parsed:
        if result.get('queries') is not None:
            result['queries'] = [{k:v for k,v in query.items() if k not in ('raw','raw_with_special_tokens')}
                                 for query in result['queries']]
    (directory / 'parsed_roi.json').write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding='utf-8')
    return summarize_results(results)
