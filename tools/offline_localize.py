"""Run real local MedGemma on a reconstruction snapshot produced by volume_snapshot."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def reparse_tissue_results(results, guidance):
    """Recheck original complete answers on CPU, preserving the original text."""
    from med_guidance.tissue_prior import parse_cells, inspect_tissue_output
    if guidance.semantic_task != 'tissue_grid':
        raise ValueError('--reparse-raw currently supports only tissue_grid answers')
    if not isinstance(results, list):
        raise ValueError('Expected a list of saved slice responses')
    reparsed = []
    for original in results:
        if not isinstance(original, dict) or not isinstance(original.get('raw'), str) or not isinstance(original.get('metadata'), dict):
            raise ValueError('Saved response needs raw text and slice metadata')
        result = dict(original)
        result['metadata'] = dict(original['metadata'])
        result['original_status'] = original.get('status')
        result['original_error'] = original.get('error')
        result['original_error_stage'] = original.get('error_stage')
        for key in ('error', 'error_stage', 'raw_rois', 'rejected_rois', 'rois'):
            result.pop(key, None)
        result['metadata']['tissue_output_inspection'] = inspect_tissue_output(
            result['raw'], guidance.tissue_grid_size)
        if original.get('queries') is not None:
            from med_guidance.tissue_patches import parse_patch_reply
            if not isinstance(original['queries'],list):
                raise ValueError('Saved patch queries must be a list')
            queries, raw_rois, rois, rejected, used = [], [], [], [], set()
            for original_query in original['queries']:
                query = dict(original_query)
                query.pop('error',None)
                query.pop('error_stage',None)
                for key in ('raw_rois','rois','rejected_rois'):
                    query.pop(key,None)
                try:
                    mode = query.get('metadata',{}).get('tissue_query_mode',
                        original['metadata'].get('tissue_query_mode','patch_batches'))
                    if mode == 'single_patch':
                        from med_guidance.tissue_single import parse_single_reply
                        items,accepted,blocked = parse_single_reply(query['raw'],query['targets'],guidance)
                    else:
                        items,accepted,blocked = parse_patch_reply(query['raw'],query['targets'],guidance)
                    ids = {r['cell_id'] for r in items}
                    if ids & used:
                        raise ValueError('Duplicate global cell across saved patch queries')
                    used.update(ids)
                    raw_rois.extend(items)
                    rois.extend(accepted)
                    rejected.extend(blocked)
                    query.update(status='ok',raw_rois=items,rois=accepted,rejected_rois=blocked)
                except (ValueError,TypeError,KeyError) as exc:
                    query.update(status='skipped',error_stage='parsing',error=str(exc))
                queries.append(query)
            result.update(queries=queries,raw_rois=raw_rois,rois=rois,rejected_rois=rejected,
                status='ok' if any(q['status']=='ok' for q in queries) else 'skipped')
            if result['status']=='skipped':
                result.update(error_stage='patch_queries',error='All saved patch queries failed parsing')
            reparsed.append(result)
            continue
        try:
            raw_rois, rois, rejected = parse_cells(result['raw'], guidance)
            result.update(status='ok',raw_rois=raw_rois,rois=rois,rejected_rois=rejected)
        except (ValueError, TypeError) as exc:
            result.update(status='skipped',rois=[],error_stage='parsing',error=str(exc))
        reparsed.append(result)
    return reparsed


def run(args):
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.slice_sampler import sample_slices
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    from med_guidance.semantic_volume import build_semantic_volume
    from med_guidance.localization_diagnostics import save_results
    import torch
    if args.max_slices < 0:
        raise ValueError('--max-slices must be nonnegative; zero means all sampled slices')
    protected = ('medgemma_raw.json', 'parsed_roi.json', 'semantic_volume.npy',
                 'importance_volume.npy', 'tissue_volume.npy', 'slices', 'overlays')
    if any((args.output / name).exists() for name in protected):
        raise FileExistsError(f'Use a new output directory to preserve existing evidence: {args.output}')
    metadata = json.loads((args.snapshot_dir / 'snapshot.json').read_text(encoding='utf-8'))
    if metadata.get('source') != 'current_gaussian_reconstruction':
        raise ValueError('Only current Gaussian reconstruction snapshots are accepted, not GT/FBP')
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    guidance = GuidanceConfig.from_dict(config['med_guidance'])
    overrides = {}
    if getattr(args,'tissue_query_mode',None):
        overrides['tissue_query_mode'] = args.tissue_query_mode
    if getattr(args,'patch_max_cells',None) is not None:
        overrides['tissue_patch_max_cells'] = args.patch_max_cells
    if getattr(args,'patch_selection',None):
        overrides['tissue_patch_selection'] = args.patch_selection
    if getattr(args,'single_patch_display',None):
        overrides['single_patch_display'] = args.single_patch_display
    if getattr(args,'tissue_prior_use',None):
        overrides['tissue_prior_use'] = args.tissue_prior_use
    if overrides:
        guidance = GuidanceConfig.from_dict(dict(guidance.to_dict(),**overrides))
    volume = np.load(args.snapshot_dir / 'intermediate_volume.npy', allow_pickle=False)
    if metadata.get('axis_order') != 'zyx' or tuple(metadata.get('shape', [])) != volume.shape:
        raise ValueError('Snapshot metadata does not match the reconstructed volume')
    # Sampling without a directory builds inputs in memory; optional debugging
    # images are written only for selected centers and their context, not all 15.
    records = sample_slices(volume, config['data'], config['num_proj'], guidance)
    total = len(records)
    reparse_path = getattr(args, 'reparse_raw', None)
    preview = getattr(args,'preview_only',False)
    if preview and reparse_path:
        raise ValueError('--preview-only and --reparse-raw cannot be combined')
    if preview and guidance.tissue_query_mode not in ('patch_batches','single_patch'):
        raise ValueError('--preview-only requires a local patch query mode')
    if reparse_path:
        results = reparse_tissue_results(json.loads(reparse_path.read_text(encoding='utf-8')), guidance)
        lookup = {(r['metadata']['axis'], r['metadata']['slice_index']): r for r in records}
        selected = []
        for result in results:
            meta = result['metadata']
            key = (meta.get('axis'), meta.get('slice_index'))
            if tuple(meta.get('volume_shape', [])) != volume.shape or key not in lookup:
                raise ValueError('Saved response does not match the snapshot sampling geometry')
            selected.append(lookup[key])
        records = selected
        if not records:
            raise ValueError('Saved response list is empty')
    if args.max_slices and total > args.max_slices:
        start = max(0, (len(records) - args.max_slices) // 2)
        records = records[start:start + args.max_slices]
        if reparse_path:
            results = results[start:start + args.max_slices]
    subset = bool(reparse_path) or len(records) < total
    if guidance.tissue_query_mode == 'single_patch':
        from med_guidance.tissue_single import plan_records
        records = plan_records(records,guidance)
        if reparse_path and args.save_images:
            # Never redraw different targets after changing sampling parameters.
            from med_guidance.tissue_single import SINGLE_PATCH_PROTOCOL_VERSION
            for record,result in zip(records,results):
                if any(q.get('metadata',{}).get('single_patch_protocol_version') != SINGLE_PATCH_PROTOCOL_VERSION
                       for q in result.get('queries',[])):
                    raise ValueError('Cannot redraw saved queries from a different input protocol')
                record['single_patch_cells'] = [dict(c,query_eligible=True)
                    for q in result.get('queries',[]) for c in q['targets']]
    args.output.mkdir(parents=True, exist_ok=True)
    if preview:
        from med_guidance.tissue_patches import prepare_queries
        plans = []
        for record in records:
            queries = prepare_queries(record,guidance)
            plans.append(dict(slice_index=record['metadata']['slice_index'],query_count=len(queries),
                shared_candidate_group=record['metadata'].get('shared_candidate_group'),
                unqueried_cells=record['metadata'].get('unqueried_cells',[]),
                targets=[c for q in queries for c in q['patch_cells']]))
        print(json.dumps(dict(preview_only=True,model_inference=False,
            selection=guidance.tissue_patch_selection,plans=plans,
            note='Brightness strata choose inspection candidates; they do not assign bone labels'),indent=2))
    if args.save_images:
        slices_dir = args.output / 'slices'
        slices_dir.mkdir()
        for record in records:
            meta = record['metadata']
            if guidance.tissue_query_mode in ('patch_batches','single_patch'):
                from med_guidance.tissue_patches import prepare_queries
                queries = prepare_queries(record,guidance)
                for index,query in enumerate(queries):
                    stem = Path(meta['image_file']).stem+f'_query{index:02d}'
                    files = []
                    for position,image in enumerate(query['context_images']):
                        name = f'{stem}_image{position:02d}.png'
                        image.save(slices_dir/name)
                        files.append(name)
                    (slices_dir/f'{stem}.json').write_text(json.dumps(dict(
                        metadata=query['metadata'],targets=query['patch_cells'],input_images=files),indent=2),encoding='utf-8')
                continue
            for name, image in zip(meta['context_image_files'], record['context_images']):
                image.save(slices_dir / name)
            if guidance.semantic_task == 'tissue_grid':
                from med_guidance.tissue_prior import grid_image
                grid_image(record['image'], guidance.tissue_grid_size).save(
                    slices_dir / (Path(meta['image_file']).stem + '_grid.png'))
    if preview:
        if args.save_images:
            from med_guidance.tissue_patches import select_cells
            for record in records:
                image = record['image'].getchannel(0).convert('RGB').resize((512,512))
                draw = ImageDraw.Draw(image)
                h,w = record['metadata']['original_slice_shape']
                for cell in (record['single_patch_cells'] if guidance.tissue_query_mode=='single_patch'
                             else select_cells(record,guidance)):
                    y0,x0,y1,x1 = cell['bounds_yx']
                    color = (255,200,0) if cell['query_stratum']=='upper_tail' else (20,230,80)
                    draw.rectangle((x0*512/w,y0*512/h,x1*512/w,y1*512/h),outline=color,width=3)
                    draw.text((x0*512/w+2,y0*512/h+2),str(cell['cell_id']),fill='white')
                image.save(args.output/(Path(record['metadata']['image_file']).stem+'_candidate_preview.png'))
        print('Preview only: no model loaded, no predicted labels or training prior created.')
        return dict(preview_only=True,plans=plans)
    if not reparse_path:
        results = MedGemmaLocalizer(guidance).infer_slices(records)
    summary = save_results(args.output, results)
    from med_guidance.localization_diagnostics import foreground_evidence, query_evidence, adjacent_tissue_consistency
    evidence = foreground_evidence(volume,results,guidance) if guidance.semantic_task=='tissue_grid' else []
    print(json.dumps(dict(snapshot=str(args.snapshot_dir), diagnostic_subset=subset,
        reparse_only=bool(reparse_path),
        tissue_query_mode=guidance.tissue_query_mode,
        tissue_patch_selection=guidance.tissue_patch_selection,
        selected_centers=[r['metadata']['slice_index'] for r in records],
        raw_output=str(args.output / 'medgemma_raw.json'), **summary), ensure_ascii=False, indent=2))
    if guidance.semantic_task=='tissue_grid':
        print(json.dumps(dict(adjacent_consistency=adjacent_tissue_consistency(results,guidance),
            note='Matching labels establish fusion eligibility, not anatomical accuracy'),ensure_ascii=False))
    for index,result in enumerate(results[:3]):
        print(json.dumps(dict(slice_index=result['metadata']['slice_index'], status=result['status'],
            error_stage=result.get('error_stage'), error=result.get('error'),
            processor_image_count=result['metadata'].get('processor_image_count'),
            tissue_output_inspection=result['metadata'].get('tissue_output_inspection'),
            queried_cell_ids=result['metadata'].get('queried_cell_ids'),
            shared_candidate_group=result['metadata'].get('shared_candidate_group'),
            unqueried_cells=result['metadata'].get('unqueried_cells',[]),
            query_results=query_evidence(result),
            cells_with_foreground=evidence[index]['cells'] if evidence else None,
            raw_excerpt=result.get('raw', '')[:1400],
            raw_with_special_tokens_excerpt=(result.get('raw_with_special_tokens') or '')[:1400]),
            ensure_ascii=False))
    if args.save_images and subset:
        save_overlays(args.output,records,results)
    if not summary['valid_json_slices'] or not summary['accepted_rois']:
        raise SystemExit('No accepted labels; raw evidence was saved. No semantic map or training cache was created.')
    if subset:
        print('Diagnostic subset only: no semantic volume or training cache created. '
              'This checks output format/labels, not full-volume prior validity.')
        return summary
    semantic, importance = build_semantic_volume(results, volume.shape, guidance)
    if guidance.semantic_task == 'tissue_grid':
        from dataclasses import replace
        from med_guidance.tissue_prior import build_tissue_volume, prepare_tissue_support
        tissue = prepare_tissue_support(torch.from_numpy(volume),
            build_tissue_volume(results, volume.shape, guidance),
            replace(guidance, regularization_mode='tissue'),
            require_both=guidance.tissue_prior_use != 'allocation')
        semantic = tissue.max(0).values
        importance = semantic.clone()
        np.save(args.output / 'tissue_volume.npy', tissue.numpy(), allow_pickle=False)
        print(json.dumps(dict(tissue_coverage=[float((v>0).float().mean()) for v in tissue])))
    if not (semantic > 0).any():
        raise SystemExit('Labels parsed but consensus support is empty; inspect raw evidence.')
    np.save(args.output / 'semantic_volume.npy', semantic.numpy(), allow_pickle=False)
    np.save(args.output / 'importance_volume.npy', importance.numpy(), allow_pickle=False)
    if args.save_images:
        save_overlays(args.output, records, results)
    return summary


def save_overlays(output, records, results):
    overlay_dir = output / 'overlays'
    overlay_dir.mkdir(exist_ok=True)
    for record, result in zip(records, results):
        image = (record['image'].getchannel(0).convert('RGB').resize((512,512))
                 if result['metadata'].get('tissue_query_mode') in ('patch_batches','single_patch') else record['image'].copy())
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for item in result.get('rejected_rois', []):
            y0,x0,y1,x1 = item['roi']['bbox_2d']
            draw.rectangle((x0*width/1000, y0*height/1000, x1*width/1000, y1*height/1000),
                           outline=(220,60,60), width=2)
        for roi in result.get('rois', []):
            y0,x0,y1,x1 = roi['bbox_2d']
            draw.rectangle((x0*width/1000, y0*height/1000, x1*width/1000, y1*height/1000),
                           outline=(20,230,80), width=3)
            if 'cell_id' in roi:
                draw.text((x0*width/1000+2,y0*height/1000+2),
                          f'{roi["cell_id"]}:{roi["structure_name"]}',fill='white')
        image.save(overlay_dir / record['metadata']['image_file'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot-dir', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-slices', type=int, default=0,
                        help='Probe only this many consecutive central sampled slices; 0 uses all')
    parser.add_argument('--save-images', action='store_true')
    parser.add_argument('--reparse-raw', type=Path,
                        help='Reparse saved complete tissue answers on CPU; no model load or inference')
    parser.add_argument('--tissue-query-mode',choices=['global_grid','patch_batches','single_patch'])
    parser.add_argument('--patch-max-cells',type=int,
                        help='Per-slice candidate cap; single_patch uses one image/query per eligible shared cell')
    parser.add_argument('--patch-selection',choices=['mean_stratified','tail_diverse'])
    parser.add_argument('--single-patch-display',choices=['wide','full_range'])
    parser.add_argument('--tissue-prior-use',choices=['regularization','allocation'])
    parser.add_argument('--preview-only',action='store_true',
                        help='CPU-only query plan and optional input images; no model load or predicted labels')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
