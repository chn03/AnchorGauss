"""Local-only VLM adapter; structured output is validated before any ROI is used."""
import gc
import json
import math
from pathlib import Path
import re
import torch

PROMPT = '''Analyze one {axis} slice (index {slice_index}) from an intermediate sparse-view CT reconstruction.
Localize only compact anatomical structures that are clearly visible in this exact image.
Do not diagnose a lesion, mass, nodule, or disease from reconstruction noise.
Do not report streaks, speckles, uncertain artifacts, generic tissue, the whole body, or a structure
that cannot be separated spatially from the rest of the image.
Each bounding box must tightly enclose only the named structure and leave a visible margin on the image.
Never use the entire image as a bounding box. If a structure cannot be localized with a box covering
less than 80% of the image area, omit it. When no structure meets these rules, return an empty list.
Return ONLY valid JSON, no explanation or markdown, with exactly this schema:
{{"structures": [{{"structure_name": "specific visible structure", "category": "anatomy",
"confidence": 0.75, "importance": 0.60, "bbox_2d": [180, 220, 720, 780]}}]}}.
The numbers above illustrate the format only; derive all values from the supplied image.
confidence and importance must be numbers in [0,1]. bbox_2d uses [ymin,xmin,ymax,xmax]
in [0,1000], relative to the entire supplied image including any padding.'''

CONTEXT_PROMPT = '''You are given an ordered axial context sequence from one intermediate sparse-view
{region} CT reconstruction. Images are ordered by increasing volume index; the CENTER image is
number {center_number} of {image_count}. The RGB channels are three relative attenuation
contrasts derived from this reconstruction and are not calibrated Hounsfield units.

Return boxes for the CENTER image only. Use neighboring images only to check spatial continuity.
Only these structure_name values are permitted: {allowed}. Set category exactly to "anatomy".
Omit a structure unless it is clearly visible, compactly localized, and anatomically consistent in
the adjacent images. Do not report lesions, disease, artifacts, generic tissue, or the whole body.
Never use a full-frame box; every box must cover less than {max_area_percent:.0f}% of the center image.
Return ONLY valid JSON, no explanation or markdown, with exactly this schema:
{{"structures": [{{"structure_name": "one permitted name", "category": "anatomy",
"confidence": 0.75, "importance": 0.60, "bbox_2d": [180, 220, 720, 780]}}]}}.
confidence and importance must be numbers in [0,1]. bbox_2d is [ymin,xmin,ymax,xmax] in
[0,1000] relative to the entire CENTER image. Return {{"structures": []}} when uncertain.'''


def prompt_for(record, config=None):
    from .scene_context import scene_context, region_name
    meta = record.get('metadata', {})
    if config is not None and config.semantic_task == 'tissue_grid':
        if 'patch_cells' in record:
            from .tissue_patches import patch_prompt
            return patch_prompt(record)
        from .tissue_prior import tissue_prompt
        return tissue_prompt(record, config)
    if config is not None and config.semantic_axis_mode == 'axial_context':
        allowed = ', '.join(config.semantic_allowed_structures)
        if not allowed:
            raise ValueError('axial_context requires a closed semantic_allowed_structures vocabulary')
        count = len(record.get('context_images', [record.get('image')]))
        center = int(meta.get('center_context_position', count // 2)) + 1
        return scene_context(meta.get('case_name')) + '\n\n' + CONTEXT_PROMPT.format(
            region=region_name(meta.get('case_name')),center_number=center, image_count=count, allowed=allowed,
            max_area_percent=100 * config.roi_max_area_fraction)
    return scene_context(meta.get('case_name')) + '\n\n' + PROMPT.format(
        axis=meta.get('axis', 'unknown'), slice_index=meta.get('slice_index', 'unknown'))


def extract_final_answer(raw):
    """Demultiplex the observed MedGemma response format; never parse reasoning as ROI data."""
    if not isinstance(raw, str):
        raise ValueError("Expected model output text")
    text = raw.strip()
    if re.match(r'^<unused94>thought(?:\s|$)', text):
        if text.count('<unused95>') != 1:
            raise ValueError("Missing or ambiguous MedGemma final-answer boundary")
        text = text.partition('<unused95>')[2].strip()
        if not text or '<unused94>' in text:
            raise ValueError("Missing or ambiguous MedGemma final answer")
    # Only remove a complete enclosing fence. Never mine JSON from prose/reasoning,
    # repair truncated JSON, or fall back to a draft earlier in the response.
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    elif text.startswith('```'):
        raise ValueError("Incomplete or invalid JSON fence in final answer")
    return text


def parse_rois(raw):
    text = extract_final_answer(raw)
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {'structures'} or not isinstance(value['structures'], list):
        raise ValueError("Expected {structures: [...]} JSON object")
    result = []
    required = {'structure_name', 'category', 'confidence', 'importance', 'bbox_2d'}
    for item in value['structures']:
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("ROI schema mismatch")
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ('structure_name', 'category')):
            raise ValueError("ROI names must be nonempty strings")
        for key in ('confidence', 'importance'):
            number = item[key]
            if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1:
                raise ValueError(f"Invalid {key}")
        box = item['bbox_2d']
        if not isinstance(box, list) or len(box) != 4 or any(type(n) not in (int, float) or not math.isfinite(n) or not 0 <= n <= 1000 for n in box):
            raise ValueError("Invalid bbox_2d")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Degenerate bbox_2d")
        result.append(item)
    return result


def filter_rois(rois, config):
    accepted, rejected = [], []
    blocked = {value.strip().casefold() for value in config.roi_reject_categories}
    allowed = {value.strip().casefold() for value in config.semantic_allowed_structures}
    for roi in rois:
        reasons = []
        y0, x0, y1, x1 = roi['bbox_2d']
        area_fraction = ((y1-y0) * (x1-x0)) / 1_000_000
        if roi['confidence'] < config.roi_min_confidence:
            reasons.append('low_confidence')
        if roi['importance'] < config.roi_min_importance:
            reasons.append('low_importance')
        if area_fraction > config.roi_max_area_fraction:
            reasons.append('box_too_large')
        if roi['category'].strip().casefold() in blocked:
            reasons.append('rejected_category')
        if allowed and roi['category'].strip().casefold() != 'anatomy':
            reasons.append('invalid_category')
        if allowed and roi['structure_name'].strip().casefold() not in allowed:
            reasons.append('unlisted_structure')
        if reasons:
            rejected.append(dict(roi=roi, reasons=reasons, area_fraction=area_fraction))
        else:
            accepted.append(roi)
    return accepted, rejected


class MedGemmaLocalizer:
    def __init__(self, config):
        self.config = config
        self.model = self.processor = None

    def load(self):
        if self.model is not None:
            self.model.to(self.config.medgemma_device)
            return
        path = Path(self.config.model_path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Local MedGemma weights not found: {path}")
        import transformers
        from transformers import AutoProcessor
        factory = getattr(transformers, 'AutoModelForImageTextToText', None)
        if factory is None:
            factory = getattr(transformers, 'AutoModelForMultimodalLM')
        dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[self.config.model_dtype]
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.model = factory.from_pretrained(str(path), local_files_only=True, trust_remote_code=False,
                                             torch_dtype=dtype).to(self.config.medgemma_device)
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def predict_text(self, record):
        from .scene_context import region_name, SCENE_CONTEXT_VERSION
        record['metadata'].update(anatomical_region_hint=region_name(record['metadata'].get('case_name')),
                                  scene_context_version=SCENE_CONTEXT_VERSION)
        images = list(record.get('context_images') or [record['image']])
        if self.config.semantic_task == 'tissue_grid':
            from .tissue_prior import grid_image, TISSUE_PROTOCOL_VERSION
            if 'patch_cells' not in record:
                images.append(grid_image(record['image'], self.config.tissue_grid_size))
                record['metadata']['grid_key_image_position'] = len(images) - 1
            record['metadata']['tissue_protocol_version'] = TISSUE_PROTOCOL_VERSION
        content = [{'type': 'image', 'image': image} for image in images]
        content.append({'type': 'text', 'text': prompt_for(record, self.config)})
        messages = [{'role': 'user', 'content': content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=text, images=images, return_tensors='pt', do_pan_and_scan=False)
        if 'pixel_values' in inputs:
            record['metadata']['processor_input_shape'] = list(inputs['pixel_values'].shape[-2:])
            record['metadata']['processor_transform'] = 'full_image_resize; pan_and_scan=false; no_crop'
            record['metadata']['processor_image_count'] = len(images)
        inputs = inputs.to(self.config.medgemma_device)
        if 'pixel_values' in inputs:
            inputs['pixel_values'] = inputs['pixel_values'].to(self.model.dtype)
        length = inputs['input_ids'].shape[-1]
        outputs = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False)
        generated = outputs[0, length:]
        record['metadata'].update(generated_tokens=int(generated.numel()),
            generation_max_new_tokens=self.config.max_new_tokens,
            generation_token_limit_reached=generated.numel() >= self.config.max_new_tokens)
        # Preserve the unstripped response to diagnose thought/final boundaries.
        # The accepted-answer parser continues to consume exactly the old text.
        record['raw_with_special_tokens'] = self.processor.decode(generated, skip_special_tokens=False)
        return self.processor.decode(generated, skip_special_tokens=True)

    def _infer_patch_batches(self, record):
        from .tissue_patches import prepare_queries, parse_patch_reply
        if self.config.tissue_query_mode == 'single_patch':
            from .tissue_single import parse_single_reply
            parse_reply = parse_single_reply
        else:
            parse_reply = parse_patch_reply
        queries = prepare_queries(record, self.config)
        responses, raw_rois, rois, rejected = [], [], [], []
        for query in queries:
            raw, stage = '', 'generation'
            try:
                raw = self.predict_text(query)
                stage = 'parsing'
                items, accepted, blocked = parse_reply(raw,query['patch_cells'],self.config)
                raw_rois.extend(items)
                rois.extend(accepted)
                rejected.extend(blocked)
                response = dict(status='ok',raw_rois=items,rois=accepted,rejected_rois=blocked)
            except (ValueError, RuntimeError, TypeError) as exc:
                response = dict(status='skipped',error_stage=stage,error=str(exc))
                if isinstance(exc,torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
            responses.append(dict(response,raw=raw,
                raw_with_special_tokens=query.get('raw_with_special_tokens'),
                metadata=query['metadata'],targets=query['patch_cells']))
        meta = record['metadata']
        queried_ids = [cell['cell_id'] for query in queries for cell in query['patch_cells']]
        meta.update(tissue_query_mode=self.config.tissue_query_mode,patch_queries=len(queries),
            queried_cell_ids=queried_ids,
            patch_candidate_coverage=len(queried_ids)/self.config.tissue_grid_size**2,
            processor_image_count=responses[0]['metadata'].get('processor_image_count') if responses else None)
        # A slice has usable schema if any local query parsed; failed queries
        # remain unknown. Never fill missing rows or reuse another patch's label.
        valid = any(q['status']=='ok' for q in responses)
        result = dict(status='ok' if valid else 'skipped',metadata=meta,rois=rois,
            raw_rois=raw_rois,rejected_rois=rejected,queries=responses,
            raw='\n\n'.join(q['raw'] for q in responses),
            raw_with_special_tokens='\n\n'.join(q.get('raw_with_special_tokens') or '' for q in responses))
        if not queries:
            result.update(error_stage='selection',error='No foreground patch candidates; no model generation was performed')
        elif not valid:
            result.update(error_stage='patch_queries',error='All patch queries failed; inspect queries for individual errors')
        return result

    def infer_slices(self, records):
        results = []
        if self.config.tissue_query_mode == 'single_patch':
            from .tissue_single import plan_records
            records = plan_records(records,self.config)
        try:
            self.load()
            for record in records:
                if self.config.semantic_task=='tissue_grid' and self.config.tissue_query_mode in ('patch_batches','single_patch'):
                    results.append(self._infer_patch_batches(record))
                    continue
                raw = ''
                stage = 'generation'
                record.pop('raw_with_special_tokens', None)
                try:
                    raw = self.predict_text(record)
                    stage = 'parsing'
                    if self.config.semantic_task == 'tissue_grid':
                        from .tissue_prior import parse_cells, inspect_tissue_output
                        record['metadata']['tissue_output_inspection'] = inspect_tissue_output(
                            raw, self.config.tissue_grid_size)
                        raw_rois, rois, rejected = parse_cells(raw, self.config)
                    else:
                        raw_rois = parse_rois(raw)
                        rois, rejected = filter_rois(raw_rois, self.config)
                    results.append(dict(metadata=record['metadata'], raw=raw, raw_rois=raw_rois,
                                        raw_with_special_tokens=record.get('raw_with_special_tokens'),
                                        rois=rois, rejected_rois=rejected, status='ok'))
                except (ValueError, RuntimeError, TypeError) as exc:
                    results.append(dict(metadata=record['metadata'], raw=raw, rois=[], status='skipped',
                        raw_with_special_tokens=record.get('raw_with_special_tokens'),
                        error_stage=stage, error=str(exc)))
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
        finally:
            self.release()
        return results

    def release(self):
        lifecycle = self.config.model_lifecycle
        if lifecycle == 'cpu_offload' and self.model is not None:
            self.model.to('cpu')
        elif lifecycle == 'load_on_demand':
            self.model = self.processor = None
        if lifecycle != 'resident':
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
