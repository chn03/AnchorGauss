"""One frozen trained-reconstruction prior per suite/repeat, shared by controls."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .regional_allocation import volume_digest


@contextmanager
def reference_lock(path, timeout):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    handle.write(b'0')
    handle.flush()
    started = time.monotonic()
    acquired = False
    try:
        while not acquired:
            try:
                if os.name == 'posix':
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
            except (BlockingIOError, OSError):
                if time.monotonic() - started >= timeout:
                    raise TimeoutError('Timed out waiting for shared semantic reference')
                time.sleep(.25)
        yield
    finally:
        if acquired:
            if os.name == 'posix':
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def reference_identity(manager):
    c, training = manager.config, manager.training_config
    keys = ('data', 'img_path', 'num_proj', 'img_size', 'proj_size', 'startAngle', 'totalAngle',
            'train_angle_protocol', 'low_reso_geometry_mode', 'low_reso_supervision_mode',
            'initialization_downsample_mode', 'low_reso_stage', 'max_gaussians', 'num_gaussian')
    inference_keys = ('model_path', 'model_dtype', 'max_new_tokens', 'slice_stride', 'model_input_size',
        'normalization_percentiles', 'roi_min_confidence', 'roi_min_importance', 'roi_max_area_fraction',
        'roi_reject_categories', 'semantic_plane_radius', 'semantic_peak', 'semantic_fusion', 'seed',
        'semantic_input_mode', 'semantic_axis_mode', 'semantic_context_radius',
        'relative_foreground_threshold', 'relative_soft_percentiles', 'relative_dense_percentiles',
        'semantic_allowed_structures', 'semantic_min_adjacent_support', 'semantic_boundary_width',
        'semantic_consensus_min_iou', 'semantic_task', 'tissue_grid_size',
        'tissue_query_mode', 'tissue_patch_max_cells', 'tissue_patch_batch_size', 'tissue_patch_min_foreground',
        'tissue_patch_selection', 'single_patch_display', 'tissue_prior_use',
        'regional_reserve_fraction', 'regional_start_iter', 'full_budget_enabled', 'full_budget_start_step')
    identity = dict(training={k:training.get(k) for k in keys},
                    fork_checkpoint_sha256=training.get('fork_checkpoint_sha256'),
                    inference={k:getattr(c,k) for k in inference_keys}, iteration=manager.iteration)
    from .scene_context import SCENE_CONTEXT_VERSION
    identity['inference']['scene_context_version'] = SCENE_CONTEXT_VERSION
    if c.semantic_task == 'tissue_grid':
        from .tissue_prior import TISSUE_PROTOCOL_VERSION
        identity['inference']['tissue_protocol_version'] = TISSUE_PROTOCOL_VERSION
    if c.tissue_query_mode == 'single_patch':
        from .tissue_single import SINGLE_PATCH_PROTOCOL_VERSION
        identity['inference']['single_patch_protocol_version'] = SINGLE_PATCH_PROTOCOL_VERSION
    if c.tissue_patch_selection == 'kernel_demand':
        identity['inference']['kernel_query_protocol'] = 1
        for key in ('allocation_step_voxels','allocation_max_slots','allocation_min_age',
                    'allocation_cooldown','regional_semantic_pool_factor'):
            identity['inference'][key] = getattr(c,key)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def shared_reference(manager, volume, produce):
    """First worker freezes its pre-feedback snapshot. Others reuse that prior.

    This is explicitly a COMMON reference, not a claim that nondeterministic
    CUDA trajectories produce byte-identical intermediate reconstructions.
    The suite assigns a fresh path for each repeat; no cross-case cache reuse.
    """
    path = Path(manager.config.semantic_reference_cache)
    identity = reference_identity(manager)
    with reference_lock(path.with_suffix('.lock'), manager.config.inference_lock_timeout):
        hit = path.exists()
        if hit:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload['identity'] != identity:
                raise ValueError('Shared semantic reference identity mismatch; use a new suite')
        else:
            results = produce()
            if not any(r.get('status') == 'ok' and r.get('rois') for r in results):
                from .localization_diagnostics import summarize_results
                kind = 'tissue cell' if manager.config.semantic_task == 'tissue_grid' else 'anatomical ROI'
                raise ValueError(f'Shared semantic reference has no accepted {kind}; '
                    + json.dumps(summarize_results(results), ensure_ascii=False))
            from .semantic_volume import build_semantic_volume
            support, _ = build_semantic_volume(results, volume.shape, manager.config)
            if not (support > 0).any():
                raise ValueError('Shared semantic reference has zero anatomical support')
            if manager.config.semantic_task == 'tissue_grid':
                from .tissue_prior import build_tissue_volume, prepare_tissue_support
                from dataclasses import replace
                # Tissue-dependent TV requires both classes. Allocation uses
                # confirmed anatomy of either class and never fills unknowns.
                prepare_tissue_support(volume.cpu(),
                    build_tissue_volume(results, volume.shape, manager.config),
                    replace(manager.config, regularization_mode='tissue'),
                    require_both=manager.config.tissue_prior_use != 'allocation')
            payload = dict(identity=identity, source='trained_gaussian_reconstruction_before_feedback',
                iteration=manager.iteration, snapshot_sha256=volume_digest(volume),
                producer_directory=str(manager.output_directory), results=results)
            # The frozen source is retained for optional ROI overlay inspection.
            np.save(path.with_suffix('.volume.npy'), volume.cpu().numpy(), allow_pickle=False)
            temporary = path.with_suffix(f'.{os.getpid()}.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            os.replace(temporary, path)
    digest = hashlib.sha256(json.dumps(payload['results'], sort_keys=True).encode()).hexdigest()
    manager.semantic_reference_sha256 = digest
    manager.logger.event(dict(event='semantic_reference', iteration=manager.iteration,
        cache_hit=hit, path=str(path), prior_sha256=digest,
        source_snapshot_sha256=payload['snapshot_sha256'], current_snapshot_sha256=volume_digest(volume)))
    return payload['results']
