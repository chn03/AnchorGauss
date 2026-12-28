"""Training hooks. No ground-truth tensors are accepted by this interface."""
from pathlib import Path
import json
import os
import subprocess
import warnings
import gc
import torch
from .guidance_config import GuidanceConfig
from .gaussian_tracker import GaussianTracker
from .densify_gate import DensifyGate


class GuidanceManager:
    def __init__(self, model, training_config, output_directory, iteration=0):
        self.config = GuidanceConfig.from_dict(training_config.get("med_guidance"))
        if self.config.semantic_reference_late_fork and not training_config.get('fork_checkpoint_sha256'):
            raise ValueError('Late shared reference requires a verified common-checkpoint fork')
        if self.config.phase >= 3 and len(model.get_xyz) > training_config['max_gaussians']:
            raise ValueError('Initial/resumed Gaussian count exceeds configured hard cap')
        low_reso = int(training_config.get('low_reso_stage', 0))
        if self.config.phase >= 4 and self.config.semantic_enabled and not self.config.semantic_allow_lowres_snapshot:
            if any(i <= low_reso for i in self.config.semantic_update_iters):
                raise ValueError('Semantic updates must be strictly after low_reso_stage')
        self.training_config = training_config
        if self.config.allocation_mode != 'off':
            interval = int(training_config['densification_interval'])
            if (self.config.allocation_interval % interval or self.config.allocation_start_iter % interval
                    or self.config.allocation_stop_iter > min(training_config['densify_until_iter'],self.config.densify_stop_iter)):
                raise ValueError('Transport schedule must align with density events and end before densification stops')
        self.model = model
        self.iteration = iteration
        self.output_directory = Path(output_directory) / "med_guidance"
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.tracker = GaussianTracker(model.get_xyz, iteration, self.config.tracker_ema_decay, self.config.probation_iters)
        model.guidance_manager = self
        self.gate = DensifyGate(self.config, self.tracker, int(training_config['max_gaussians']))
        if (self.config.growth_budget_enabled or self.config.regional_budget_enabled) and len(self.tracker) > self.gate.budget_cap(iteration):
            raise ValueError('Initial/resumed Gaussian count exceeds scheduled growth cap; use a fresh/compatible run')
        self.last_growth_event = None
        self.last_regional_event = None
        self.last_full_budget_event = None
        self.full_budget_candidate_ids = None
        self.semantic_volume = self.importance_volume = self.current_volume = None
        self.last_semantic_update_iter = -1
        self.semantic_reference_sha256 = None
        self.localizer = None
        self.structure_volume = None
        from .logger import GuidanceLogger
        self.logger = GuidanceLogger(self.output_directory)
        self.recycle_counts = dict(recycle_candidates=0, actual_recycled_count=0,
                                   gaussian_count_after_recycle=len(self.tracker))
        from .gaussian_reallocator import GaussianReallocator
        self.reallocator = GaussianReallocator(self.config)
        self.recycle_history = []
        self.planned_densify_ids = None
        from .semantic_regularizer import SemanticRegularizer
        self.regularizer = SemanticRegularizer(self.config)
        self.regularizer_reference = None
        self.tissue_volume = None
        self.query_observations = None

    def bind_query_observations(self, grid, projector, observed):
        # Measured projection tensors only; no reference CT is retained here.
        self.query_observations = (grid, projector, observed.detach())

    def state_dict(self):
        cpu = lambda value: value.detach().cpu().clone() if value is not None else None
        return dict(version=1, iteration=self.iteration, tracker=self.tracker.state_dict(),
                    semantic_volume=cpu(self.semantic_volume), importance_volume=cpu(self.importance_volume),
                    structure_volume=cpu(self.structure_volume), current_volume=cpu(self.current_volume),
                    last_semantic_update_iter=self.last_semantic_update_iter,
                    semantic_reference_sha256=self.semantic_reference_sha256,
                    regularizer=self.regularizer.state_dict(),
                    regularizer_reference=cpu(self.regularizer_reference),
                    tissue_volume=cpu(self.tissue_volume),
                    recycle_history=self.recycle_history, reallocator=self.reallocator.state_dict(),
                    recycle_counts=dict(self.recycle_counts), densify_counts=dict(self.gate.counters),
                    config=self.config.to_dict())

    def load_state_dict(self, state, resume_iteration=0):
        if not state:
            # Old checkpoint: all rows are conservatively treated as newly observed.
            self.tracker = GaussianTracker(self.model.get_xyz, resume_iteration,
                self.config.tracker_ema_decay, self.config.probation_iters)
            self.gate.tracker = self.tracker
            self.iteration = resume_iteration
            self.semantic_volume = self.importance_volume = self.structure_volume = self.current_volume = None
            self.tissue_volume = None
            self.last_semantic_update_iter = -1
            self.recycle_history = []
            return
        self.tracker.load_state_dict(state['tracker'])
        for name in ('semantic_volume', 'importance_volume', 'structure_volume', 'current_volume', 'tissue_volume'):
            value = state.get(name)
            setattr(self, name, value.detach().cpu() if value is not None else None)
        self.iteration = int(state.get('iteration', resume_iteration))
        self.last_semantic_update_iter = int(state.get('last_semantic_update_iter', -1))
        self.semantic_reference_sha256 = state.get('semantic_reference_sha256')
        if state.get('config', {}).get('regularization_mode', 'none') == self.config.regularization_mode:
            self.regularizer.load_state_dict(state.get('regularizer'))
            self.regularizer_reference = state.get('regularizer_reference')
        if not self.config.semantic_enabled:
            self.semantic_volume = self.importance_volume = None
            self.tissue_volume = None
            self.last_semantic_update_iter = -1
        self.recycle_history = state.get('recycle_history', [])
        if 'reallocator' in state:
            self.reallocator.load_state_dict(state['reallocator'])
        self.recycle_counts.update(state.get('recycle_counts', {}))
        self.gate.counters.update(state.get('densify_counts', {}))

    def filter_densify_candidates(self, candidates, cost=1):
        if self.config.phase < 3:
            return candidates
        if self.planned_densify_ids is not None:
            return candidates & torch.isin(self.tracker.data['gaussian_id'], self.planned_densify_ids)
        return self.gate.filter(candidates, self.iteration, cost)

    def begin_densification(self, grads, threshold):
        if self.config.phase >= 3:
            if self.full_budget_active(self.iteration):
                eligible = ((grads.reshape(-1) >= threshold)
                    & (self.model.get_scaling.max(1).values <= self.model.percent_dense * self.training_config.get('sigma_extent', 2)))
                self.full_budget_candidate_ids = self.tracker.data['gaussian_id'][eligible].clone()
            if self.regional_birth_due(self.iteration):
                # Ordinary pruning remains active. Active regional arms replace
                # clone/split admissions with one shared spatial-birth operator.
                self.gate.available_growth(self.iteration)
                self.planned_densify_ids = self.tracker.data['gaussian_id'][:0].clone()
                return
            # Default baseline split has N=2, so both clone and split cost one net row.
            # Global mode preserves the historical union budget.  Operation-quota
            # mode reserves clone/split slots first and ranks within each operation.
            candidates = (grads.reshape(-1) >= threshold) & ~torch.isnan(self.model.get_scaling.max(1).values)
            operations = getattr(self.model, 'density_operations', {})
            small = self.model.get_scaling.max(1).values <= self.model.percent_dense * self.training_config.get('sigma_extent', 2)
            clone_candidates = candidates & small if operations.get('clone', True) else torch.zeros_like(candidates)
            split_candidates = candidates & ~small if operations.get('split', True) else torch.zeros_like(candidates)
            if self.config.density_budget_mode == 'operation_quota':
                allowed = self.gate.filter_operations(clone_candidates, split_candidates, self.iteration)
            else:
                allowed = self.gate.filter(clone_candidates | split_candidates, self.iteration)
            self.planned_densify_ids = self.tracker.data['gaussian_id'][allowed].clone()

    def end_densification(self):
        if self.config.phase >= 3 and self.gate.last_budget is not None:
            stats = self.model.last_density_stats
            # The model's standard split replaces one parent with two children.
            # Validate before-pruning count as well as final count, so a large
            # birth/prune exchange cannot masquerade as limited growth.
            net_added = stats['clone_added'] + stats['split_parents']
            pre_prune_count = stats['count_before'] + net_added
            budget = self.gate.last_budget
            if self.config.growth_budget_enabled or self.config.regional_budget_enabled:
                if net_added > budget['allowed_net_add'] or pre_prune_count > budget['scheduled_cap']:
                    raise RuntimeError('Densification violated the scheduled cap or event growth limit')
            self.last_growth_event = dict(event='growth_budget', iteration=self.iteration,
                completed_steps=self.iteration + 1, growth_limited=self.config.growth_budget_enabled,
                **budget, net_added=net_added, created=stats['clone_added'] + 2 * stats['split_parents'],
                pruned=stats['pruned'], count_after=stats['count_after'], pre_prune_count=pre_prune_count)
            # Existing non-ablation training keeps its historical logging volume.
            if self.training_config.get('ablation_diagnostics') or self.config.growth_budget_enabled or self.config.regional_budget_enabled:
                self.logger.event(self.last_growth_event)
        self.planned_densify_ids = None

    def regional_birth_due(self, iteration):
        c = self.config
        return (c.regional_birth_enabled and c.regional_start_iter <= iteration < c.regional_stop_iter
                and iteration % self.training_config['densification_interval'] == 0
                and iteration < self.densify_until(self.training_config['densify_until_iter']))

    def regional_admission(self, grid, projector, observed_projections):
        if self.regional_birth_due(self.iteration):
            from .regional_allocation import admit_regional_gaussians
            event = admit_regional_gaussians(self, grid, projector, observed_projections)
            self.last_regional_event = event
            self.logger.event(event)
            from .budgeted_allocation import due, transport
            if due(self.config,self.iteration):
                self.enforce_full_budget()
                self.logger.event(transport(self,grid,projector,observed_projections))
            return event

    def full_budget_active(self, iteration):
        return self.config.full_budget_enabled and iteration + 1 >= self.config.full_budget_start_step

    def enforce_full_budget(self):
        if self.full_budget_active(self.iteration):
            from .full_budget import fill_budget
            event = fill_budget(self)
            if event is not None:
                self.last_full_budget_event = event
                self.logger.event(event)
            if len(self.model.get_xyz) != int(self.training_config['max_gaussians']):
                raise RuntimeError('Actual Gaussian count must equal max_gaussians in full-budget mode')
        self.full_budget_candidate_ids = None

    @property
    def strict_budget(self):
        return self.config.phase >= 3

    def densify_until(self, baseline_until):
        if self.config.phase < 3:
            return baseline_until
        return min(self.training_config['densify_until_iter'], self.config.densify_stop_iter)

    def needs_snapshot(self, iteration):
        scheduled = self.config.phase >= 4 and iteration in self.config.semantic_update_iters
        structural = (self.config.phase >= 8 and self.config.confidence_enabled
                      and iteration >= self.config.structural_start_iter
                      and iteration % self.config.confidence_eval_interval == 0)
        return scheduled or structural

    def on_iteration_begin(self, iteration, grid=None):
        self.iteration = iteration
        # Also covers first activation and resuming an older underfilled model.
        self.enforce_full_budget()
        if grid is not None and self.needs_snapshot(iteration):
            from .volume_snapshot import capture_volume, save_snapshot
            volume = capture_volume(self.model, grid, tuple(self.config.snapshot_shape))
            directory = self.output_directory / f"iter_{iteration:06d}"
            self.current_volume = volume
            if iteration == self.config.regularization_start_iter:
                self.regularizer_reference = volume
            if self.config.phase >= 8:
                from .gaussian_confidence import structural_volume
                self.structure_volume = structural_volume(volume, self.config)
            if iteration in self.config.semantic_update_iters:
                save_snapshot(volume, directory, iteration)
                if self.config.save_debug:
                    import numpy as np
                    positions = self.model.get_xyz.detach().cpu().numpy()
                    rng = np.random.default_rng(self.config.seed + iteration)
                    ids = rng.choice(len(positions), min(len(positions), self.config.debug_point_limit), replace=False)
                    np.save(directory / 'gaussian_positions_sample.npy', positions[ids], allow_pickle=False)
                if self.config.phase >= 5 and self.config.semantic_enabled:
                    if self.config.preserve_semantic_rng:
                        from .checkpoint import capture_rng, restore_rng
                        state = capture_rng()
                        try:
                            self.maybe_update_semantics(volume, directory)
                        finally:
                            restore_rng(state)
                    else:
                        self.maybe_update_semantics(volume, directory)

    def maybe_update_semantics(self, volume, directory):
        from .slice_sampler import sample_slices
        slices = sample_slices(volume, self.training_config['data'], self.training_config['num_proj'],
            self.config, directory / 'slices' if self.config.save_debug or self.config.model_python else None)
        if self.config.tissue_patch_selection == 'kernel_demand':
            if self.query_observations is None:
                raise RuntimeError('Bind observed projections before requesting kernel-demand semantics')
            from .kernel_allocation import kernel_candidates, attach_query_demand
            candidates = kernel_candidates(self, *self.query_observations)
            slices = attach_query_demand(slices, candidates, self.config)
            del candidates
        (directory / 'slices').mkdir(parents=True, exist_ok=True)
        if self.config.phase < 6:
            return
        inference_summary = None
        diagnostics_written = False
        try:
            from .inference_lock import medgemma_inference_slot
            from .localization_diagnostics import save_results
            def produce():
                nonlocal inference_summary, diagnostics_written
                with medgemma_inference_slot(self.config) as slot:
                    self.logger.event(dict(event='medgemma_inference_slot', iteration=self.iteration, **slot))
                    result = self._run_medgemma(slices, directory)
                # Acceptance may raise; raw answers must be written FIRST.
                inference_summary = save_results(directory, result)
                diagnostics_written = True
                self.logger.event(dict(event='semantic_inference_result', iteration=self.iteration,
                                       **inference_summary))
                return result
            if self.config.semantic_reference_cache:
                from .semantic_reference import shared_reference
                results = shared_reference(self, volume, produce)
                # Every fork uses the exact same reference pixels for edge
                # weights and gradient calibration, not its own render noise.
                import numpy as np
                self.regularizer_reference = torch.from_numpy(np.load(
                    Path(self.config.semantic_reference_cache).with_suffix('.volume.npy'), allow_pickle=False))
            else:
                results = produce()
            if not diagnostics_written:
                inference_summary = save_results(directory, results)
            for result in results:
                meta = result['metadata']
                path = directory / 'slices' / f"{meta['axis']}_{meta['slice_index']:04d}.json"
                path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            if not any(r['status'] == 'ok' for r in results):
                raise ValueError('All slices failed; retaining last valid semantic map')
            if self.config.phase >= 7:
                from .semantic_volume import build_semantic_volume
                import numpy as np
                self.semantic_volume, self.importance_volume = build_semantic_volume(results, volume.shape, self.config)
                if self.config.semantic_task == 'tissue_grid':
                    from dataclasses import replace
                    from .tissue_prior import build_tissue_volume, prepare_tissue_support
                    reference = self.regularizer_reference if self.regularizer_reference is not None else volume
                    self.tissue_volume = prepare_tissue_support(reference.cpu(),
                        build_tissue_volume(results, volume.shape, self.config),
                        replace(self.config, regularization_mode='tissue'),
                        require_both=self.config.tissue_prior_use != 'allocation')
                    self.semantic_volume = self.tissue_volume.max(0).values
                    self.importance_volume = self.semantic_volume.clone()
                    np.save(directory / 'tissue_volume.npy', self.tissue_volume.numpy(), allow_pickle=False)
                    self.logger.event(dict(event='tissue_prior', iteration=self.iteration,
                        class_order=['bone', 'soft_tissue'],
                        use=self.config.tissue_prior_use,
                        coverage=[float((v>0).float().mean()) for v in self.tissue_volume],
                        unknown_fraction=float((self.semantic_volume==0).float().mean()),
                        meaning='coarse_consensus_cells_not_voxel_segmentation'))
                if self.config.regional_budget_enabled and not (self.semantic_volume > 0).any():
                    raise ValueError('Regional semantic reference has zero anatomical support')
                np.save(directory / 'semantic_volume.npy', self.semantic_volume.numpy(), allow_pickle=False)
                np.save(directory / 'importance_volume.npy', self.importance_volume.numpy(), allow_pickle=False)
                self.last_semantic_update_iter = self.iteration
                rois = [roi for result in results if result.get('status') == 'ok' for roi in result.get('rois', [])]
                raw_rois = [roi for result in results if result.get('status') == 'ok'
                            for roi in result.get('raw_rois', result.get('rois', []))]
                rejected_rois = [item for result in results if result.get('status') == 'ok'
                                 for item in result.get('rejected_rois', [])]
                labels = {}
                for roi in rois:
                    name = roi.get('structure_name', '').strip().casefold()
                    labels[name] = labels.get(name, 0) + 1
                self.logger.event(dict(event='semantic_update', iteration=self.iteration,
                    slices=len(results), parsed_slices=sum(r.get('status') == 'ok' for r in results),
                    raw_roi_count=len(raw_rois), roi_count=len(rois), rejected_roi_count=len(rejected_rois),
                    accepted_structure_counts=labels, semantic_input_mode=self.config.semantic_input_mode,
                    semantic_axis_mode=self.config.semantic_axis_mode, semantic_fusion=self.config.semantic_fusion,
                    full_frame_raw_rois=sum(r.get('bbox_2d') == [0, 0, 1000, 1000] for r in raw_rois),
                    full_frame_rois=sum(r.get('bbox_2d') == [0, 0, 1000, 1000] for r in rois),
                    low_confidence_rois=sum(r.get('confidence', 0) <= .3 for r in rois),
                    semantic_nonzero_fraction=float((self.semantic_volume > 0).float().mean())))
        except (RuntimeError, OSError, ValueError, TypeError, ImportError, subprocess.TimeoutExpired) as exc:
            (directory / 'semantic_error.json').write_text(json.dumps(
                dict(error=str(exc), inference_summary=inference_summary), ensure_ascii=False, indent=2), encoding='utf-8')
            warnings.warn(f'MedGemma update skipped at {self.iteration}: {exc}')
            if self.config.regional_budget_enabled and self.config.semantic_enabled:
                raise RuntimeError('Semantic experiment requires a valid prior; inspect '
                    f'{directory / "medgemma_raw.json"} and {directory / "semantic_error.json"}') from exc

    def _run_medgemma(self, slices, directory):
        gc.collect()
        if torch.cuda.is_available():
            # A separate inference process cannot reuse this process's cached allocator blocks.
            torch.cuda.empty_cache()
        if self.config.model_python:
            request = dict(config=self.config.to_dict(), slices=[dict(metadata=r['metadata'],
                path=str((directory / 'slices' / r['metadata']['image_file']).resolve()),
                single_patch_display_path=(str((directory / 'slices' / r['metadata']['single_patch_display_file']).resolve())
                    if 'single_patch_display_file' in r['metadata'] else None),
                context_paths=[str((directory / 'slices' / name).resolve())
                               for name in r['metadata'].get('context_image_files', [r['metadata']['image_file']])])
                for r in slices])
            request_path, response_path = directory / 'request.json', directory / 'response.json'
            request_path.write_text(json.dumps(request), encoding='utf-8')
            command = [self.config.model_python, '-m', 'med_guidance.localizer_worker',
                       '--request', str(request_path.resolve()), '--response', str(response_path.resolve())]
            with (directory / 'localizer.log').open('w', encoding='utf-8') as log:
                completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                    env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                    stdout=log, stderr=subprocess.STDOUT, timeout=self.config.inference_timeout)
            if completed.returncode != 0 or not response_path.is_file():
                raise RuntimeError(f"MedGemma worker exited {completed.returncode}; see localizer.log")
            return json.loads(response_path.read_text(encoding='utf-8'))
        from .medgemma_localizer import MedGemmaLocalizer
        if self.localizer is None:
            self.localizer = MedGemmaLocalizer(self.config)
        return self.localizer.infer_slices(slices)

    def update_tracker(self):
        self.tracker.update(self.model.get_xyz, self.iteration, self.model._xyz.grad)
        c = self.config
        if c.phase >= 8 and c.confidence_enabled and self.iteration >= c.confidence_start_iter and self.iteration % c.confidence_eval_interval == 0:
            from .gaussian_confidence import evaluate_confidence
            evaluate_confidence(self.tracker, self.model.get_xyz.detach(), self.structure_volume,
                                self.semantic_volume, self.importance_volume, c, self.iteration)

    def regularization_loss(self, volume, projector, observed):
        support = self.tissue_volume if self.config.regularization_mode.startswith('tissue') else self.semantic_volume
        return self.regularizer.loss(volume, self.regularizer_reference, support,
                                     projector, observed, self.iteration, self.logger)

    def on_iteration_end(self):
        if self.reallocator.due(self.iteration) and self.current_volume is not None:
            event = self.reallocator.recycle(self.model, self.tracker, self.iteration,
                                            self.current_volume, self.structure_volume, self.semantic_volume)
            self.recycle_history.append(event)
            self.logger.event(event)
            for name in ('recycle_candidates', 'actual_recycled_count'):
                self.recycle_counts[name] += event[name]
        # Fill AFTER pruning/regional admission, before metrics/checkpoints.
        self.enforce_full_budget()
        if (self.iteration + 1) % self.training_config['log_iter'] == 0:
            self.recycle_counts['gaussian_count_after_recycle'] = len(self.tracker)
            self.logger.metrics(self.tracker, self.config, self.iteration,
                                self.gate.pop_counters(), self.recycle_counts)
            self.recycle_counts = dict(recycle_candidates=0, actual_recycled_count=0,
                                       gaussian_count_after_recycle=len(self.tracker))

    def on_append(self, positions):
        self.tracker.append(positions, self.iteration)

    def on_prune(self, keep):
        self.tracker.prune(keep)
