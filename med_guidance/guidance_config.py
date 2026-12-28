from dataclasses import asdict, dataclass, fields
from typing import Tuple


@dataclass
class GuidanceConfig:
    enabled: bool = False
    phase: int = 12
    model_path: str = "/home/chn/3dgr_medgemma_reallocation/models/medgemma-1.5-4b-it/"
    semantic_enabled: bool = True
    # Independent ablation switches. Defaults preserve existing B0-B6 behavior.
    semantic_in_confidence: bool = True
    semantic_in_priority: bool = True
    # Independent allocation-score ablations. Defaults preserve prior runs.
    temporal_priority_enabled: bool = True
    structural_priority_enabled: bool = True
    budget_priority_enabled: bool = True
    # ``global`` preserves the existing B0-B6/A0-A9 behavior.  The operation
    # mode first reserves proportional clone/split slots, then ranks each
    # operation independently so one operation cannot consume the other's
    # quota.
    density_budget_mode: str = "global"  # or operation_quota
    clone_budget_priority_enabled: bool = True
    split_budget_priority_enabled: bool = True
    # Scale only the split share produced by operation_quota. Freed rows go to
    # clone. A value of 0 disables split admission without changing the model's
    # density operation switches; 1 preserves the proportional quota.
    split_quota_scale: float = 1.0
    # Opt-in limits, applied before either clone or split. Empty/default
    # settings preserve all previously prepared experiments.
    growth_budget_enabled: bool = False
    growth_budget_knots: Tuple[Tuple[int, int], ...] = ()
    growth_max_add_per_event: int = 0
    preserve_semantic_rng: bool = False
    # Exact live row count, not just a ceiling. Uses completed-step numbering.
    full_budget_enabled: bool = False
    full_budget_start_step: int = 3000
    # Opt-in fixed-count transport; distinct from historical confidence recycling.
    allocation_mode: str = "off"  # off / physical / semantic / shuffled
    allocation_operator: str = "legacy_reset"  # or local_kernel: xyz only, preserve shape/mass/Adam
    allocation_step_voxels: float = 1.0
    allocation_match_semantic_dose: bool = False  # equal feasible true/shuffled replacements at this state
    allocation_start_iter: int = 5000
    allocation_stop_iter: int = 6000
    allocation_interval: int = 100
    allocation_max_slots: int = 1000
    allocation_min_age: int = 300
    allocation_cooldown: int = 500
    # Optional regional admission experiment. Old configurations are unchanged.
    regional_budget_enabled: bool = False
    regional_birth_enabled: bool = False
    regional_semantic_mode: str = "none"  # none / true / shuffled
    regional_start_iter: int = 3000
    regional_stop_iter: int = 6000
    regional_reserve_fraction: float = 0.10
    regional_max_add: int = 1000
    regional_bins: int = 4
    regional_cell_size: int = 4
    regional_semantic_weight: float = 2.0
    # ``regional_quota`` preserves the published F/P experiments.  The
    # physical_tiebreak strategy first forms a high-demand candidate pool and
    # lets semantics replace only a bounded fraction of physical selections.
    regional_semantic_strategy: str = "regional_quota"  # or physical_tiebreak
    regional_semantic_fraction: float = 1.0
    regional_semantic_pool_factor: float = 1.0
    regional_sigma_voxels: float = 1.0
    regional_max_intensity: float = 0.05
    semantic_allow_lowres_snapshot: bool = False
    semantic_fusion: str = "tent_mean"  # tent_mean / plateau_max / axial_consensus_boundary
    semantic_reference_cache: str = ""  # shared, frozen trained-reconstruction prior
    semantic_reference_late_fork: bool = False
    model_python: str = ""  # Optional separate MedGemma environment executable.
    medgemma_device: str = "cuda:0"
    model_dtype: str = "bfloat16"
    model_lifecycle: str = "load_on_demand"  # or cpu_offload / resident
    # Training processes may remain highly concurrent, while only this many
    # MedGemma models may occupy one physical GPU at a time.
    inference_slots_per_gpu: int = 2
    inference_lock_dir: str = "/tmp/3dgr_medgemma_inference_locks"
    inference_lock_timeout: int = 7200
    inference_lock_poll_sec: float = 0.25
    max_new_tokens: int = 1024
    inference_timeout: int = 1800
    slice_stride: int = 16
    model_input_size: Tuple[int, int] = (448, 448)
    normalization_percentiles: Tuple[float, float] = (0.5, 99.5)
    # Legacy behavior is retained unless the adapter experiment opts in.
    # Relative multicontrast never claims HU calibration: all channels are
    # computed from the frozen reconstructed volume itself.
    semantic_input_mode: str = "legacy_grayscale"  # or relative_multicontrast
    semantic_axis_mode: str = "three_plane"  # or axial_context
    semantic_context_radius: int = 0
    relative_foreground_threshold: float = 0.05
    relative_soft_percentiles: Tuple[float, float] = (10.0, 70.0)
    relative_dense_percentiles: Tuple[float, float] = (70.0, 99.0)
    semantic_allowed_structures: Tuple[str, ...] = ()
    semantic_task: str = "organ_rois"  # or tissue_grid; old suites are unchanged
    tissue_grid_size: int = 8
    tissue_query_mode: str = "global_grid"  # patch_batches / single_patch; positions assigned by code
    single_patch_display: str = "wide"  # full_range preserves high values from the float reconstruction
    tissue_prior_use: str = "regularization"  # allocation: any confirmed tissue, unknown stays neutral
    tissue_patch_max_cells: int = 16
    tissue_patch_batch_size: int = 4
    tissue_patch_min_foreground: float = 0.25
    tissue_patch_selection: str = "mean_stratified"  # or tail_diverse; a query rule, not a tissue label
    tissue_regularization_strength: float = 0.25
    semantic_min_adjacent_support: int = 1
    semantic_boundary_width: int = 2
    semantic_consensus_min_iou: float = 0.1
    # Opt-in continuous reconstruction constraint. All arms use the same
    # gradient calibration, independent of the selected spatial weight map.
    regularization_mode: str = "none"  # none / uniform / structure / semantic / shuffled
    regularization_start_iter: int = 5000
    regularization_gradient_fraction: float = 0.1
    regularization_edge_strength: float = 0.75
    regularization_ramp_iters: int = 200
    semantic_update_iters: Tuple[int, ...] = (6000, 9000, 12000)
    snapshot_shape: Tuple[int, int, int] = (128, 128, 128)
    semantic_plane_radius: float = 16.0
    semantic_peak: float = 0.95
    semantic_weight: float = 0.2
    roi_min_confidence: float = 0.5
    roi_min_importance: float = 0.0
    roi_max_area_fraction: float = 0.8
    roi_reject_categories: Tuple[str, ...] = ("artifact", "unknown")
    structure_weight: float = 0.35
    confidence_enabled: bool = True
    confidence_start_iter: int = 3000
    confidence_eval_interval: int = 100
    structural_start_iter: int = 6000
    gate_start_iter: int = 6000
    probation_enabled: bool = True
    probation_iters: int = 300
    confirm_threshold: float = 0.55
    recycle_threshold: float = 0.25
    uncertain_patience: int = 300
    use_confidence_gate: bool = True
    temporal_weight: float = 0.45
    structural_confidence_weight: float = 0.35
    semantic_confidence_weight: float = 0.20
    tracker_ema_decay: float = 0.95
    confidence_ema_decay: float = 0.8
    stability_scale: float = 0.002
    normalization_quantile: float = 0.95
    epsilon: float = 1e-8
    recycle_enabled: bool = True
    recycle_mode: str = "semantic_structural"
    recycle_start_iter: int = 6500
    recycle_stop_iter: int = 13500  # exclusive
    recycle_interval: int = 500
    recycle_ratio: float = 0.01
    recycle_cooldown: int = 500
    max_recycle_count: int = 3
    recycle_min_age: int = 500
    recycle_priority_threshold: float = 0.25
    target_min_structure: float = 0.05
    target_min_semantic: float = 0.05
    target_jitter_voxels: float = 0.25
    recycle_scale: float = 0.01
    recycle_intensity_factor: float = 0.25
    recycle_intensity_floor: float = 0.001
    semantic_decay_start: int = 12000
    semantic_decay_factor: float = 0.5
    densify_stop_iter: int = 13500
    checkpoint_interval: int = 500
    save_debug: bool = True
    debug_point_limit: int = 10000
    seed: int = 2026

    @classmethod
    def from_dict(cls, values=None):
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown med_guidance keys: {sorted(unknown)}")
        result = cls(**values)
        if not result.enabled:
            return result
        for key in ("slice_stride", "confidence_eval_interval", "recycle_interval", "checkpoint_interval", "max_new_tokens"):
            if getattr(result, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if result.inference_slots_per_gpu <= 0 or result.inference_lock_timeout <= 0 or result.inference_lock_poll_sec <= 0:
            raise ValueError("MedGemma inference lock settings must be positive")
        if not result.inference_lock_dir.strip():
            raise ValueError("inference_lock_dir cannot be empty")
        if not 2 <= result.phase <= 12:
            raise ValueError("phase must be 2..12; use enabled=false for baseline")
        if result.full_budget_enabled:
            if result.phase < 3 or result.growth_budget_enabled or result.recycle_enabled:
                raise ValueError('Full budget requires phase >= 3, no growth ramp and no recycling')
            if type(result.full_budget_start_step) is not int or result.full_budget_start_step < 1:
                raise ValueError('full_budget_start_step must be a positive completed-step integer')
        if result.semantic_fusion not in ('tent_mean', 'plateau_max', 'axial_consensus_boundary', 'axial_consensus_support', 'tissue_grid'):
            raise ValueError('Unknown semantic_fusion')
        if result.semantic_input_mode not in ('legacy_grayscale', 'relative_multicontrast'):
            raise ValueError('Unknown semantic_input_mode')
        if result.semantic_axis_mode not in ('three_plane', 'axial_context'):
            raise ValueError('Unknown semantic_axis_mode')
        if result.semantic_axis_mode == 'axial_context' and result.semantic_context_radius < 1:
            raise ValueError('axial_context requires semantic_context_radius >= 1')
        if result.semantic_axis_mode == 'axial_context' and not result.semantic_allowed_structures:
            raise ValueError('axial_context requires a closed semantic_allowed_structures vocabulary')
        if result.semantic_fusion in ('axial_consensus_boundary', 'axial_consensus_support'):
            if result.semantic_axis_mode != 'axial_context' or result.semantic_min_adjacent_support < 2:
                raise ValueError('Axial consensus requires axial context and at least two adjacent observations')
        if type(result.semantic_context_radius) is not int or result.semantic_context_radius < 0:
            raise ValueError('semantic_context_radius must be a nonnegative integer')
        if type(result.semantic_min_adjacent_support) is not int or result.semantic_min_adjacent_support < 1:
            raise ValueError('semantic_min_adjacent_support must be a positive integer')
        if type(result.semantic_boundary_width) is not int or result.semantic_boundary_width < 1:
            raise ValueError('semantic_boundary_width must be a positive integer')
        if not 0 <= result.relative_foreground_threshold < 1:
            raise ValueError('relative_foreground_threshold must be in [0,1)')
        for key in ('relative_soft_percentiles', 'relative_dense_percentiles'):
            low, high = getattr(result, key)
            if not 0 <= low < high <= 100:
                raise ValueError(f'Invalid {key}')
        if any(not isinstance(value, str) or not value.strip() for value in result.semantic_allowed_structures):
            raise ValueError('semantic_allowed_structures must contain nonempty strings')
        if len({value.strip().casefold() for value in result.semantic_allowed_structures}) != len(result.semantic_allowed_structures):
            raise ValueError('semantic_allowed_structures must be unique ignoring case')
        if not 0 < result.semantic_consensus_min_iou <= 1:
            raise ValueError('semantic_consensus_min_iou must be in (0,1]')
        if result.semantic_task not in ('organ_rois', 'tissue_grid'):
            raise ValueError('Unknown semantic_task')
        if type(result.tissue_grid_size) is not int or not 2 <= result.tissue_grid_size <= 16:
            raise ValueError('tissue_grid_size must be an integer in [2,16]')
        if result.tissue_query_mode not in ('global_grid', 'patch_batches', 'single_patch'):
            raise ValueError('Unknown tissue_query_mode')
        if result.single_patch_display not in ('wide','full_range'):
            raise ValueError('Unknown single_patch_display')
        if result.single_patch_display != 'wide' and result.tissue_query_mode != 'single_patch':
            raise ValueError('Full-range local display requires single_patch queries')
        if result.tissue_prior_use not in ('regularization','allocation'):
            raise ValueError('Unknown tissue_prior_use')
        if result.tissue_prior_use == 'allocation':
            if (result.semantic_task != 'tissue_grid' or result.regularization_mode != 'none'
                    or result.semantic_in_priority or result.semantic_in_confidence
                    or result.regional_semantic_mode != 'none'):
                raise ValueError('Allocation support requires tissue labels and one allocation-only semantic entry')
        if result.allocation_mode not in ('off','physical','semantic','shuffled'):
            raise ValueError('Unknown allocation_mode')
        if result.allocation_operator not in ('legacy_reset', 'local_kernel'):
            raise ValueError('Unknown allocation_operator')
        if not 0 < result.allocation_step_voxels <= 1:
            raise ValueError('allocation_step_voxels must be in (0,1]')
        if result.allocation_mode != 'off':
            if (not result.full_budget_enabled or not result.regional_birth_enabled
                    or result.recycle_enabled or result.regularization_mode != 'none'
                    or result.semantic_in_priority or result.semantic_in_confidence
                    or result.regional_semantic_mode != 'none'):
                raise ValueError('Transport requires full budget, physical regional births and no other semantic/TV/recycling entry')
            if not result.regional_start_iter <= result.allocation_start_iter < result.allocation_stop_iter <= result.regional_stop_iter:
                raise ValueError('Allocation window must be inside the regional window')
            if result.full_budget_start_step > result.allocation_start_iter + 1:
                raise ValueError('Allocation must start after exact-budget activation')
            for key in ('allocation_start_iter','allocation_stop_iter','allocation_interval','allocation_max_slots'):
                if type(getattr(result,key)) is not int or getattr(result,key) < 1:
                    raise ValueError(f'{key} must be a positive integer')
            for key in ('allocation_min_age','allocation_cooldown'):
                if type(getattr(result,key)) is not int or getattr(result,key) < 0:
                    raise ValueError(f'{key} must be a nonnegative integer')
            if result.allocation_mode in ('semantic','shuffled') and (
                    not result.semantic_enabled or result.tissue_prior_use != 'allocation'
                    or not result.semantic_update_iters or min(result.semantic_update_iters) > result.allocation_start_iter):
                raise ValueError('Semantic transport requires anatomical allocation support before its first event')
        for key, limit in (('tissue_patch_max_cells',256), ('tissue_patch_batch_size',16)):
            if type(getattr(result, key)) is not int or not 1 <= getattr(result, key) <= limit:
                raise ValueError(f'{key} must be an integer in [1,{limit}]')
        if not 0 < result.tissue_patch_min_foreground <= 1:
            raise ValueError('tissue_patch_min_foreground must be in (0,1]')
        if result.tissue_patch_selection not in ('mean_stratified', 'tail_diverse', 'kernel_demand'):
            raise ValueError('Unknown tissue_patch_selection')
        if result.tissue_patch_selection == 'kernel_demand' and result.tissue_query_mode != 'single_patch':
            raise ValueError('Kernel-demand queries require single_patch mode')
        if result.tissue_query_mode in ('patch_batches','single_patch') and result.semantic_task != 'tissue_grid':
            raise ValueError('Patch queries require the tissue_grid task')
        if not 0 <= result.tissue_regularization_strength <= 0.5:
            raise ValueError('tissue_regularization_strength must be in [0,0.5]')
        if result.semantic_task == 'tissue_grid':
            if (result.semantic_axis_mode != 'axial_context'
                    or result.semantic_input_mode != 'relative_multicontrast'
                    or result.semantic_fusion != 'tissue_grid'
                    or result.semantic_min_adjacent_support != 2
                    or tuple(result.semantic_allowed_structures) != ('bone', 'soft_tissue')):
                raise ValueError('tissue_grid requires axial multicontrast, tissue fusion, two-center consensus and bone/soft_tissue labels')
        elif result.semantic_fusion == 'tissue_grid':
            raise ValueError('tissue_grid fusion requires the tissue_grid task')
        tissue_modes = ('tissue', 'tissue_swapped', 'tissue_intensity')
        if result.regularization_mode not in ('none', 'uniform', 'structure', 'semantic', 'shuffled') + tissue_modes:
            raise ValueError('Unknown regularization_mode')
        if result.regularization_mode in tissue_modes and result.semantic_task != 'tissue_grid':
            raise ValueError('Tissue regularization requires the tissue_grid task')
        if not 0 < result.regularization_gradient_fraction <= 1 or not 0 <= result.regularization_edge_strength < 1:
            raise ValueError('Invalid regularization strength')
        if result.regularization_start_iter < 0 or result.regularization_ramp_iters < 0:
            raise ValueError('Invalid regularization schedule')
        if result.regularization_mode != 'none':
            if result.regularization_start_iter not in result.semantic_update_iters:
                raise ValueError('Regularization needs a frozen reconstruction at its start iteration')
            if result.regional_semantic_mode != 'none' or result.semantic_in_priority or result.semantic_in_confidence:
                raise ValueError('Regularization experiment must have only one semantic entry point')
        if result.regularization_mode in ('semantic', 'shuffled', 'tissue', 'tissue_swapped') and not result.semantic_enabled:
            raise ValueError('Semantic regularization requires inference')
        if result.semantic_allow_lowres_snapshot and any(i <= 0 for i in result.semantic_update_iters):
            raise ValueError('Semantic snapshots must come from a trained reconstruction, never iteration-zero initialization')
        if result.regional_semantic_mode not in ('none', 'true', 'shuffled'):
            raise ValueError('Unknown regional_semantic_mode')
        if result.regional_budget_enabled:
            if result.phase < 3 or result.growth_budget_enabled or result.recycle_enabled:
                raise ValueError('Regional budget requires phase >= 3, no growth ramp and no recycling')
            if not 0 <= result.regional_reserve_fraction < 1 or (result.regional_reserve_fraction == 0 and not result.full_budget_enabled):
                raise ValueError('regional_reserve_fraction must be in (0,1), or zero in full-budget mode')
            if not 0 < result.regional_start_iter < result.regional_stop_iter:
                raise ValueError('Invalid regional allocation window')
            for key in ('regional_max_add', 'regional_bins', 'regional_cell_size'):
                if type(getattr(result, key)) is not int or getattr(result, key) < 1:
                    raise ValueError(f'{key} must be a positive integer')
            if result.regional_sigma_voxels <= 0 or not 0 < result.regional_max_intensity < 1:
                raise ValueError('Invalid regional Gaussian initialization')
            if not 0 <= result.regional_semantic_weight <= 4:
                raise ValueError('regional_semantic_weight must be in [0,4]')
            if result.regional_semantic_strategy not in ('regional_quota', 'physical_tiebreak'):
                raise ValueError('Unknown regional_semantic_strategy')
            if not 0 <= result.regional_semantic_fraction <= 1:
                raise ValueError('regional_semantic_fraction must be in [0,1]')
            if result.regional_semantic_pool_factor < 1:
                raise ValueError('regional_semantic_pool_factor must be >= 1')
        if result.regional_birth_enabled and not result.regional_budget_enabled:
            raise ValueError('Regional birth requires its shared budget')
        if result.semantic_reference_cache and (not result.regional_budget_enabled
                or len(result.semantic_update_iters) != 1
                or (not result.semantic_reference_late_fork and list(result.semantic_update_iters) != [result.regional_start_iter])
                or not result.regional_start_iter <= result.semantic_update_iters[0] < result.regional_stop_iter):
            raise ValueError('Shared regional reference must be frozen exactly once inside the regional window')
        if result.regional_semantic_mode != 'none':
            if not result.regional_birth_enabled or not result.semantic_enabled:
                raise ValueError('Regional semantic feedback requires regional birth and semantic inference')
            if result.semantic_in_priority or result.semantic_in_confidence:
                raise ValueError('Regional semantic feedback must have only one entry point')
        if result.growth_budget_enabled:
            if result.phase < 3:
                raise ValueError('Growth budget requires phase >= 3')
            if type(result.growth_max_add_per_event) is not int or result.growth_max_add_per_event <= 0:
                raise ValueError('growth_max_add_per_event must be a positive integer')
            knots = result.growth_budget_knots
            if not isinstance(knots, (list, tuple)) or len(knots) < 2:
                raise ValueError('growth_budget_knots requires at least two [iteration, cap] pairs')
            if any(not isinstance(k, (list, tuple)) or len(k) != 2
                   or any(type(v) is not int for v in k) or k[0] < 0 or k[1] < 1 for k in knots):
                raise ValueError('growth_budget_knots must contain nonnegative integer iterations and positive integer caps')
            if knots[0][0] != 0 or any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(knots, knots[1:])):
                raise ValueError('growth_budget_knots must start at 0 with increasing iterations and nondecreasing caps')
        if not 0 <= result.recycle_ratio <= 0.05:
            raise ValueError("recycle_ratio must be within [0, 0.05]")
        for key in ("tracker_ema_decay", "confidence_ema_decay"):
            if not 0 <= getattr(result, key) < 1:
                raise ValueError(f"{key} must be in [0,1)")
        for key in ("confirm_threshold", "recycle_threshold", "semantic_peak", "semantic_decay_factor",
                    "target_min_structure", "target_min_semantic", "normalization_quantile",
                    "roi_min_confidence", "roi_min_importance", "roi_max_area_fraction"):
            if not 0 <= getattr(result, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        if any(not isinstance(value, str) or not value.strip() for value in result.roi_reject_categories):
            raise ValueError("roi_reject_categories must contain nonempty strings")
        if result.recycle_threshold >= result.confirm_threshold:
            raise ValueError("recycle_threshold must be smaller than confirm_threshold")
        if result.stability_scale <= 0 or result.epsilon <= 0 or result.semantic_plane_radius <= 0:
            raise ValueError("scales and epsilon must be positive")
        weights = (result.temporal_weight, result.structural_confidence_weight, result.semantic_confidence_weight)
        if min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("confidence weights must be nonnegative and sum to one")
        if result.recycle_mode not in ("random", "structural", "semantic", "semantic_structural"):
            raise ValueError("Unknown recycle_mode")
        if result.model_lifecycle not in ("load_on_demand", "cpu_offload", "resident"):
            raise ValueError("Unknown model_lifecycle")
        if result.density_budget_mode not in ("global", "operation_quota"):
            raise ValueError("Unknown density_budget_mode")
        if not 0 <= result.split_quota_scale <= 1:
            raise ValueError("split_quota_scale must be within [0,1]")
        if sorted(set(result.semantic_update_iters)) != list(result.semantic_update_iters):
            raise ValueError("semantic_update_iters must be sorted and unique")
        if any(i < 0 for i in result.semantic_update_iters):
            raise ValueError('semantic update iterations cannot be negative')
        for key in ('probation_iters', 'uncertain_patience', 'recycle_cooldown', 'recycle_min_age',
                    'gate_start_iter', 'confidence_start_iter', 'structural_start_iter', 'debug_point_limit'):
            if getattr(result, key) < 0:
                raise ValueError(f'{key} cannot be negative')
        if result.max_recycle_count < 1 or result.recycle_stop_iter <= result.recycle_start_iter:
            raise ValueError('Invalid recycle count limit or time window')
        if result.recycle_scale <= 0 or not 0 < result.recycle_intensity_floor < 1 or result.target_jitter_voxels < 0:
            raise ValueError('Invalid recycle initialization')
        if len(result.snapshot_shape) != 3 or min(result.snapshot_shape) < 2:
            raise ValueError('snapshot_shape must have three dimensions of size >= 2')
        if len(result.model_input_size) != 2 or min(result.model_input_size) <= 0:
            raise ValueError('model_input_size must contain two positive dimensions')
        lo, hi = result.normalization_percentiles
        if not 0 <= lo < hi <= 100:
            raise ValueError('Invalid normalization percentiles')
        if result.model_dtype not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported model_dtype')
        return result

    def to_dict(self):
        return asdict(self)

    def semantic_factor(self, iteration):
        return self.semantic_decay_factor if iteration >= self.semantic_decay_start else 1.0
