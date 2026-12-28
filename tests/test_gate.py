import pytest
import torch
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.gaussian_tracker import GaussianTracker
from med_guidance.densify_gate import DensifyGate


def test_probation_boundary_and_original_candidate_mask():
    cfg = GuidanceConfig(enabled=True, phase=3, gate_start_iter=0)
    tracker = GaussianTracker(torch.zeros(3, 3), iteration=100)
    gate = DensifyGate(cfg, tracker, 20)
    candidates = torch.tensor([True, False, True])
    assert not gate.filter(candidates, 399).any()
    assert torch.equal(gate.filter(candidates, 400), candidates)


def test_budget_prefers_priority_and_never_exceeds_cap():
    cfg = GuidanceConfig(enabled=True, phase=3, gate_start_iter=6000)
    tracker = GaussianTracker(torch.zeros(4, 3))
    tracker.data['allocation_priority'][:] = torch.tensor([0.1, 0.9, 0.3, 0.8])
    gate = DensifyGate(cfg, tracker, 5)
    assert gate.filter(torch.ones(4, dtype=torch.bool), 0).tolist() == [False, True, False, False]
    assert not gate.filter(torch.ones(4, dtype=torch.bool), 0, cost=2).any()


def test_confidence_gate_and_ablation_switch():
    cfg = GuidanceConfig(enabled=True, phase=9, gate_start_iter=0)
    tracker = GaussianTracker(torch.zeros(3, 3))
    tracker.data['confidence_initialized'].fill_(True)
    tracker.data['confidence_score'][:] = torch.tensor([.54, .55, .99])
    gate = DensifyGate(cfg, tracker, 20)
    candidates = torch.tensor([True, True, False])
    assert gate.filter(candidates, 300).tolist() == [False, True, False]
    cfg.use_confidence_gate = False
    assert torch.equal(gate.filter(candidates, 300), candidates)


def test_operation_quota_isolates_clone_and_split_priority():
    positions = torch.zeros(8, 3)
    clone = torch.tensor([True, True, True, True, False, False, False, False])
    split = ~clone
    outputs = {}
    for name, clone_priority, split_priority in (
            ('stable', False, False),
            ('clone_only', True, False),
            ('split_only', False, True),
            ('both', True, True)):
        tracker = GaussianTracker(positions)
        tracker.data['allocation_priority'][:] = torch.tensor([1., 2., 3., 4., 1., 2., 3., 4.])
        cfg = GuidanceConfig(enabled=True, phase=3, probation_enabled=False,
                             density_budget_mode='operation_quota',
                             clone_budget_priority_enabled=clone_priority,
                             split_budget_priority_enabled=split_priority)
        gate = DensifyGate(cfg, tracker, max_gaussians=12)
        selected = gate.filter_operations(clone, split, iteration=0)
        outputs[name] = selected.nonzero(as_tuple=True)[0].tolist()
        assert int(selected.sum()) == 4
        assert gate.counters['clone_selected'] == 2
        assert gate.counters['split_selected'] == 2
        assert gate.counters['densify_rejected_by_budget'] == 4
        assert gate.counters['clone_priority_changed_selection'] == (2 if clone_priority else 0)
        assert gate.counters['split_priority_changed_selection'] == (2 if split_priority else 0)
    assert outputs == {
        'stable': [0, 1, 4, 5],
        'clone_only': [2, 3, 4, 5],
        'split_only': [0, 1, 6, 7],
        'both': [2, 3, 6, 7],
    }


def test_operation_quota_uses_largest_remainder_without_exceeding_cap():
    cfg = GuidanceConfig(enabled=True, phase=3, probation_enabled=False,
                         density_budget_mode='operation_quota')
    tracker = GaussianTracker(torch.zeros(7, 3))
    tracker.data['allocation_priority'][:] = torch.arange(7, dtype=torch.float32)
    gate = DensifyGate(cfg, tracker, max_gaussians=10)
    clone = torch.tensor([True, True, True, True, True, False, False])
    split = ~clone
    selected = gate.filter_operations(clone, split, iteration=0)
    # Three slots are split proportionally 5:2 -> 2 clone and 1 split.
    assert selected.nonzero(as_tuple=True)[0].tolist() == [3, 4, 6]
    assert int(selected.sum()) + len(tracker) == 10


def test_rejects_unknown_density_budget_mode():
    try:
        GuidanceConfig.from_dict({'enabled': True, 'density_budget_mode': 'unknown'})
    except ValueError as error:
        assert 'density_budget_mode' in str(error)
    else:
        raise AssertionError('invalid density budget mode was accepted')


def test_split_quota_scale_caps_split_and_reassigns_rows_to_clone():
    tracker = GaussianTracker(torch.zeros(10, 3))
    cfg = GuidanceConfig(enabled=True, phase=3, probation_enabled=False,
                         density_budget_mode='operation_quota',
                         split_quota_scale=0.5,
                         clone_budget_priority_enabled=False,
                         split_budget_priority_enabled=False)
    gate = DensifyGate(cfg, tracker, max_gaussians=16)
    clone = torch.tensor([True] * 5 + [False] * 5)
    selected = gate.filter_operations(clone, ~clone, iteration=0)
    # The proportional 3/3 quota becomes 5 clone + floor(3*0.5)=1 split.
    assert selected.nonzero(as_tuple=True)[0].tolist() == [0, 1, 2, 3, 4, 5]
    assert gate.counters['clone_selected'] == 5
    assert gate.counters['split_selected'] == 1


@pytest.mark.parametrize('value', [-0.01, 1.01])
def test_rejects_invalid_split_quota_scale(value):
    with pytest.raises(ValueError, match='split_quota_scale'):
        GuidanceConfig.from_dict({'enabled': True, 'split_quota_scale': value})


@pytest.mark.parametrize('field,value', [
    ('inference_slots_per_gpu', 0),
    ('inference_lock_timeout', 0),
    ('inference_lock_poll_sec', 0),
])
def test_rejects_invalid_medgemma_inference_lock_settings(field, value):
    with pytest.raises(ValueError, match='inference lock'):
        GuidanceConfig.from_dict({'enabled': True, field: value})
