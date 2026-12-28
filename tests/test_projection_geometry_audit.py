import torch

from tools.audit_lowres_projection_geometry import phase_coordinate_audit, tensor_metrics


def test_eight_decimated_phases_do_not_share_the_same_full_extent_coordinates():
    axis = torch.linspace(0, 1, 128)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
    rows = phase_coordinate_audit(grid)
    assert len(rows) == 8
    assert {tuple(row['phase']) for row in rows} == {
        (i, j, k) for i in range(2) for j in range(2) for k in range(2)
    }
    expected = 1.0 / 127.0
    assert all(abs(row['max_abs_delta_from_full_extent_grid'] - expected) < 1e-7
               for row in rows)
    assert rows[0]['coordinate_min'] == [0.0, 0.0, 0.0]
    assert rows[-1]['coordinate_max'] == [1.0, 1.0, 1.0]


def test_projection_metric_identity_is_exact():
    value = torch.linspace(0, 1, 24).reshape(2, 3, 4)
    result = tensor_metrics(value, value)
    assert result['mse'] == 0
    assert result['relative_l2'] == 0
    assert abs(result['correlation'] - 1.0) < 1e-6
