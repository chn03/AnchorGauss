import ast
import hashlib
import json
from pathlib import Path
import pytest
import torch
from model_harness import load_model_class, make_model, populate_adam

ROOT = Path(__file__).resolve().parents[1]


def original_root():
    candidates = (ROOT.parent, ROOT.parent / '3DGR-CT')
    for path in candidates:
        if (path/'train_ct_recon.py').exists():
            return path
    pytest.skip('Original checkout unavailable for live disabled-branch comparison')


def test_disabled_model_matches_original_clone_split_prune_and_adam(monkeypatch):
    source = original_root()
    old_cls = load_model_class(monkeypatch, source/'models'/'gaussian_model.py')
    new_cls = load_model_class(monkeypatch)
    # Original model hardcodes CUDA for allocation. Map allocations to CPU in this test only.
    zeros = torch.zeros
    def cpu_zeros(*args, **kwargs):
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return zeros(*args, **kwargs)
    monkeypatch.setattr(torch, 'zeros', cpu_zeros)
    models = [make_model(cls) for cls in (old_cls, new_cls)]
    for model in models:
        populate_adam(model)
        with torch.no_grad():
            model._scaling[3:] = -2.
        model._xyz.grad = torch.ones_like(model._xyz)
        torch.manual_seed(2026)
        with torch.no_grad():
            model.densify_and_prune(1e-5, .0001, 2)
    old,new = models
    for name in ('_xyz','_scaling','_intensity','_rotation'):
        assert torch.equal(getattr(old,name), getattr(new,name))
    for old_group,new_group in zip(old.optimizer.param_groups,new.optimizer.param_groups):
        old_state = old.optimizer.state[old_group['params'][0]]
        new_state = new.optimizer.state[new_group['params'][0]]
        for key in old_state:
            assert torch.equal(old_state[key], new_state[key])


def test_projection_loss_and_renderer_sources_unchanged():
    source = original_root()
    def loss_assignments(path):
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        return [ast.dump(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and isinstance(node.value, (ast.Call, ast.BinOp))
                and any(isinstance(t, ast.Name) and t.id in ('loss','low_loss','full_loss') for t in node.targets)
                and not any(isinstance(child, ast.Name) and child.id == 'regularization_loss'
                            for child in ast.walk(node.value))]
    assert loss_assignments(source/'train_ct_recon.py') == loss_assignments(ROOT/'train_ct_recon.py')
    manifest = json.loads((ROOT/'docs/phase1/baseline_manifest.json').read_text(encoding='utf-8'))
    for file in manifest['files']:
        if file['path'] in ('ct_geometry_projector.py','data.py','utils.py','gs_utils/Compute_intensity.py','gs_utils/discretize_grid.cu'):
            assert hashlib.sha256((ROOT/file['path']).read_bytes()).hexdigest() == file['sha256']
