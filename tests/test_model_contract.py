from pathlib import Path

import pytest
import torch

from model_harness import load_model_class, make_model
from tools import ablate_architecture as arch


ROOT = Path(__file__).resolve().parents[1]


def test_current_model_contract_passes_but_original_model_is_rejected():
    arch.verify_model_contract(ROOT)
    original = ROOT.parent
    if not (original/'models/gaussian_model.py').is_file():
        pytest.skip('Original model unavailable')
    with pytest.raises(RuntimeError, match='Upload models/gaussian_model.py'):
        arch.verify_model_contract(original)


@pytest.mark.parametrize('broken_part', ['version', 'append_hook', 'empty_statistics'])
def test_contract_rejects_partial_upload_even_with_unchanged_manifest(tmp_path, monkeypatch, broken_part):
    source = (ROOT/'models/gaussian_model.py').read_text(encoding='utf-8')
    if broken_part == 'version':
        source = source.replace('GUIDANCE_API_VERSION = 1', 'GUIDANCE_API_VERSION = 0')
    elif broken_part == 'append_hook':
        source = source.replace('guidance.on_append(new_xyz)', 'pass')
    else:
        start = source.index('        self.last_density_stats = dict(')
        end = source.index('\n\n', start)
        source = source[:start] + '        self.last_density_stats = {}' + source[end:]
    (tmp_path/'models').mkdir()
    (tmp_path/'models/gaussian_model.py').write_text(source, encoding='utf-8')
    monkeypatch.setattr(arch, 'ROOT', tmp_path)
    # Matching file hashes alone would accept this bad deployment.
    manifest = dict(source_sha256={'models/gaussian_model.py': arch.digest(tmp_path/'models/gaussian_model.py')})
    with pytest.raises(RuntimeError, match='Incompatible GaussianModel'):
        arch.verify_suite(tmp_path, manifest)
    with pytest.raises(RuntimeError, match='Incompatible GaussianModel'):
        arch.source_hashes()  # All prepare entry points use this preflight.


def test_baseline_density_statistics_exist_and_are_refreshed_without_manager(monkeypatch):
    model = make_model(load_model_class(monkeypatch))
    assert model.GUIDANCE_API_VERSION == 1 and model.last_density_stats is None
    model._xyz.grad = torch.ones_like(model.get_xyz)
    with torch.no_grad():
        model._scaling[3:] = -2.
        model.densify_and_prune(1e-5, .0001, 2)
    stats = model.last_density_stats
    assert stats['count_before'] == 6
    assert stats['clone_added'] == stats['split_parents'] == 3
    assert stats['count_after'] == len(model.get_xyz) == 12
    assert stats['count_after'] == stats['count_before'] + stats['clone_added'] + stats['split_parents'] - stats['pruned']
    model._xyz.grad = torch.zeros_like(model.get_xyz)
    with torch.no_grad():
        model.densify_and_prune(1e-5, .0001, 2)
    assert model.last_density_stats is not stats
    assert model.last_density_stats['clone_added'] == model.last_density_stats['split_parents'] == 0
    assert model.last_density_stats['count_before'] == model.last_density_stats['count_after'] == 12
