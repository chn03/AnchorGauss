import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.frozen_volume_regularizer import (
    FrozenVolumeRegularizer, file_digest, make_frozen_weights, save_bundle)
from med_guidance.regularization_components import (
    VARIANTS, component_weights, derive_bundle, validate_source)
from med_guidance.regional_allocation import volume_digest
from tools import ablate_architecture as arch
from tools import ablate_frozen_regularization as original
from tools import ablate_structure_components as experiment
from test_frozen_regularization import build_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    return build_bundle(tmp_path_factory.mktemp('component_prior'))


def test_components_are_distinct_and_reuse_unchanged_features(frozen):
    _, _, _, _, path, source = frozen
    before = {k: volume_digest(v) for k, v in source['features'].items()}
    source_sha = file_digest(path)
    full = source['weights']['structure']
    for variant in VARIANTS:
        derived = derive_bundle(source, source_sha, variant)
        assert derived['metadata']['feature_source_sha256'] == source_sha
        for key in experiment.COMMON_KEYS:
            assert derived['metadata'][key] == source['metadata'][key]
        assert any(not torch.allclose(a, b) for a, b in zip(full, derived['weights']['structure']))
        for axis, w in enumerate(derived['weights']['structure']):
            shape = list(source['features']['normalized_reference'].shape)
            shape[axis] -= 1
            assert list(w.shape) == shape
            assert torch.isfinite(w).all() and w.min() > 0
            assert w.mean().item() == pytest.approx(1, abs=1e-6)
    assert {k: volume_digest(v) for k, v in source['features'].items()} == before
    assert file_digest(path) == source_sha


def test_confidence_and_direction_removals_isolate_their_inputs(frozen):
    features = frozen[-1]['features']
    modified = dict(features, structure_confidence=torch.zeros_like(features['structure_confidence']))
    for variant in ('gradient_edge', 'no_confidence'):
        assert all(torch.equal(a, b) for a, b in zip(
            component_weights(features, variant), component_weights(modified, variant)))
    assert all(torch.equal(w, torch.ones_like(w)) for w in component_weights(modified, 'no_direction'))
    rotated = dict(features, structure_normal=features['structure_normal'].roll(1, dims=-1))
    for variant in ('gradient_edge', 'no_direction'):
        assert all(torch.equal(a, b) for a, b in zip(
            component_weights(features, variant), component_weights(rotated, variant)))
    assert any(not torch.allclose(a, b) for a, b in zip(
        component_weights(features, 'no_confidence'), component_weights(rotated, 'no_confidence')))
    # Isotropic squared normals already equal 1/3: removing their direction must
    # then reproduce full N3 exactly, including face averaging/normalization.
    isotropic = dict(features, structure_normal=torch.full_like(features['structure_normal'], 3**-.5))
    assert all(torch.allclose(a, b, atol=2e-7) for a, b in zip(
        component_weights(isotropic, 'no_direction'), make_frozen_weights(isotropic, 'structure')))


@pytest.mark.parametrize('variant', VARIANTS)
def test_existing_training_loss_has_equal_initial_gradient_budget(frozen, tmp_path, variant):
    reference, _, _, checkpoint, path, source = frozen
    derived = derive_bundle(source, file_digest(path), variant)
    target = tmp_path / f'{variant}.pt'
    save_bundle(target, derived)
    reg = FrozenVolumeRegularizer(target, file_digest(target), file_digest(checkpoint),
                                  300000, 'structure', 5000, ramp=0)
    current = reference.clone().requires_grad_(True)
    derivative, = torch.autograd.grad(reg.loss(current, 5000), current)
    fraction = float(derivative.double().norm()) / source['metadata']['data_gradient_norm']
    assert fraction == pytest.approx(.1, rel=2e-5)
    assert reg.evidence['component_variant'] == variant
    assert reg.evidence['component_weight_sha256'] == [volume_digest(w) for w in reg.weights]
    assert all(not w.requires_grad for w in reg.weights)
    assert not reg.loss(current, 4999).requires_grad


def test_tampered_feature_and_nested_derivation_rejected(frozen):
    source = copy.deepcopy(frozen[-1])
    source['features']['structure_confidence'][0, 0, 0] += .01
    with pytest.raises(ValueError, match='digest mismatch'):
        validate_source(source)
    derived = derive_bundle(frozen[-1], file_digest(frozen[-2]), 'gradient_edge')
    with pytest.raises(ValueError, match='original N-suite'):
        derive_bundle(derived, 'irrelevant', 'no_direction')


def write_completed(suite, exp, bundle, prior_sha):
    directory = suite / 'outputs' / exp['id']
    directory.mkdir(parents=True)
    mode = 'uniform' if exp['condition'] in ('N1_uniform_tv', 'D0_uniform_tv') else 'structure'
    records = [dict(event='frozen_regularization', mode=mode, prior_sha256=prior_sha,
        coefficient=bundle['coefficients'][mode], calibration=bundle['calibration'][mode], **bundle['metadata'])]
    for step, psnr in ((5200, 28.), (6000, 27.), (8000, 26.)):
        records.append(dict(event='test', global_step=step, **{
            'test/psnr_3d': psnr, 'test/ssim_3d': .8, 'test/vol_mse': .002, 'test/gaussian_count': 300000}))
    records += [dict(event='train', global_step=6000, **{'train/regularization_loss': .001}),
        dict(event='fixed_budget_verified', global_step=8000, gaussian_count=300000, checks=3000,
             initial_full_resolution_fbp=True, density_control=False),
        dict(event='run_end', stopped_iteration=8000, stop_reason='max_iter')]
    (directory / 'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    receipt = suite / 'runs' / f'{exp["id"]}_s{exp["seed"]}' / 'attempt_001' / 'result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt, dict(status='complete', exit_code=0, run_directory=str(directory)))


def fake_source(tmp_path, frozen):
    # Real bundle/loss/configs and real manifest/receipt readers. Only actual CT
    # training logs are fixtures, because the local test runtime is CPU-only.
    source = tmp_path / 'old_suite'
    (source / 'configs').mkdir(parents=True)
    _, _, _, checkpoint, prior, bundle = frozen
    configs = original.make_configs(yaml.safe_load((ROOT / 'configs/abdomen_6.yaml').read_text()))
    data = tmp_path / 'fixture.npz'
    data.write_bytes(b'fixture data integrity check')
    manifest = dict(kind='frozen_regularization', repeats=2, steps=8000, fork_step=5000,
        gaussian_count=300000, seeds=[2027], experiments=[],
        source_sha256={'train_ct_recon.py': arch.digest(ROOT/'train_ct_recon.py')},
        datasets=[dict(path=str(data), sha256=arch.digest(data))])
    for repeat in (1, 2):
        for name in ('N1_uniform_tv', 'N3_structure_tv'):
            ident = f'{name}_r{repeat}'
            path = source / 'configs' / f'{ident}.yaml'
            path.write_text(yaml.safe_dump(configs[name]), encoding='utf-8')
            exp = dict(id=ident, condition=name, repeat=repeat, seed=2027, scene='abdomen', views=6,
                expected_steps=8000, config=path.relative_to(source).as_posix(), config_sha256=arch.digest(path),
                resume_checkpoint=str(checkpoint), resume_sha256=file_digest(checkpoint), fork_step=5000,
                frozen_volume_prior=str(prior), frozen_volume_prior_sha256=file_digest(prior))
            manifest['experiments'].append(exp)
            write_completed(source, exp, bundle, file_digest(prior))
    arch.dump_json(source / 'manifest.json', manifest)
    return source


def test_prepare_reuse_launch_report_and_source_integrity(tmp_path, frozen, monkeypatch, capsys):
    source = fake_source(tmp_path, frozen)
    suite = tmp_path / 'components'
    original_files = {str(p): arch.digest(p) for p in source.rglob('*') if p.is_file()}
    experiment.prepare(SimpleNamespace(suite=suite, source_suite=source, cpu_threads=1))
    manifest = experiment.verified_manifest(suite)
    assert len(manifest['experiments']) == 10
    imported = [e for e in manifest['experiments'] if e.get('reused_from')]
    pending = [e for e in manifest['experiments'] if not e.get('reused_from')]
    assert len(imported) == 4 and len(pending) == 6
    assert all(e['fork_step'] == 5000 and e['expected_steps'] == 8000 for e in pending)
    assert {str(p): arch.digest(p) for p in source.rglob('*') if p.is_file()} == original_files
    result = experiment.report(suite)
    assert len(result['comparisons']) == 2  # reused full minus uniform, per repeat
    assert sum(r['status'] == 'complete' for r in result['runs']) == 4
    capsys.readouterr()
    monkeypatch.setattr(experiment.sys, 'argv', ['ablate_structure_components.py', 'run',
        '--suite', str(suite), '--gpus', '0', '1', '--workers-per-gpu', '3', '--dry-run'])
    experiment.main()
    output = capsys.readouterr().out
    assert output.count('--frozen-volume-prior-sha256') == 6
    assert output.count('--fork-step 5000') == 6
    assert output.count('--gpu 0') == output.count('--gpu 1') == 3
    assert 'W_physical' not in output and 'D0_uniform' not in output and 'D4_full' not in output
    for exp in pending:
        bundle = torch.load(exp['frozen_volume_prior'], map_location='cpu', weights_only=True)
        write_completed(suite, exp, bundle, exp['frozen_volume_prior_sha256'])
    result = experiment.report(suite)
    assert len(result['comparisons']) == 10
    assert all(p['initialization'] == 'matched_fork_and_float_source' for p in result['comparisons'])
    assert not list(suite.rglob('*.png')) and not list(suite.rglob('*.zip'))
    assert not list(suite.glob('*report*'))
    # Tampering with a derived weight file is caught BEFORE either launch/report.
    path = Path(pending[0]['frozen_volume_prior'])
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='Pinned source/checkpoint/prior/result changed'):
        experiment.verified_manifest(suite)


@pytest.mark.parametrize('damage', ['config', 'control_log', 'source_code_hash'])
def test_incompatible_source_rejected_before_creating_suite(tmp_path, frozen, damage):
    source = fake_source(tmp_path, frozen)
    manifest = arch.read_manifest(source)
    if damage == 'config':
        path = source / manifest['experiments'][0]['config']
        path.write_text(path.read_text() + '\n# change\n')
    elif damage == 'control_log':
        path = source / 'outputs' / manifest['experiments'][0]['id'] / 'train_log.jsonl'
        path.write_text(path.read_text().replace('"gaussian_count": 300000', '"gaussian_count": 299999'))
    else:
        manifest['source_sha256']['train_ct_recon.py'] = 'wrong'
        arch.dump_json(source / 'manifest.json', manifest)
    suite = tmp_path / 'new'
    with pytest.raises(ValueError):
        experiment.prepare(SimpleNamespace(suite=suite, source_suite=source, cpu_threads=1))
    assert not suite.exists()
