import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer, file_digest, save_bundle
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.regularization_components import derive_bundle as edge_bundle
from med_guidance.v2_medgemma_tv import derive_bundle, reference_volume, tissue_support
from tools import ablate_v2_medgemma_tv as experiment
from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_capacity_tv as capacity
from tools.v2_tv_common import calibrate_voxel_bundle
from test_frozen_regularization import build_bundle


@pytest.fixture
def edge(tmp_path):
    reference, _, _, checkpoint, raw_path, raw = build_bundle(tmp_path)
    source = calibrate_voxel_bundle(raw, file_digest(raw_path), reference.shape)
    derived = edge_bundle(source, 'common-voxel-prior', 'gradient_edge')
    path = tmp_path/'edge.pt'
    save_bundle(path, derived)
    return reference, checkpoint, path, derived


def native_config():
    root = v2.resolve_baseline_root(scenes=('abdomen',), views=(6,))
    cfg = yaml.safe_load((root/'configs/abdomen_6.yaml').read_text(encoding='utf-8-sig'))
    return v2.make_configs(cfg, 2027, save_images=False)['V0_3dgr']


def predicted_tissue(reference):
    bone = (reference > .4).float() * .8
    soft = ((reference > .1) & (reference <= .4)).float() * .7
    return torch.stack((bone, soft))


def test_effect_audit_uses_effective_weights_and_matches_trainer_gradient(edge):
    from tools.run_v2_full_parallel import _tv_effect, _compare_tv_effects
    reference, checkpoint, path, source = edge
    effect = _tv_effect(source)
    regularizer = FrozenVolumeRegularizer(path, file_digest(path), file_digest(checkpoint),
                                         300000, 'structure', 5000, ramp=0)
    query = reference.clone().requires_grad_(True)
    actual, = torch.autograd.grad(regularizer.loss(query, 5000), query)
    # The trainer scales before float32 reductions; the audit scales the saved
    # calibration derivative afterwards. Compare vector error, not relative
    # errors of near-zero entries produced by cancellation.
    difference = effect[1] - actual.double()
    assert float(difference.norm() / actual.double().norm()) < 1e-6
    assert float(difference.abs().max() / actual.abs().max()) < 1e-6
    # A compensated scaling changes stored weights but not the intervention.
    scaled = copy.deepcopy(source)
    scaled['weights']['structure'] = [w * 2 for w in source['weights']['structure']]
    scaled['coefficients']['structure'] /= 2
    comparison = _compare_tv_effects(_tv_effect(scaled), effect, source['metadata']['data_gradient_norm'])
    assert comparison['effective_weight_relative_l2'] == 0
    assert comparison['gradient_delta_over_parent'] == 0
    assert comparison['gradient_cosine'] == pytest.approx(1.)


def test_effect_audit_detects_difference_despite_equal_total_gradient_budget(edge):
    from tools.run_v2_full_parallel import _tv_effect, _compare_tv_effects
    reference, _, path, source = edge
    semantic = derive_bundle(source, file_digest(path), predicted_tissue(reference), 'medgemma')
    comparison = _compare_tv_effects(_tv_effect(semantic), _tv_effect(source), source['metadata']['data_gradient_norm'])
    assert comparison['child_gradient_over_data'] == pytest.approx(.1, rel=2e-5)
    assert comparison['gradient_delta_over_data'] > 0
    assert comparison['gradient_delta_over_parent'] > 0
    assert comparison['gradient_cosine'] < 1


@pytest.mark.parametrize('variant', ['medgemma', 'swapped', 'intensity'])
def test_existing_trainer_reads_prior_with_equal_reference_gradient(edge, tmp_path, variant):
    reference, checkpoint, path, source = edge
    config = experiment.inference_config(native_config(), tmp_path/'model')
    guidance = GuidanceConfig.from_dict(config['med_guidance'])
    tissue = tissue_support(source, predicted_tissue(reference), variant, guidance)
    result = derive_bundle(source, file_digest(path), tissue, variant)
    target = tmp_path/f'{variant}.pt'
    save_bundle(target, result)
    loss = FrozenVolumeRegularizer(target, file_digest(target), file_digest(checkpoint),
                                  300000, 'structure', 5000, ramp=0)
    current = reference.clone().requires_grad_(True)
    derivative, = torch.autograd.grad(loss.loss(current, 5000), current)
    fraction = float(derivative.double().norm()) / source['metadata']['data_gradient_norm']
    assert fraction == pytest.approx(.1, rel=2e-5)
    assert loss.evidence['semantic_variant'] == variant
    assert loss.evidence['edge_source_sha256'] == file_digest(path)
    assert torch.allclose(reference_volume(source), reference)
    for weight in result['weights']['structure']:
        assert weight.min() > 0 and torch.isfinite(weight).all()
        assert float(weight.mean()) == pytest.approx(1., abs=1e-6)


def test_zero_dose_recovers_T4_and_swapping_only_changes_class_meaning(edge):
    reference, _, path, source = edge
    before = copy.deepcopy(source)
    tissue = predicted_tissue(reference)
    zero = derive_bundle(source, file_digest(path), tissue, 'medgemma', strength=0)
    true = derive_bundle(source, file_digest(path), tissue, 'medgemma')
    swapped = derive_bundle(source, file_digest(path), tissue.flip(0), 'swapped')
    assert zero['coefficients']['structure'] == pytest.approx(source['coefficients']['structure'], rel=1e-6)
    for a, b in zip(zero['weights']['structure'], source['weights']['structure']):
        assert torch.allclose(a, b, atol=2e-7)
    assert any(not torch.allclose(a, b) for a, b in zip(true['weights']['structure'], swapped['weights']['structure']))
    assert source['metadata'] == before['metadata']
    assert all(torch.equal(source['features'][k], v) for k, v in before['features'].items())
    with pytest.raises(ValueError, match='nonoverlapping'):
        derive_bundle(source, file_digest(path), torch.ones_like(tissue), 'medgemma')
    with pytest.raises(ValueError, match='nonoverlapping'):
        derive_bundle(source, file_digest(path), torch.zeros_like(tissue), 'medgemma')
    source['weights']['structure'][0][0, 0, 0] += .1
    with pytest.raises(ValueError, match='weights changed'):
        derive_bundle(source, file_digest(path), tissue, 'medgemma')


@pytest.fixture
def prepared(edge, tmp_path, monkeypatch):
    reference, checkpoint, prior_path, prior = edge
    source = tmp_path/'source'
    (source/'configs').mkdir(parents=True)
    cfg = capacity.make_configs(native_config())['T4_growth_edge']
    cfg['img_size'] = list(reference.shape)
    cfg['shared_prior_checkpoint_sha256'] = file_digest(checkpoint)
    cfg = yaml.safe_load(yaml.safe_dump(cfg))  # Source configs have already passed through YAML.
    configs = dict(C3_growth_full=dict(cfg, frozen_regularization_mode='none'),
        T4_growth_edge=cfg, W_fixed=cfg, W_growth_full=cfg)
    exps, rows = {}, {}
    for name, config in configs.items():
        path = source/'configs'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(config), encoding='utf-8')
        directory = source/name
        directory.mkdir()
        (directory/'train_log.jsonl').write_text('', encoding='utf-8')
        exp = dict(condition=name, scene='abdomen', views=6, repeat=1, seed=2027,
            config=path.relative_to(source).as_posix(), resume_checkpoint=str(checkpoint),
            resume_sha256=file_digest(checkpoint), fork_step=5000,
            frozen_volume_prior=str(prior_path), frozen_volume_prior_sha256=file_digest(prior_path),
            prior_reference_checkpoint_sha256=file_digest(checkpoint))
        exps[name] = exp
        rows[name] = dict(exp, status='complete', directory=str(directory), evaluations={})
    dataset = tmp_path/'data.npz'
    dataset.write_bytes(b'only a fixture; never training')
    original = dict(kind='v2_capacity_tv', source_sha256={},
        external_sha256={str(prior_path): file_digest(prior_path), str(checkpoint): file_digest(checkpoint)},
        datasets=[dict(path=str(dataset), sha256=file_digest(dataset))],
        gradient_fraction=.1, acquisition_protocol=v2.protocol_record(),
        protocol_root=str(v2.PROTOCOL_ROOT), experiments=list(exps.values()))
    arch.dump_json(source/'manifest.json', original)
    context = original, exps, rows, cfg
    monkeypatch.setattr(experiment, 'source_context', lambda s: context)
    suite = tmp_path/'new_suite'
    experiment.prepare(SimpleNamespace(source_suite=source, suite=suite, model_path=tmp_path/'model'))
    return suite, context, predicted_tissue(reference)


def complete_inference(suite, tissue):
    output = suite/'localization'
    output.mkdir()
    np.save(output/'tissue_volume.npy', tissue.numpy(), allow_pickle=False)
    (output/'medgemma_raw.json').write_text('[]', encoding='utf-8')
    (suite/'model_sha256.json').write_text('{}', encoding='utf-8')
    manifest = experiment.verify(suite)
    manifest['inference_status'] = 'complete'
    for path in (output/'tissue_volume.npy', output/'medgemma_raw.json', suite/'model_sha256.json'):
        manifest['artifact_sha256'][path.relative_to(suite).as_posix()] = file_digest(path)
    arch.dump_json(suite/'manifest.json', manifest)
    return manifest


def test_prepare_reuses_exact_config_and_blocks_duplicate_and_pelvis(prepared, tmp_path, monkeypatch):
    suite, context, _ = prepared
    manifest = experiment.verify(suite)
    assert len(manifest['experiments']) == 3
    assert set(e['condition'] for e in manifest['experiments']) == set(experiment.ARMS)
    for exp in manifest['experiments']:
        assert capacity.read_config(suite, exp) == context[-1]
        assert exp['resume_sha256'] == context[1]['T4_growth_edge']['resume_sha256']
    assert not (suite/'runs').exists()
    snapshot = json.loads((suite/'snapshot/snapshot.json').read_text())
    assert snapshot['source'] == 'current_gaussian_reconstruction'
    assert snapshot['reference_kind'] == 'existing_fixed_300k_T4_reference'
    infer_cfg = yaml.safe_load((suite/'inference.yaml').read_text())
    assert infer_cfg['med_guidance']['semantic_enabled']
    assert not context[-1]['med_guidance']['semantic_enabled']
    with pytest.raises(ValueError, match='already prepared'):
        experiment.prepare(SimpleNamespace(source_suite=Path(manifest['source_suite']),
            suite=tmp_path/'duplicate', model_path=tmp_path/'model'))
    manifest['scene'] = 'pelvis'
    arch.dump_json(suite/'manifest.json', manifest)
    with pytest.raises(ValueError, match='pelvis excluded'):
        experiment.verify(suite)


def test_prior_binding_is_idempotent_and_tamper_is_rejected(prepared):
    suite, _, tissue = prepared
    manifest = complete_inference(suite, tissue)
    experiment.bind_priors(suite, manifest)
    bound = experiment.verify(suite)
    before = file_digest(suite/'manifest.json')
    experiment.bind_priors(suite, bound)
    assert file_digest(suite/'manifest.json') == before
    assert bound['prior_binding_complete']
    assert len({e['frozen_volume_prior_sha256'] for e in bound['experiments']}) == 3
    assert len({e['resume_sha256'] for e in bound['experiments']}) == 1
    (suite/'localization/medgemma_raw.json').write_text('[1]', encoding='utf-8')
    with pytest.raises(ValueError, match='semantic evidence changed'):
        experiment.verify(suite)


def test_failed_inference_does_not_launch_training_or_repeat(prepared, monkeypatch):
    suite, _, _ = prepared
    monkeypatch.setattr(experiment, 'model_fingerprint', lambda p: {'config.json': 'fake'})
    calls = []
    def fail(*args, **kwargs):
        calls.append(args)
        raise RuntimeError('simulated model failure')
    monkeypatch.setattr(experiment.subprocess, 'run', fail)
    monkeypatch.setattr(arch, 'run', lambda a: pytest.fail('Training must not start'))
    args = SimpleNamespace(suite=suite, gpus=['0'], dry_run=False, phase='all')
    with pytest.raises(RuntimeError, match='no training was launched'):
        experiment.run(args)
    with pytest.raises(RuntimeError, match='automatic rerun is disabled'):
        experiment.run(args)
    assert len(calls) == 1 and not (suite/'active_run.lock').exists()


def test_completed_runs_are_not_rescheduled_and_report_is_read_only_on_source(prepared, monkeypatch):
    suite, context, tissue = prepared
    manifest = complete_inference(suite, tissue)
    experiment.bind_priors(suite, manifest)
    source = Path(manifest['source_suite'])
    old_hash = file_digest(source/'manifest.json')
    manifest = experiment.verify(suite)
    for exp in manifest['experiments']:
        path = suite/'runs'/f'{exp["id"]}_s{exp["seed"]}'/'attempt_001/result.json'
        path.parent.mkdir(parents=True)
        arch.dump_json(path, dict(status='complete', exit_code=0))
    monkeypatch.setattr(experiment.subprocess, 'run', lambda *a, **kw: pytest.fail('No inference/training repeat'))
    monkeypatch.setattr(experiment, 'report', lambda s: None)
    args = SimpleNamespace(suite=suite, gpus=['0'], dry_run=False, phase='all',
        cpu_threads_per_worker=1, wandb_mode='disabled', wandb_project='test', wandb_entity='test')
    experiment.run(args)
    assert file_digest(source/'manifest.json') == old_hash
    assert len(list((suite/'runs').rglob('attempt_*'))) == 3


def test_completed_receipt_without_semantic_loss_evidence_is_invalid(monkeypatch, tmp_path):
    exp = dict(condition='M1_medgemma', semantic_variant='medgemma',
        prior_reference_checkpoint_sha256='ref', resume_sha256='fork')
    row = dict(status='complete', evidence={}, audit_errors=[], directory=str(tmp_path))
    monkeypatch.setattr(capacity, 'load_row', lambda *a: copy.deepcopy(row))
    monkeypatch.setattr(arch, 'read_jsonl', lambda p: [])
    result = experiment.load_row(tmp_path,
        dict(semantic_strength=.25, acquisition_protocol=v2.protocol_record(), gradient_fraction=.1), exp)
    assert result['status'] == 'invalid'
    assert 'TV_not_applied' in result['audit_errors']
    assert 'semantic_TV_evidence_mismatch:training_fork_sha256' in result['audit_errors']


def test_inference_success_is_cached_and_training_commands_use_old_fork(prepared, monkeypatch, capsys):
    suite, _, tissue = prepared
    calls = []
    monkeypatch.setattr(experiment, 'model_fingerprint', lambda p: {'config.json': 'fake'})
    def infer_stub(command, **kwargs):
        calls.append(command)
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '1'
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        np.save(output/'tissue_volume.npy', tissue.numpy(), allow_pickle=False)
        (output/'medgemma_raw.json').write_text('[]', encoding='utf-8')
    monkeypatch.setattr(experiment.subprocess, 'run', infer_stub)
    manifest = experiment.verify(suite)
    experiment.infer(suite, manifest, '1')
    experiment.infer(suite, experiment.verify(suite), '1')
    assert len(calls) == 1
    assert (suite/'inference_result.json').exists()
    experiment.bind_priors(suite, manifest)
    args = SimpleNamespace(suite=suite, original_root=None, ids=[e['id'] for e in manifest['experiments']],
        gpus=['0'], workers_per_gpu=1, cpu_threads_per_worker=1, dry_run=True, retry=False,
        wandb_project='test', wandb_entity='test')
    capsys.readouterr()
    arch.run(args)
    output = capsys.readouterr().out
    assert output.count('--resume-sha256') == 3 and output.count('--frozen-volume-prior-sha256') == 3
    assert 'W_growth_full' not in output and 'W_fixed' not in output and 'C0_native' not in output
    assert not (suite/'runs').exists()


def test_report_uses_common_history_and_psnr_selected_ssim(prepared, monkeypatch):
    suite, context, _ = prepared
    metrics = arch.METRICS
    def evaluation(p, s):
        return {metrics[0]: p, metrics[1]: s, metrics[2]: .001}
    context[2]['W_growth_full']['evaluations'] = {'5000': evaluation(27., .8)}
    context[2]['T4_growth_edge']['evaluations'] = {'5200': evaluation(28., .82), '15000': evaluation(26., .85)}
    context[2]['C3_growth_full']['evaluations'] = {'5200': evaluation(27.5, .8), '15000': evaluation(26., .8)}
    def completed(s, m, exp):
        return dict(exp, status='complete', evaluations={
            '5200': evaluation(29. if exp['condition']=='M1_medgemma' else 28., .84),
            '15000': evaluation(27., .87)})
    monkeypatch.setattr(experiment, 'load_row', completed)
    before = file_digest(Path(context[0]['external_sha256'].keys().__iter__().__next__()))
    result = experiment.report(suite)
    pair = next(p for p in result['comparisons'] if p['child']=='M1_medgemma' and p['parent']=='T4_growth_edge')
    assert pair['common_steps'] == [5000, 5200, 15000]
    assert pair['delta_common_best'][metrics[0]] == 1.
    assert pair['delta_common_best'][metrics[1]] == pytest.approx(.02)
    assert pair['delta_fixed_steps']['15000'][metrics[0]] == 1.
    assert result['all_complete']
    assert (suite/'medgemma_tv_summary.csv').exists()
    assert file_digest(Path(next(iter(context[0]['external_sha256'])))) == before
