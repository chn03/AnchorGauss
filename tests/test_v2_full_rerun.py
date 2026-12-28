import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import torch
import yaml

from tools import ablate_v2_full_rerun as rerun
from tools import ablate_v2_medgemma_tv as semantic
from tools import ablate_architecture as arch
from tools import ablate_v2_capacity_tv as capacity
from tools import ablate_v2 as v2
from med_guidance.frozen_volume_regularizer import save_bundle
from med_guidance.regularization_components import derive_bundle
from tools.v2_tv_common import calibrate_voxel_bundle
from test_frozen_regularization import build_bundle
from test_v2_medgemma_tv import native_config


@pytest.fixture
def history(tmp_path, monkeypatch):
    reference = tmp_path/'historical'
    (reference/'configs').mkdir(parents=True)
    rawdir = reference/'warmup'
    rawdir.mkdir()
    volume, _, _, checkpoint, raw_path, raw = build_bundle(rawdir)
    prior = derive_bundle(calibrate_voxel_bundle(raw, arch.digest(raw_path), volume.shape), 'base', 'gradient_edge')
    edge_path = rawdir/'edge.pt'
    save_bundle(edge_path, prior)
    native = native_config()
    native['img_size'] = list(volume.shape)
    configs = dict(C0_native=native, **capacity.make_configs(native))
    experiments = []
    for name in rerun.BASE_NAMES:
        cfg = copy.deepcopy(configs[name])
        if name in ('C3_growth_full', 'T4_growth_edge'):
            cfg['shared_prior_checkpoint_sha256'] = arch.digest(checkpoint)
        path = reference/'configs'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        experiments.append(dict(condition=name, scene='abdomen', views=6, repeat=1, seed=2027,
            config=path.relative_to(reference).as_posix(), config_sha256=arch.digest(path),
            expected_steps=5000 if name in rerun.transfer.WARMUPS else cfg['max_iter'],
            resume_checkpoint=str(checkpoint), resume_sha256=arch.digest(checkpoint), fork_step=5000,
            frozen_volume_prior=str(edge_path), frozen_volume_prior_sha256=arch.digest(edge_path),
            prior_reference_checkpoint_sha256=arch.digest(checkpoint)))
    dataset = reference/'data.npz'
    dataset.write_bytes(b'dataset hash fixture')
    original = dict(kind='v2_capacity_tv', source_sha256={},
        external_sha256={str(checkpoint): arch.digest(checkpoint), str(edge_path): arch.digest(edge_path)},
        datasets=[dict(path=str(dataset), sha256=arch.digest(dataset))],
        gradient_fraction=.1, acquisition_protocol=v2.protocol_record(), protocol_root=str(v2.PROTOCOL_ROOT),
        experiments=experiments)
    arch.dump_json(reference/'manifest.json', original)
    completed = {reference}
    def load(suite, manifest, exp):
        return dict(exp, status='complete' if Path(suite) in completed else 'not_run',
            directory=str(Path(suite)/exp['condition']), evaluations={})
    monkeypatch.setattr(capacity, 'load_row', load)
    def context(source):
        source = Path(source)
        manifest = arch.read_manifest(source)
        exps = {name: capacity.unique(manifest, name)
                for name in ('C3_growth_full', 'T4_growth_edge', 'W_fixed', 'W_growth_full')}
        rows = {name: load(source, manifest, exp) for name, exp in exps.items()}
        assert all(row['status'] == 'complete' for row in rows.values())
        cfg = capacity.read_config(source, exps['T4_growth_edge'])
        return manifest, exps, rows, cfg
    monkeypatch.setattr(semantic, 'source_context', context)
    args = SimpleNamespace(suite=tmp_path/'rerun', reference_suite=reference, model_path=tmp_path/'model',
        gpus=['0', '1'], cpu_threads_per_worker=1, dry_run=False, wandb_mode='disabled',
        wandb_project='test', wandb_entity='test')
    return args, original, completed, checkpoint, edge_path


def complete_new_baseline(history):
    args, _, completed, old_checkpoint, old_edge = history
    root = args.suite
    child = root/'baseline'
    manifest = arch.read_manifest(child)
    # Identical bytes deliberately exercise a rerun with a matching artifact hash:
    # execution directories, not numerical differences, establish fresh runs.
    fixed = child/'W_fixed/checkpoints/last_model.pth'
    growth = child/'W_growth_full/checkpoints/last_model.pth'
    for path in (fixed, growth):
        path.parent.mkdir(parents=True)
        path.write_bytes(old_checkpoint.read_bytes())
    edge = child/'priors/edge.pt'
    edge.parent.mkdir()
    edge.write_bytes(old_edge.read_bytes())
    for exp in manifest['experiments']:
        directory = child/exp['condition']
        directory.mkdir(exist_ok=True)
        (directory/'train_log.jsonl').write_text('', encoding='utf-8')
        if exp['condition'] not in ('C3_growth_full', 'T4_growth_edge'):
            continue
        exp.update(resume_checkpoint=str(growth), resume_sha256=arch.digest(growth), fork_step=5000,
            frozen_volume_prior=str(edge), frozen_volume_prior_sha256=arch.digest(edge),
            prior_reference_checkpoint_sha256=arch.digest(fixed))
        path = child/exp['config']
        cfg = capacity.read_config(child, exp)
        cfg['shared_prior_checkpoint_sha256'] = arch.digest(fixed)
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        exp['config_sha256'] = arch.digest(path)
    for path in (fixed, growth, edge):
        manifest['external_sha256'][str(path)] = arch.digest(path)
    arch.dump_json(child/'manifest.json', manifest)
    completed.add(child)


def test_fresh_prepare_keeps_schedule_without_old_checkpoints_and_is_idempotent(history):
    args, original, _, _, _ = history
    reference_hash = arch.digest(args.reference_suite/'manifest.json')
    rerun.prepare(args)
    manifest = rerun.verify_baseline(args.suite)
    assert len(manifest['experiments']) == 5
    assert rerun.read_plan(args.suite)['fresh_medgemma_inference']
    for exp in manifest['experiments']:
        assert not exp.get('resume_checkpoint') and not exp.get('reused_directory')
        before = capacity.read_config(args.reference_suite, capacity.unique(original, exp['condition']))
        after = capacity.read_config(args.suite/'baseline', exp)
        if exp['condition'] in ('C3_growth_full', 'T4_growth_edge'):
            before['shared_prior_checkpoint_sha256'] = ''
        assert after == before
    baseline_hash = arch.digest(args.suite/'baseline/manifest.json')
    rerun.prepare(args)
    assert arch.digest(args.suite/'baseline/manifest.json') == baseline_hash
    assert arch.digest(args.reference_suite/'manifest.json') == reference_hash
    assert not (args.suite/'medgemma').exists()


def test_new_semantics_uses_fresh_paths_even_with_identical_checkpoint_bytes(history, monkeypatch):
    args, _, _, old_checkpoint, _ = history
    plan = rerun.prepare(args)
    complete_new_baseline(history)
    monkeypatch.setattr(semantic, 'reject_duplicate', lambda *a: pytest.fail('Historical duplicate guard must stay separate'))
    manifest = rerun.prepare_semantic(args.suite, plan)
    assert manifest['inference_status'] == 'not_run' and not manifest['prior_binding_complete']
    assert not (args.suite/'medgemma/localization').exists()
    assert len(manifest['experiments']) == 3
    for exp in manifest['experiments']:
        assert exp['resume_sha256'] == arch.digest(old_checkpoint)
        assert args.suite/'baseline' in Path(exp['resume_checkpoint']).parents
        assert Path(exp['resume_checkpoint']) != old_checkpoint
    source = args.suite/'baseline'
    edge = capacity.unique(arch.read_manifest(source), 'T4_growth_edge')
    for exp in manifest['experiments']:
        assert capacity.read_config(args.suite/'medgemma', exp) == capacity.read_config(source, edge)
    before = arch.digest(args.suite/'medgemma/manifest.json')
    rerun.prepare_semantic(args.suite, plan)
    assert arch.digest(args.suite/'medgemma/manifest.json') == before


def test_run_orders_dependencies_and_never_relaunches_completed_baseline(history, monkeypatch):
    args, _, _, _, _ = history
    calls = []
    def baseline_run(child_args):
        calls.append('new_baseline')
        assert not child_args.retry
        assert child_args.suite == args.suite/'baseline'
        complete_new_baseline(history)
    def semantic_run(child_args):
        calls.append('semantic')
        manifest = rerun.verify_semantic(args.suite)
        assert Path(manifest['source_suite']) == args.suite/'baseline'
        assert child_args.suite == args.suite/'medgemma'
    monkeypatch.setattr(rerun.transfer, 'run', baseline_run)
    monkeypatch.setattr(semantic, 'run', semantic_run)
    monkeypatch.setattr(rerun, 'report', lambda root: calls.append('report'))
    rerun.run(args)
    assert calls == ['new_baseline', 'semantic', 'report']
    calls.clear()
    rerun.run(args)
    assert calls == ['semantic', 'report']
    assert not (args.suite/'active_full_rerun.lock').exists()


def test_dry_run_does_not_launch_inference_or_training(history, monkeypatch):
    args = history[0]
    args.dry_run = True
    monkeypatch.setattr(rerun.transfer, 'run', lambda *a: pytest.fail('Training forbidden'))
    monkeypatch.setattr(semantic, 'run', lambda *a: pytest.fail('Inference forbidden'))
    rerun.run(args)
    assert not (args.suite/'medgemma').exists()
    assert not (args.suite/'baseline/runs').exists()


def test_wrong_scope_and_historical_resume_are_rejected(history):
    args, _, _, old_checkpoint, _ = history
    with pytest.raises(ValueError, match='only abdomen/6'):
        rerun.scope_check(dict(scene='pelvis', views=6, seed=2027, repeat=1))
    rerun.prepare(args)
    path = args.suite/'baseline/manifest.json'
    manifest = arch.read_manifest(path.parent)
    exp = capacity.unique(manifest, 'C3_growth_full')
    exp.update(resume_checkpoint=str(old_checkpoint), resume_sha256=arch.digest(old_checkpoint))
    arch.dump_json(path, manifest)
    with pytest.raises(ValueError, match='own new warmups'):
        rerun.verify_baseline(args.suite)


def test_report_contains_exactly_six_current_conditions(history, monkeypatch):
    args = history[0]
    rerun.prepare(args)
    complete_new_baseline(history)
    rerun.prepare_semantic(args.suite, rerun.read_plan(args.suite))
    def row(name, psnr):
        return dict(condition=name, status='complete', whole_best=dict(step=5200,
            **{arch.METRICS[0]: psnr, arch.METRICS[1]: .8, arch.METRICS[2]: .01}))
    base = dict(rows=[row(name, 25.) for name in rerun.BASE_NAMES], comparisons=[])
    med = dict(rows=[row(name, 30.) for name in ('C3_growth_full', 'T4_growth_edge', *semantic.ARMS)], comparisons=[])
    monkeypatch.setattr(rerun.transfer, 'report', lambda p: base)
    monkeypatch.setattr(semantic, 'report', lambda p: med)
    result = rerun.report(args.suite)
    assert [r['condition'] for r in result['rows']] == list(rerun.MEASURED)
    assert result['all_complete'] and not result['historical_results_merged']
    assert result['rows'][1]['whole_best'][arch.METRICS[0]] == 25.
    assert result['rows'][3]['whole_best'][arch.METRICS[0]] == 30.
    assert (args.suite/'full_rerun_summary.csv').exists()


@pytest.fixture
def new_server(tmp_path):
    project = tmp_path/'new_server/3dgr_medgemma_reallocation'
    config = project/'configs/abdomen_6.yaml'
    config.parent.mkdir(parents=True)
    # Project-local config, no old results, no original 3DGR checkout.
    source = yaml.safe_load((rerun.ROOT/'configs/abdomen_6.yaml').read_text(encoding='utf-8'))
    source.pop('early_stop_patience', None)
    source.pop('freeze_densify_after_low_res', None)
    config.write_text(yaml.safe_dump(source), encoding='utf-8')
    dataset = project/'data/strict_comparison_128x128x128/abdomen.npz'
    dataset.parent.mkdir(parents=True)
    volume = np.zeros(source['img_size'], dtype=np.float32)
    volume[10:20, 10:20, 10:20] = .5
    np.savez_compressed(dataset, data=volume)
    args = SimpleNamespace(suite=project/'results/fresh', reference_suite=None,
        base_config=config, data_path=None, model_path=project/'models/medgemma-1.5-4b-it',
        gpus=['0'], cpu_threads_per_worker=1, dry_run=True, wandb_mode='disabled',
        wandb_project='test', wandb_entity='test')
    return project, args, dataset


def test_new_server_prepare_report_dry_run_never_reads_historical_results(new_server, monkeypatch):
    project, args, dataset = new_server
    monkeypatch.setattr(semantic, 'source_context', lambda *a: pytest.fail('Old results must not be read'))
    monkeypatch.setattr(v2, 'resolve_baseline_root', lambda *a, **k: pytest.fail('No original checkout required'))
    monkeypatch.setattr(rerun.transfer, 'run', lambda *a: pytest.fail('No GPU training'))
    rerun.run(args)
    plan = rerun.read_plan(args.suite)
    baseline = rerun.verify_baseline(args.suite)
    assert plan['configuration_source'] == 'local_v2_config' and plan['reference_suite'] is None
    assert plan['defaulted_schedule'] == dict(early_stop_patience=20, freeze_densify_after_low_res=False)
    assert Path(plan['data_path']) == dataset
    assert plan['c0_schedule']['early_stop_patience'] == 20
    assert plan['c0_schedule']['freeze_densify_after_low_res'] is False
    for exp in baseline['experiments']:
        cfg = capacity.read_config(args.suite/'baseline', exp)
        assert (v2.ROOT/cfg['img_path']).resolve() == dataset
        assert cfg['med_guidance']['model_path'] == str(args.model_path)
        assert not exp.get('resume_checkpoint') and not exp.get('reused_directory')
    assert all('manifest.json' not in path for path in baseline['external_sha256'])
    assert v2.source_path(v2.PROTOCOL_ROOT/'unified_v2.json') in baseline['source_sha256']
    report = rerun.report(args.suite)
    assert len(report['rows']) == 6 and not report['all_complete']
    # Omitting optional input arguments on a later command retains the saved plan.
    args.base_config = args.model_path = None
    rerun.prepare(args)
    rerun.run(args)
    assert not (args.suite/'medgemma').exists()
    assert not (args.suite/'baseline/runs').exists()


def test_default_local_config_and_explicit_schedule_are_preserved(new_server, monkeypatch):
    project, args, dataset = new_server
    config_path = args.base_config
    cfg = yaml.safe_load(config_path.read_text())
    cfg.update(early_stop_patience=0, freeze_densify_after_low_res=True)
    config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    monkeypatch.setattr(rerun, 'ROOT', project)
    args.base_config = None
    original, configs, origin = rerun.local_inputs(args, args.model_path)
    assert origin['base_config'] == str(config_path)
    assert not origin['defaulted_schedule']
    assert configs['C0_native']['early_stop_patience'] == 0
    assert configs['C0_native']['freeze_densify_after_low_res'] is True
    assert not original['source_sha256']  # Pins are added by prepare, not invented history.


def test_migrated_absolute_data_path_can_be_overridden_and_stale_path_is_not_pinned(new_server, tmp_path):
    _, args, dataset = new_server
    cfg = yaml.safe_load(args.base_config.read_text())
    cfg['img_path'] = '/export/home/old_server/data/abdomen.npz'
    args.base_config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    args.data_path = dataset
    rerun.prepare(args)
    plan = rerun.read_plan(args.suite)
    assert plan['data_path'] == str(dataset)
    manifest = rerun.verify_baseline(args.suite)
    assert manifest['datasets'][0]['path'] == v2.source_path(dataset)
    args.data_path = tmp_path/'missing.npz'
    with pytest.raises(ValueError, match='different data_path'):
        rerun.run(args)


def test_explicit_missing_data_or_reference_does_not_silently_fallback(new_server, tmp_path):
    _, args, _ = new_server
    args.data_path = tmp_path/'missing.npz'
    with pytest.raises(FileNotFoundError, match='--data-path does not exist'):
        rerun.prepare(args)
    assert not args.suite.exists()
    args.data_path = args.base_config = None
    args.reference_suite = tmp_path/'missing_history'
    with pytest.raises(FileNotFoundError, match='omit --reference-suite'):
        rerun.prepare(args)
    assert not args.suite.exists()


def test_bad_npz_is_rejected_before_preparing_suite(new_server):
    _, args, dataset = new_server
    np.savez_compressed(dataset, data=np.ones((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match='expected finite, nonconstant'):
        rerun.prepare(args)
    assert not args.suite.exists()


def test_relocation_requires_unambiguous_dataset(new_server, monkeypatch):
    project, args, dataset = new_server
    monkeypatch.setattr(rerun, 'ROOT', project)
    cfg = yaml.safe_load(args.base_config.read_text())
    cfg['img_path'] = '/old_mount/abdomen.npz'
    assert rerun.resolve_dataset(cfg, args.base_config) == dataset
    second = project.parent/'3DGR-CT/data/strict_comparison_128x128x128/abdomen.npz'
    second.parent.mkdir(parents=True)
    second.write_bytes(dataset.read_bytes())
    with pytest.raises(ValueError, match='Multiple relocated abdomen'):
        rerun.resolve_dataset(cfg, args.base_config)
    assert rerun.resolve_dataset(cfg, args.base_config, dataset) == dataset
