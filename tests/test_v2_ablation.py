import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import yaml

from model_harness import load_model_class, make_model, populate_adam
from tools import ablate_v2 as v2


def base(scene='abdomen', views=6):
    return yaml.safe_load((v2.BASELINE/'configs'/f'{scene}_{views}.yaml').read_text(encoding='utf-8-sig'))


@pytest.mark.parametrize('scene', v2.SCENES)
@pytest.mark.parametrize('views', [6, 8, 10])
def test_native_settings_and_module_interventions(scene, views):
    original = base(scene, views)
    saved = copy.deepcopy(original)
    configs = v2.make_configs(original)
    assert original == saved
    native = configs['V0_3dgr']
    assert native['early_stop_patience'] == original.get('early_stop_patience', 20)
    assert native['freeze_densify_after_low_res'] == original.get('freeze_densify_after_low_res', True)
    assert native['projection_loss_normalization'] == 'voxel'
    assert native['gaussian_budget_policy'] == 'hard_cap'
    assert not native['med_guidance']['enabled']
    for cfg in configs.values():
        assert {k: v for k, v in cfg.items() if k != 'med_guidance'} == {
            k: v for k, v in native.items() if k != 'med_guidance'}
        for key in original:
            assert cfg[key] == original[key]
        med = cfg['med_guidance']
        expected_stop = min(original['densify_until_iter'], original['max_iter'])
        if original.get('freeze_densify_after_low_res', True):
            expected_stop = min(expected_stop, original['low_reso_stage'])
        assert med['densify_stop_iter'] == expected_stop
        assert med['semantic_update_iters'][0] < expected_stop
        assert not med['recycle_enabled'] and not med['use_confidence_gate']
    for child, parent, changed in [
        ('V3_structure', 'V2_temporal', 'structural_priority_enabled'),
        ('V4_observe', 'V3_structure', 'semantic_enabled'),
        ('V5_full', 'V4_observe', 'semantic_in_priority'),
        ('V6_no_temporal', 'V5_full', 'temporal_priority_enabled'),
        ('V7_no_structure', 'V5_full', 'structural_priority_enabled')]:
        a, b = (configs[c]['med_guidance'] for c in (child, parent))
        assert {k for k in a if a[k] != b[k]} == {changed}


@pytest.mark.parametrize('cap', [6, 7, 8, 12])
@pytest.mark.parametrize('large', [False, True, 'mixed'])
def test_v2_disabled_model_matches_current_native_at_budget(monkeypatch, cap, large):
    old_cls = load_model_class(monkeypatch, v2.BASELINE/'models/gaussian_model.py')
    new_cls = load_model_class(monkeypatch)
    models = [make_model(cls) for cls in (old_cls, new_cls)]
    for model in models:
        model.max_gaussians = cap
        populate_adam(model)
        with torch.no_grad():
            if large:
                model._scaling[3 if large == 'mixed' else 0:] = -2.
        model._xyz.grad = torch.arange(1, 7, dtype=torch.float32)[:, None].expand(-1, 3)
        torch.manual_seed(2027)
        with torch.no_grad():
            model.densify_and_prune(1e-5, .0001, 2)
        assert len(model.get_xyz) <= cap
    old, new = models
    for name in ('_xyz', '_scaling', '_intensity', '_rotation'):
        assert torch.equal(getattr(old, name), getattr(new, name))
    for a, b in zip(old.optimizer.param_groups, new.optimizer.param_groups):
        sa, sb = old.optimizer.state[a['params'][0]], new.optimizer.state[b['params'][0]]
        assert sa.keys() == sb.keys()
        for key in sa:
            assert torch.equal(sa[key], sb[key])


def test_hard_cap_checks_append_and_restore(monkeypatch):
    model = make_model(load_model_class(monkeypatch))
    model.max_gaussians = 6
    with pytest.raises(RuntimeError, match='hard limit'):
        model.densification_postfix(model._xyz[:1], model._intensity[:1], model._scaling[:1], model._rotation[:1])
    model.max_gaussians = 5
    with pytest.raises(ValueError, match='hard limit'):
        model.restore(model.capture(), None)


def test_fresh_suite_pins_protocol_baseline_and_data(tmp_path):
    suite = tmp_path/'suite'
    args = SimpleNamespace(suite=suite, scenes=['abdomen'], views=[6], seeds=[2027, 2028],
        repeats=2, model_path='local-model', model_python='', inference_slots_per_gpu=1, save_images=False)
    v2.prepare(args)
    manifest = v2.verify(suite)
    assert len(manifest['experiments']) == 32
    assert '../ct_protocol/unified_v2.json' in manifest['source_sha256']
    assert '../models/gaussian_budget.py' in manifest['source_sha256']
    assert '../configs/abdomen_6.yaml' in manifest['source_sha256']
    assert not any(e.get('resume_checkpoint') for e in manifest['experiments'])
    payload = v2.report(suite)
    assert all(r['status'] == 'not_run' for r in payload['runs'])
    assert not payload['comparisons']
    assert all('best' not in r for r in payload['runs'])
    with pytest.raises(FileExistsError):
        v2.prepare(args)
    target = suite/manifest['experiments'][0]['config']
    target.write_text(target.read_text(encoding='utf-8')+'\n# changed\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Config changed'):
        v2.verify(suite)


def test_reject_legacy_suite_and_runtime_evidence(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(kind='mainline')), encoding='utf-8')
    with pytest.raises(ValueError, match='v2 suite protocol'):
        v2.verify(tmp_path)
    cfg = v2.make_configs(base())['V5_full']
    train, val = v2.angle_arrays(6)
    end = dict(event='run_end', stopped_iteration=15000, acquisition_protocol=v2.protocol_record(),
        eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist()))
    evaluation = dict(event='test', global_step=15000, **{'test/gaussian_count': 300000})
    def write():
        (tmp_path/'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in (evaluation, end)), encoding='utf-8')
    write()
    audit = v2.audit_run(tmp_path, cfg, v2.protocol_record(), 15000)
    assert audit['audit_errors'] == ['semantic_inference_failed_or_missing']
    cfg['med_guidance']['semantic_enabled'] = False
    assert not v2.audit_run(tmp_path, cfg, v2.protocol_record(), 15000)['audit_errors']
    end['acquisition_protocol'] = dict(id='unified_ct_v1')
    end['eval_protocol']['val_angles_rad'] = train.tolist()
    evaluation['test/gaussian_count'] = 300001
    write()
    errors = v2.audit_run(tmp_path, cfg, v2.protocol_record(), 15000)['audit_errors']
    assert set(errors) == {'runtime_protocol_mismatch', 'val_angles_rad_mismatch', 'missing_or_invalid_gaussian_count'}


def test_reject_wrong_acquisition():
    cfg = base()
    cfg['acquisition_protocol'] = 'unified_ct_v1'
    with pytest.raises(ValueError, match='unified_ct_v2'):
        v2.make_configs(cfg)


def native_checkout(path):
    for name in ('train_ct_recon.py', 'models/gaussian_model.py', 'models/gaussian_budget.py',
                 'data.py', 'utils.py', 'configs/abdomen_6.yaml'):
        target = path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(v2.BASELINE/name, target)
    dataset = path/base()['img_path']
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_bytes(b'prepare hashes but does not load this test dataset')
    return path


def test_detect_actual_server_sibling_layout(tmp_path, monkeypatch):
    monkeypatch.delenv('BASELINE_ROOT', raising=False)
    project = tmp_path/'3dgr_medgemma_reallocation'
    project.mkdir()
    native = native_checkout(tmp_path/'3DGR-CT')
    assert v2.resolve_baseline_root(project_root=project) == native
    assert not (tmp_path/'train_ct_recon.py').exists()


def test_detect_nested_and_explicit_layouts(tmp_path, monkeypatch):
    monkeypatch.delenv('BASELINE_ROOT', raising=False)
    parent = native_checkout(tmp_path/'native')
    project = parent/'3dgr_medgemma_reallocation'
    project.mkdir()
    assert v2.resolve_baseline_root(project_root=project) == parent
    alternate = native_checkout(tmp_path/'custom-name')
    assert v2.resolve_baseline_root(alternate, project) == alternate
    monkeypatch.setenv('BASELINE_ROOT', str(alternate))
    assert v2.resolve_baseline_root(project_root=project) == alternate
    assert v2.resolve_baseline_root(parent, project) == parent


def test_missing_or_ambiguous_baseline_is_actionable(tmp_path, monkeypatch):
    monkeypatch.delenv('BASELINE_ROOT', raising=False)
    project = tmp_path/'3dgr_medgemma_reallocation'
    project.mkdir()
    with pytest.raises(FileNotFoundError, match='BASELINE_ROOT'):
        v2.resolve_baseline_root(project_root=project)
    native_checkout(tmp_path)
    native_checkout(tmp_path/'3DGR-CT')
    with pytest.raises(ValueError, match='Multiple native'):
        v2.resolve_baseline_root(project_root=project)
    with pytest.raises(FileNotFoundError, match='MedGemma copy'):
        v2.resolve_baseline_root(project, project)


def test_prepare_independent_baseline_resolves_config_data_and_protocol(tmp_path):
    native = native_checkout(tmp_path/'3DGR-CT')
    suite = tmp_path/'suite'
    args = SimpleNamespace(suite=suite, baseline_root=native, scenes=['abdomen'], views=[6],
        seeds=[2027], repeats=1, model_path='local-model', model_python='',
        inference_slots_per_gpu=1, save_images=False)
    v2.prepare(args)
    manifest = v2.verify(suite)
    assert len(manifest['experiments']) == 8
    assert (v2.ROOT/manifest['baseline_root']).resolve() == native
    assert (v2.ROOT/manifest['baselines'][0]['config']).resolve() == native/'configs/abdomen_6.yaml'
    cfg = yaml.safe_load((suite/manifest['experiments'][0]['config']).read_text(encoding='utf-8'))
    assert (v2.ROOT/cfg['img_path']).resolve() == (native/base()['img_path']).resolve()
    assert (v2.ROOT/manifest['protocol_root']).resolve() == v2.PROTOCOL_ROOT
    # A mismatch must fail before making an output directory or launching jobs.
    (native/'ct_protocol').mkdir()
    (native/'ct_protocol/unified_v2.json').write_text('{}', encoding='utf-8')
    args.suite = tmp_path/'rejected-suite'
    with pytest.raises(ValueError, match='protocols differ'):
        v2.prepare(args)
    assert not args.suite.exists()


def test_gpu_verification_uses_loaded_protocol_package(tmp_path, monkeypatch):
    loaded = tmp_path/'3dgr_medgemma_reallocation/ct_protocol'
    loaded.mkdir(parents=True)
    monkeypatch.setattr(v2, 'PROTOCOL_ROOT', loaded)
    monkeypatch.setattr(v2, 'verify', lambda suite: {})
    calls = []
    monkeypatch.setattr(v2.subprocess, 'run', lambda *args, **kwargs: calls.append((args, kwargs)))
    v2.verify_gpu(tmp_path/'suite')
    assert calls[0][0][0][1:] == ['-m', 'ct_protocol.verify_gpu']
    assert calls[0][1]['cwd'] == loaded.parent
    assert calls[0][1]['check'] is True
