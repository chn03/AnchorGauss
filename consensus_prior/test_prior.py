import torch
import ast
from pathlib import Path
import pytest

from prior import (ConsensusSettings, DualRegularizationConsensus,
                   sart_tv, tv_prox)


@pytest.mark.parametrize('method', ['fbp', 'sart_tv'])
@pytest.mark.parametrize('full', [False, True])
def test_actual_trainer_passes_selected_initializer_at_correct_resolution(method, full):
    from projection_protocol import downsample_initial_volume
    source = Path(__file__).with_name('train_ct_recon.py').read_text(encoding='utf-8-sig')
    begin = source.index('    fbp_recon_low_reso = downsample_initial_volume(')
    end = source.index('    # Re-seed after optional cache preparation', begin)
    import textwrap
    fbp = torch.arange(8**3, dtype=torch.float32).reshape(1, 8, 8, 8, 1)
    chosen = fbp if method == 'fbp' else fbp.flip(2)*.1
    ns = dict(initial_recon=chosen, fbp_recon=fbp, fixed_count=0,
              initialization_downsample_mode='interleaved',
              downsample_initial_volume=downsample_initial_volume,
              config={'growth_comparison_initialization': 'full'} if full else {})
    exec(textwrap.dedent(source[begin:end]), ns)
    expected = chosen if full else chosen[:, ::2, ::2, ::2, :]
    assert torch.equal(ns['fbp_recon_low_reso'], expected)
    if full:
        assert ns['fbp_recon_low_reso'].data_ptr() != chosen.data_ptr()
    if method == 'sart_tv':
        assert not torch.equal(ns['fbp_recon_low_reso'], fbp if full else fbp[:, ::2, ::2, ::2, :])


def test_growth_config_matches_existing_g_and_retains_checkpoint_state():
    import yaml
    from types import SimpleNamespace
    from comparison import growth_initialization_config
    from med_guidance.growth_comparison import validate_config, CONFIG_KEYS
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root/'consensus_prior/abdomen_6_sart_tv_no_consensus.yaml').read_text())
    config = growth_initialization_config(base)
    validate_config(config)
    existing = yaml.safe_load((root/'configs/full_method_v2/abdomen_6.yaml').read_text())
    for key in (*CONFIG_KEYS, 'transition_iters', 'projection_loss_normalization', 'early_stop_patience'):
        assert config[key] == existing[key], key
    assert 'growth_comparison_initialization' not in base
    assert config['consensus_enabled'] is False and config['frozen_regularization_mode'] == 'none'
    for change in [dict(consensus_enabled=True), dict(tv_comparison={'eta': .03}), dict(tv_weight=.1)]:
        with pytest.raises(ValueError):
            growth_initialization_config(dict(base, **change))
    source = (root/'consensus_prior/train_ct_recon.py').read_text(encoding='utf-8-sig')
    tree = ast.parse(source, feature_version=(3, 9))
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'reconstruction_state')
    ns = dict(training_state=lambda _: {'iteration': 5000}, consensus_state=lambda: None, config={},
              initialization_info={'method': 'sart_tv'})
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'state', 'exec'), ns)
    state = ns['reconstruction_state']({'growth_comparison': SimpleNamespace(state_dict=lambda: {'observed_steps': 5000})})
    assert state['growth_comparison']['observed_steps'] == 5000
    assert state['initialization']['method'] == 'sart_tv' and state['consensus_cache'] is None


@pytest.fixture
def gr_case(tmp_path, monkeypatch):
    import json
    import sys
    import numpy as np
    from comparison import file_digest
    import comparison
    from tools import run_v2_full_parallel as p
    from tools.v2_tv_common import calibrate_voxel_bundle
    from med_guidance.regularization_components import derive_bundle
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tests'))
    from test_frozen_regularization import build_bundle
    source = tmp_path/'source'
    source.mkdir()
    raw = build_bundle(source)[-1]
    bundle = calibrate_voxel_bundle(raw, 'raw-sha', [24]*3)
    bundle = derive_bundle(bundle, 'voxel-sha', 'gradient_edge')
    prior = source/'edge.pt'
    torch.save(bundle, prior)
    np.savez(source/'abdomen.npz', data=np.ones((24,)*3, dtype=np.float32))
    cfg = dict(p._full_method_templates()['Full'], img_size=[24]*3, img_path=str(source/'abdomen.npz'))
    reg = p.InnovationTV(bundle, p._full_method_settings(), bundle['features']['normalized_reference'], lambda _: None)
    (source/'manifest.json').write_text(json.dumps({'fixture': True}))
    (source/'train_log.jsonl').write_text(json.dumps(reg.evidence)+'\n')
    exp = dict(condition='AW_frozen_external_003', frozen_volume_prior=str(prior),
        frozen_volume_prior_sha256=file_digest(prior),
        prior_reference_checkpoint_sha256=bundle['metadata']['checkpoint_sha256'])
    row = dict(directory=str(source), setup=reg.evidence)
    monkeypatch.setattr(comparison, '_gr_source', lambda _: (source, {}, exp, cfg, row))
    suite = tmp_path/'gr_pair'
    manifest = comparison.prepare_gr_pair(suite, source)
    return suite, manifest, reg


@pytest.mark.parametrize('formal', [False, True])
def test_gr_source_accepts_only_completed_best_abdomen6(formal, tmp_path, monkeypatch):
    import json
    from comparison import _gr_source
    from tools import run_v2_full_parallel as p
    source = tmp_path if formal else tmp_path/'awtv_refinement_v1'
    source.mkdir(exist_ok=True)
    condition = 'Full' if formal else 'AW_frozen_external_003'
    exp = dict(condition=condition, cell='abdomen_v6', settings=p._full_method_settings())
    manifest = dict(kind='v2_full_method_fresh_v1' if formal else 'v2_tv_comparison_v1',
                    experiments=[exp], states={'abdomen_v6': {'existing': True}})
    (source/'manifest.json').write_text(json.dumps(manifest))
    if not formal:
        (tmp_path/'manifest.json').write_text(json.dumps({'kind': 'old_full_rerun'}))
    row = dict(status='complete', summary={'final': {'psnr': 32.}})
    def existing_row(path, view, item):
        assert path == source and item == exp
        if formal:
            assert view['states']['abdomen'] == manifest['states']['abdomen_v6']
        return row
    monkeypatch.setattr(p, 'verify_full_method', lambda _: manifest)
    monkeypatch.setattr(p, 'verify_tv_comparison', lambda _: manifest)
    monkeypatch.setattr(p, '_innovation_row', existing_row)
    monkeypatch.setattr(p, '_tv_comparison_row', existing_row)
    cfg = dict(data='abdomen', num_proj=6, val_proj_num=6, ablation_seed=2027, img_size=[128]*3)
    monkeypatch.setattr(p.capacity, 'read_config', lambda *_: cfg)
    assert _gr_source(tmp_path)[0] == source
    row['status'] = 'failed'
    with pytest.raises(ValueError, match='Expected a complete abdomen/6'):
        _gr_source(tmp_path)


def test_saved_r_import_tolerates_only_offline_generator_drift(tmp_path, monkeypatch):
    import copy
    import json
    import ct_protocol
    from comparison import _gr_saved_reference_audit, file_digest
    from tools import run_v2_full_parallel as p
    project, protocol, suite = (tmp_path/name for name in ('project', 'ct_protocol', 'suite'))
    for path in (project, protocol, suite):
        path.mkdir()
    prep, runtime = protocol/'prepare_data.py', protocol/'geometry.py'
    dataset, config = project/'abdomen.npz', suite/'config.yaml'
    for path in (prep, runtime, dataset, config):
        path.write_text('original')
    manifest = dict(source_sha256={'../ct_protocol/prepare_data.py': file_digest(prep),
                                   '../ct_protocol/geometry.py': file_digest(runtime)},
                    datasets=[dict(path='abdomen.npz', sha256=file_digest(dataset))],
                    experiments=[dict(config='config.yaml', config_sha256=file_digest(config))])
    original = copy.deepcopy(manifest)
    saved = suite/'manifest.json'
    saved.write_text(json.dumps(manifest))
    saved_sha = file_digest(saved)
    monkeypatch.setattr(p.arch, 'ROOT', project)
    monkeypatch.setattr(p.arch, 'verify_model_contract', lambda: None)
    monkeypatch.setattr(ct_protocol, '__file__', str(protocol/'__init__.py'))
    strict = p.arch.verify_suite
    prep.write_text('new offline generator')
    with pytest.raises(ValueError, match='Source changed'):
        strict(suite, manifest)
    with _gr_saved_reference_audit() as audit:
        p.arch.verify_suite(suite, manifest)
        p.arch.verify_suite(suite, manifest)  # nested source-suite checks are supported
        assert len(audit['preprocessing_source_changes']) == 1
        assert audit['preprocessing_source_changes'][0]['current_sha256'] == file_digest(prep)
        assert manifest == original and file_digest(saved) == saved_sha
        for path, message in ((runtime, 'Source changed'), (dataset, 'Dataset changed'),
                              (config, 'Config changed')):
            path.write_text('changed input')
            with pytest.raises(ValueError, match=message):
                p.arch.verify_suite(suite, manifest)
            path.write_text('original')
    assert p.arch.verify_suite is strict
    with pytest.raises(ValueError, match='Source changed'):
        p.arch.verify_suite(suite, manifest)
    with pytest.raises(RuntimeError, match='interrupted'):
        with _gr_saved_reference_audit():
            raise RuntimeError('interrupted')
    assert p.arch.verify_suite is strict


def test_locked_r_matches_deployed_loss_and_gradient_without_recalibration(gr_case, monkeypatch):
    from comparison import verify_gr_pair
    from prior import LockedExternalAwTV
    from tools import run_v2_full_parallel as p
    suite, manifest, original = gr_case
    verify_gr_pair(suite)
    def no_calibration(*args, **kwargs):
        raise AssertionError('A treatment must never reconstruct weights or recalibrate lambda')
    monkeypatch.setattr(p.ComparisonTV, '__init__', no_calibration)
    monkeypatch.setattr(p, '_tv_comparison_weights', no_calibration)
    events = []
    left = LockedExternalAwTV(suite/'shared_r.pt', manifest['binding'], events.append)
    right = LockedExternalAwTV(suite/'shared_r.pt', manifest['binding'], lambda _: None)
    volume = torch.linspace(.05, .8, 24**3).reshape(24, 24, 24).requires_grad_(True)
    assert left.loss(volume, 4999) == 0
    for step in (5000, 5099, 5199, 5999, 14999):
        blend = min(1., (step-5000+1)/1000)
        a, b, c = [r.loss(volume, step)*blend for r in (left, right, original)]
        assert torch.equal(a, b) and torch.equal(a, c)
        ga, = torch.autograd.grad(a, volume)
        gc, = torch.autograd.grad(c, volume)
        assert torch.equal(ga, gc) and torch.isfinite(ga).all()
    # Execute the actual training hook, including the outer supervision blend.
    import textwrap
    source = Path(__file__).with_name('train_ct_recon.py').read_text(encoding='utf-8-sig')
    begin = source.index('        if frozen_regularizer is not None and iteration >= low_reso_stage:')
    end = source.index('\n\n', begin)
    for step in (4999, 5000, 5199, 5999, 14999):
        ns = dict(frozen_regularizer=left, iteration=step, low_reso_stage=5000,
            transition_iters=1000, alpha=min(1., (step-5000+1)/1000),
            train_output=volume[None, ..., None], loss=volume.new_tensor(2.), regularization_contribution=0.)
        exec(textwrap.dedent(source[begin:end]), ns)
        expected = original.loss(volume, step)*ns['alpha'] if step >= 5000 else volume.new_zeros(())
        assert torch.equal(ns['loss'], 2+expected)
        assert ns['regularization_contribution'] == float(expected.detach())
    assert all(e['updates'] == 0 and e['coefficient'] == manifest['binding']['coefficient'] for e in events)
    assert all(e['weight_sha256'] == manifest['binding']['initial_weight_sha256'] for e in events)


def test_shared_r_artifact_and_worker_configs_are_locked(gr_case):
    import copy
    import yaml
    from comparison import file_digest, gr_worker_config, verify_gr_pair
    from prior import LockedExternalAwTV
    suite, manifest, _ = gr_case
    configs = {m: yaml.safe_load(Path(s['config']).read_text()) for m, s in manifest['runs'].items()}
    assert {k for k in configs['fbp'] if configs['fbp'][k] != configs['sart_tv'][k]} == {'initialization_method'}
    for method, cfg in configs.items():
        gr_worker_config(cfg, manifest['runs'][method]['config'], suite)
        assert 'med_guidance' not in cfg and cfg['consensus_enabled'] is False
    bad = copy.deepcopy(configs['fbp'])
    bad['shared_regularizer']['coefficient'] *= 2
    with pytest.raises(ValueError, match='Unprepared'):
        gr_worker_config(bad, manifest['runs']['fbp']['config'], suite)
    payload = torch.load(suite/'shared_r.pt', weights_only=True)
    payload['weights'][0] = payload['weights'][0]*.5
    torch.save(payload, suite/'shared_r.pt')
    with pytest.raises(ValueError, match='snapshot changed'):
        verify_gr_pair(suite)
    binding = dict(manifest['binding'], artifact_sha256=file_digest(suite/'shared_r.pt'))
    with pytest.raises(ValueError, match='numeric hashes'):
        LockedExternalAwTV(suite/'shared_r.pt', binding, lambda _: None)


def _complete_gr_worker(config, output, binding):
    import json
    from comparison import DESIGN
    directory = Path(output)/'outputs'/'fixture'
    directory.mkdir(parents=True)
    steps = [dict(event='tv_comparison_step', global_step=s, coefficient=binding['coefficient'],
        weight_sha256=binding['initial_weight_sha256'], updates=0, tv_loss=.1,
        own_ramp=min(1., (s-5000)/200), blend=min(1., (s-5000)/1000))
        for s in [5001, *range(5100, 15001, 100)]]
    records = [dict(event='gr_locked_setup', global_step=0, binding=binding), *steps,
        dict(event='growth_budget_verified', cap=300000, final_count=300000, observed_steps=15000, exact_checks=10001),
        {'train/regularization_loss': .1}]
    records += [dict(event='test', global_step=s, **{
        'test/psnr_3d': 32. if s == 12000 else 30.,
        'test/ssim_3d': .85 if s == 12000 else .8,
        'test/vol_mse': .0006 if s == 12000 else .001})
        for s in [1, *range(100, 15001, 100)]]
    (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    initial = dict(design=DESIGN, method=config['initialization_method'], consensus_enabled=False,
        reference_method='none', reference_sha256=None, initial_sha256='initial',
        sart_tv_solver_seconds=1. if config['initialization_method'] == 'sart_tv' else 0.,
        observed_sha256='same_rays', data_sha256='same_data', scientific_sources={'source': 'same'},
        psnr_3d=20., ssim_3d=.6, vol_mse=.01, ray_mse=.001, method_seconds=2., consensus_preparation_seconds=0.)
    run = dict(status='completed', stop_reason='max_iter', stopped_iteration=15000, max_iter=15000,
        config=config, shared_regularizer=binding, initialization=initial,
        output_directory=str(directory), best_iteration=12000,
        final_metrics=dict(psnr_3d=30., ssim_3d=.8, vol_mse=.001))
    run.update({'test/best_psnr_3d': 32., 'test/best_ssim_3d': .85, 'test/best_vol_mse': .0006})
    (directory/'train_summary.json').write_text(json.dumps(run))
    return directory


def test_gr_pair_schedules_exactly_two_new_trajectories_and_skips_complete(gr_case, monkeypatch):
    import json
    import yaml
    import subprocess
    from types import SimpleNamespace
    from comparison import run_gr_pair, report_gr_pair
    suite, manifest, _ = gr_case
    calls = []
    def execute(command, **kwargs):
        cfg = yaml.safe_load(Path(command[command.index('--config')+1]).read_text())
        assert '--resume' not in command and '--fork-step' not in command
        calls.append(cfg['initialization_method'])
        _complete_gr_worker(cfg, command[command.index('--output_path')+1], manifest['binding'])
    monkeypatch.setattr(subprocess, 'run', execute)
    opts = SimpleNamespace(output_path=str(suite), gr_report=False, r_source_suite=None,
        dry_run=True, retry_failed=False, gpu_ids='0', wandb_project='test', wandb_entity='')
    assert not run_gr_pair(opts)['all_complete'] and not calls
    opts.dry_run = False
    report = run_gr_pair(opts)
    assert calls == ['fbp', 'sart_tv'] and report['shared_R_verified'] and report['all_complete']
    assert {r['backbone'] for r in report['rows']} == {'G+R'}
    run_gr_pair(opts)
    assert calls == ['fbp', 'sart_tv']
    summary = Path(report['rows'][1]['run_directory'])/'train_summary.json'
    original_summary = summary.read_text()
    changed = json.loads(original_summary)
    changed['test/best_ssim_3d'] = .86
    summary.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='SSIM/MSE at the best PSNR step'):
        report_gr_pair(suite)
    summary.write_text(original_summary)
    log = Path(report['rows'][1]['run_directory'])/'train_log.jsonl'
    records = [json.loads(x) for x in log.read_text().splitlines()]
    records[1]['coefficient'] *= 2
    log.write_text(''.join(json.dumps(x)+'\n' for x in records))
    with pytest.raises(ValueError, match='R was not fixed'):
        report_gr_pair(suite)


class _Forward:
    def back_projection(self, rays):
        return (rays[:, 0, :, :, None].expand(-1, -1, -1, 4)
                + rays[:, 1, :, None, :].expand(-1, -1, 4, -1))


class _Projector:
    forward_projector = _Forward()

    def forward_project(self, volume):
        return torch.stack((volume.sum(-1), volume.sum(-2)), dim=1)


def test_formal_sart_hook_replaces_full_initializer_and_reuses_exact_prefix(tmp_path, monkeypatch):
    import json
    import textwrap
    import numpy as np
    from types import SimpleNamespace
    from tools import run_v2_full_parallel as p
    from projection_protocol import downsample_initial_volume
    from consensus_prior import prior as solver
    cfg = dict(p._sart_full_method_templates()['W_growth_full'], img_size=[4]*3)
    fbp = torch.zeros(1, 4, 4, 4, 1)
    truth = torch.zeros(1, 4, 4, 4)
    truth[:, 1:3, 1:3, 1:3] = 1
    projector = _Projector()
    observed = projector.forward_project(truth)
    prefix, continued = tmp_path/'prefix', tmp_path/'continued'
    prefix.mkdir()
    continued.mkdir()
    def log(path, item):
        with Path(path).open('a') as stream:
            stream.write(json.dumps(item)+'\n')
    captured = []
    model = SimpleNamespace(create_from_fbp=lambda volume, **_: captured.append(volume.clone()))
    ns = dict(config=cfg, opts=SimpleNamespace(resume=''), fbp_recon=fbp, projs=observed,
        ct_projector=projector, output_directory=str(prefix), append_jsonl=log,
        train_log_path=prefix/'train_log.jsonl', fixed_count=0, gaussians=model,
        initialization_downsample_mode='interleaved', downsample_initial_volume=downsample_initial_volume)
    source = p._instrument_full_method_sart((p.ROOT/'train_ct_recon.py').read_text(encoding='utf-8-sig'))
    ast.parse(source, feature_version=(3, 9))
    begin = source.index('    fbp_recon_low_reso = downsample_initial_volume(')
    end = source.index('    gaussians.training_setup(op)', begin)
    exec(textwrap.dedent(source[begin:end]), ns)
    assert captured[0].shape == fbp.shape and not torch.equal(captured[0], fbp)
    assert torch.count_nonzero(fbp) == 0  # original FBP remains available for diagnostics
    before = p._audit_sart_initialization(prefix, cfg, False)
    assert before['settings'] == cfg['sart_tv_initialization']
    def no_recompute(*_, **__):
        raise AssertionError('Continuation must use its own saved SART initializer')
    monkeypatch.setattr(solver, 'sart_tv', no_recompute)
    ns.update(opts=SimpleNamespace(resume=str(prefix/'checkpoints/last_model.pth')),
              output_directory=str(continued), train_log_path=continued/'train_log.jsonl')
    exec(textwrap.dedent(source[begin:end]), ns)
    assert torch.equal(captured[0], captured[1])
    after = p._audit_sart_initialization(continued, cfg, True)
    assert after['volume_sha256'] == before['volume_sha256']
    initial = np.load(prefix/'initial_volume.npy')
    np.save(prefix/'initial_volume.npy', initial+.01)
    with pytest.raises(ValueError, match='volume changed'):
        p._full_method_sart_initialization(ns)


def test_sart_tv_reduces_observed_ray_error():
    projector = _Projector()
    truth = torch.zeros(1, 4, 4, 4)
    truth[:, 1:3, 1:3, 1:3] = 1
    rays = projector.forward_project(truth)
    initial = torch.zeros_like(truth)
    result = sart_tv(projector, rays, initial, sweeps=3, relaxation=0.5,
                     tv_strength=0.005, tv_steps=8)
    assert result.shape == truth.shape
    assert torch.isfinite(result).all()
    assert torch.mean((projector.forward_project(result)-rays)**2) < 0.2 * torch.mean(rays**2)


def test_tv_prox_smooths_and_consensus_updates_gaussian_volume():
    initial = torch.zeros(1, 6, 6, 6)
    initial[:, 2:4, 2:4, 2:4] = 1
    smooth = tv_prox(initial, 0.1, 40)
    assert sum(smooth.diff(dim=axis).abs().sum() for axis in (-1, -2, -3)) < sum(
        initial.diff(dim=axis).abs().sum() for axis in (-1, -2, -3))
    settings = ConsensusSettings.from_dict(dict(strength=0.1, weight=0.5, steps=20,
        interval=3, edge_scale=0.1, edge_minimum=0.2, tv_fraction=0.5))
    prior = DualRegularizationConsensus(initial, [initial[:, ::2, ::2, ::2]], settings)
    volume = initial.clone().requires_grad_(True)
    loss = prior.loss(volume, 0, 'full')
    loss.backward()
    assert loss > 0 and volume.grad.abs().sum() > 0
    state = prior.state_dict()
    restored = DualRegularizationConsensus(initial, [initial[:, ::2, ::2, ::2]], settings)
    restored.load_state_dict(state)
    assert torch.equal(restored.cache['full'], state['targets']['full'])
    assert restored.last_refresh == prior.last_refresh


def test_odd_low_resolution_phase_refreshes_after_its_own_interval():
    initial = torch.zeros(1, 6, 6, 6)
    phase = initial[:, ::2, ::2, ::2]
    settings = ConsensusSettings.from_dict(dict(interval=10))
    prior = DualRegularizationConsensus(initial, [phase] * 8, settings)
    prior.loss(phase, 1, 1)
    first = prior.cache['low_1'].clone()
    changed = phase + 0.5
    prior.loss(changed, 9, 1)
    assert torch.equal(first, prior.cache['low_1'])
    prior.loss(changed, 17, 1)
    assert not torch.equal(first, prior.cache['low_1'])
    assert prior.last_refresh['low_1'] == 17
