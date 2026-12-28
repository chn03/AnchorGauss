"""Scheduling tests: no GPU training or MedGemma inference is performed."""
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from tools import run_v2_full_parallel as parallel
from tools import ablate_architecture as arch
from test_v2_full_rerun import history, complete_new_baseline

_REAL_CAPACITY_LOAD = parallel.capacity.load_row


def test_all_ablation_report_deduplicates_runs_not_condition_names(tmp_path, monkeypatch):
    def point(psnr, ssim, mse):
        return dict(zip(arch.METRICS, (psnr, ssim, mse)))

    def save(name, document):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding='utf-8')
        return path

    shared = '/deleted/server/baseline/t4'
    early, peak, final = point(25, .91, .003), point(30, .8, .001), point(28, .9, .002)
    save('rerun_manifest.json', dict(scene='abdomen', views=6, seed=2027))
    original = save('full_rerun_report.json', dict(rows=[dict(condition='T4_growth_edge',
        status='complete', directory=shared, evaluations={'100': early, '5500': peak, '15000': final})]))
    save('body_reconstruction_v1/body_reconstruction_report.json', dict(
        control=dict(condition='T4_growth_edge', status='complete', directory=shared,
                     evaluations={'5500': peak, '15000': final}),
        branch=dict(condition='B1_body_sampling', status='complete', directory='/deleted/server/b1',
                    evaluations={'5500': point(30.02, .802, .00099)})))
    save('module_ablation_v1/abdomen/module_report.json', dict(rows=[dict(condition='T4_alias',
        directory=shared, status='complete', module_label='B+G+R', G=1, R=1,
        paper_best=dict(step=5500, **peak))]))
    (tmp_path/'module_ablation_v1/abdomen/module_summary.csv').write_text(
        'condition,status,best_step,psnr,ssim,mse\nabdomen/T4_alias,complete,5500,30,0.8,0.001\n', encoding='utf-8')
    save('awtv_refinement_v1/awtv_refinement_report.json', dict(runs=[dict(condition='AW_dynamic_001',
        status='complete', directory='/deleted/server/aw', paper_best=dict(step=15000, **point(32, .89, .0006)))],
        contrasts=[dict(child='AW_dynamic_001', parent='T4_growth_edge', factor_attribution_eligible=False,
                        failed_pair_checks=['reference_sha256', 'initial_weight_sha256'])]))
    save('baseline/transfer_report.json', dict(rows=[dict(condition='T4_growth_edge',
        directory='/different/independent/t4', status='complete', evaluations={'100': early})]))
    save('full_method_grid_v1/full_method_report.json', dict(rows=[dict(method='Full_SART_TV',
        scene='chest', views=8, seed=2027, status='pending_warmups', paper_best=None)]))
    before = original.read_bytes()
    monkeypatch.setattr(parallel.full, 'prepare', lambda *_: pytest.fail('Unexpected training preparation'))
    monkeypatch.setattr(arch, 'verify_suite', lambda *_: pytest.fail('Unexpected historical verification'))
    report = parallel.run(parallel.parse_args(['--all-ablation-report', '--suite', str(tmp_path)]))
    assert len(report['rows']) == 5
    row = next(r for r in report['rows'] if r['run_directory'] == shared)
    assert row['best_step'] == 5500 and row['best_psnr'] == 30
    assert row['best_ssim'] == .8 and row['best_mse'] == .001  # same step, not independent SSIM maximum
    assert row['final_15000_psnr'] == 28 and row['last_step'] == 15000
    assert row['evaluation_count'] == 3 and row['seed'] == 2027 and row['views'] == 6
    assert set(row['condition_aliases'].split(';')) == {'T4_growth_edge', 'T4_alias'}
    assert set(row['experiment_families'].split(';')) == {'full_rerun', 'body_reconstruction_v1', 'module_ablation_v1'}
    assert row['G'] == row['R'] == 1
    aw = next(r for r in report['rows'] if r['condition'] == 'AW_dynamic_001')
    assert json.loads(aw['pair_audits'])[0]['factor_attribution_eligible'] is False
    assert 'reference_sha256' in aw['pair_audits']
    grid = next(r for r in report['rows'] if r['scene'] == 'chest')
    assert grid['views'] == 8 and grid['status'] == 'pending_warmups' and grid['best_psnr'] is None
    assert original.read_bytes() == before
    assert Path(report['output']).read_bytes().startswith(b'\xef\xbb\xbf')
    again = parallel.report_all_ablations(tmp_path)
    assert again['rows'] == report['rows'] and not again['warnings']


def test_all_ablation_report_uses_latest_receipt_logs_without_clearing_audits(tmp_path):
    import os
    suite = tmp_path/'tv_comparison_v1'
    suite.mkdir()
    exp = dict(id='abdomen_v6_L_awtv', condition='L_awtv', scene='abdomen', views=6, seed=2027,
               expected_steps=15000, settings=dict(eta=.03))
    (suite/'manifest.json').write_text(json.dumps(dict(experiments=[exp])), encoding='utf-8')
    attempt = suite/'runs/abdomen_v6_L_awtv_s2027/attempt_001'
    directory = attempt/'output/run'
    directory.mkdir(parents=True)
    def point(step, psnr):
        return dict(event='test', global_step=step, **dict(zip(arch.METRICS, (psnr, .8, .001))))
    records = [point(5100, 30), *[point(s, 31) for s in range(14000, 15001, 100)],
               dict(event='train', global_step=15001), dict(event='run_end', stop_reason='max_iter')]
    (directory/'train_log.jsonl').write_text('\n'.join(map(json.dumps, records))+'\n{"event":', encoding='utf-8')
    receipt = attempt/'result.json'
    receipt.write_text(json.dumps(dict(status='complete', run_directory=str(directory.relative_to(suite)))), encoding='utf-8')
    saved = suite/'tv_comparison_report.json'
    saved.write_text(json.dumps(dict(runs=[dict(exp, directory=str(directory), status='not_run')])), encoding='utf-8')
    os.utime(saved, (1, 1))  # stale report predates a successfully completed attempt
    report = parallel.report_all_ablations(tmp_path)
    assert len(report['rows']) == 1
    row = report['rows'][0]
    assert row['status'] == 'complete' and row['best_step'] == 14000
    assert row['best_scope'] == 'saved_evaluations:5100..15000' and row['evaluation_count'] == 12
    assert row['late_mean_psnr'] == 31 and row['last_step'] == 15000
    assert json.loads(row['settings']) == dict(eta=.03)
    saved.write_text(json.dumps(dict(runs=[dict(exp, directory=str(directory), status='invalid',
                                              audit_errors=['bad_reference'])])), encoding='utf-8')
    os.utime(saved, (1, 1))
    row = parallel.report_all_ablations(tmp_path)['rows'][0]
    assert row['status'] == 'invalid' and 'bad_reference' in row['notes']


def test_all_ablation_report_legacy_final_only_and_broken_reports(tmp_path):
    import csv
    folder = tmp_path/'timing_ablation_v1'
    folder.mkdir()
    (folder/'timing_summary.csv').write_text('condition,status,final_psnr,final_ssim,final_mse\nA_T0,complete,27.5,0.8,0.001\n', encoding='utf-8')
    other = tmp_path/'baseline'
    other.mkdir()
    (other/'transfer_summary.csv').write_text('condition,status,best_step,psnr,ssim,mse\nC0_native,complete,3400,23.4,0.61,0.0045\n', encoding='utf-8')
    (other/'broken_report.json').write_text('{"runs":', encoding='utf-8')
    (tmp_path/'missing_report_v1').mkdir()
    report = parallel.report_all_ablations(tmp_path)
    assert len(report['rows']) == 2
    final = next(r for r in report['rows'] if r['condition'] == 'A_T0')
    assert final['best_step'] is None and final['best_psnr'] is None
    assert final['final_15000_psnr'] == 27.5 and final['last_step'] == 15000
    best = next(r for r in report['rows'] if r['condition'] == 'C0_native')
    assert best['best_step'] == 3400 and best['best_ssim'] == .61 and best['final_15000_psnr'] is None
    assert any('broken_report.json' in w for w in report['warnings'])
    assert any('missing_report_v1' in w for w in report['warnings'])
    with Path(report['output']).open(encoding='utf-8-sig', newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_all_ablation_report_flags_conflicting_snapshots_and_keeps_seeds(tmp_path):
    import os
    for name, score, stamp in (('old', 32, 1), ('new', 30, 2)):
        folder = tmp_path/name
        folder.mkdir()
        rows = [dict(condition='R', directory='/server/one', seed=2027, status='complete',
                     paper_best=dict(step=15000, **dict(zip(arch.METRICS, (score, .8, .001)))))]
        if name == 'new':
            rows.append(dict(condition='R', directory='/server/two', seed=2028, status='complete',
                             paper_best=dict(step=15000, **dict(zip(arch.METRICS, (29, .79, .002))))))
        path = folder/'module_report.json'
        path.write_text(json.dumps(dict(rows=rows)), encoding='utf-8')
        os.utime(path, (stamp, stamp))
    report = parallel.report_all_ablations(tmp_path)
    assert len(report['rows']) == 2
    row = next(r for r in report['rows'] if r['seed'] == 2027)
    assert row['best_psnr'] == 30 and 'conflicting_saved_steps=15000' in row['notes']
    with pytest.raises(FileNotFoundError):
        parallel.report_all_ablations(tmp_path/'absent')
    empty = tmp_path/'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='No experiment rows'):
        parallel.report_all_ablations(empty)
    assert not (empty/'all_ablation_results.csv').exists()


@pytest.fixture(scope='module')
def ilv_import(tmp_path_factory):
    import nibabel as nib
    import numpy as np
    converter = parallel._ilv_example_converter()
    ilv_case_info, prepare_ilv_example = converter.ilv_case_info, converter.prepare_ilv_example
    root = tmp_path_factory.mktemp('ilv_import')
    axes = np.arange(256, dtype=np.float32)
    xyz = axes[:, None, None] + 10*axes[None, :, None] + 100*axes[None, None, :]
    image = nib.Nifti1Image(xyz, np.diag([-2., -2., 2., 1.]))
    for info in ilv_case_info().values():
        path = root/'example'/info['source_relative']
        path.parent.mkdir(parents=True)
        nib.save(image, path)
    output = root/'canonical'
    prepare_ilv_example(root/'example', output)
    return root/'example', output


def test_ilv_import_orientation_fov_provenance_and_reuse(ilv_import, tmp_path):
    import numpy as np
    converter = parallel._ilv_example_converter()
    ilv_case_info, prepare_ilv_example, validate_ilv_example = converter.ilv_case_info, converter.prepare_ilv_example, converter.validate_ilv_example
    source, output = ilv_import
    record = validate_ilv_example(output)
    assert len(record['cases']) == 6
    assert {c['dataset'] for c in record['cases'].values()} == {'amos', 'atlas', 'ribfrac', 'rsna2023'}
    first = next(iter(ilv_case_info()))
    with np.load(output/(first+'.npz')) as archive:
        volume = archive['data']
    # LPS -> RAS flips X/Y only; ZYX storage and all eight source corners survive.
    assert volume.shape == (128, 128, 128) and volume.dtype == np.float32
    extent = 254*111
    assert volume[0, 0, 0] == pytest.approx(254*11/extent)
    assert volume[0, 127, 127] == 0
    assert volume[127, 0, 0] == 1
    assert volume[127, 127, 127] == pytest.approx(254*100/extent)
    metadata = json.loads((output/(first+'.json')).read_text())
    assert metadata['source_axcodes'] == ['L', 'P', 'S']
    stamps = {p.name: p.stat().st_mtime_ns for p in output.iterdir()}
    assert prepare_ilv_example(source, output) == record
    assert stamps == {p.name: p.stat().st_mtime_ns for p in output.iterdir()}
    with pytest.raises(FileNotFoundError, match='Missing ILV examples'):
        prepare_ilv_example(tmp_path/'missing', tmp_path/'no_partial_output')
    assert not (tmp_path/'no_partial_output').exists()


def test_ilv_full_method_dry_run_scope_and_guardrails(ilv_import, tmp_path, capsys):
    import copy
    ilv_case_info = parallel._ilv_example_converter().ilv_case_info
    _, data = ilv_import
    suite = tmp_path/'external'
    args = parallel.parse_args(['--full-method', '--ilv-example', '--suite', str(suite),
                                '--data-dir', str(data), '--dry-run', '--wandb-mode', 'disabled'])
    report = parallel.run(args)
    manifest = parallel.verify_full_method(suite)
    assert manifest['case_info'] == ilv_case_info()
    assert len(manifest['cells']) == 18 and len(manifest['experiments']) == 54
    assert capsys.readouterr().out.count('--sart-full-method-worker') == 36
    assert not report['all_complete'] and all(r['paper_best'] is None for r in report['rows'])
    for groups in report['dataset_aggregates'].values():
        assert {k: v['case_count'] for k, v in groups.items()} == dict(amos=1, atlas=3, ribfrac=1, rsna2023=1)
        assert all(v['mean_best'] is None for v in groups.values())
    for exp in manifest['experiments']:
        cfg = parallel.capacity.read_config(suite, exp)
        assert cfg['img_size'] == [128]*3 and cfg['num_proj'] == cfg['val_proj_num'] == exp['views']
        assert cfg['data'] == exp['scene'] and 'med_guidance' not in cfg
        assert cfg['early_stop_patience'] == 0 and cfg['max_iter'] == 15000
    changed = copy.deepcopy(manifest)
    changed['case_info'].pop(next(iter(changed['case_info'])))
    with pytest.raises(ValueError, match='all six cases'):
        parallel._full_method_cohort(changed)
    assert parallel.parse_args(['--full-method', '--ilv-example']).suite == parallel.ILV_FULL_METHOD_DEFAULT
    with pytest.raises(SystemExit):
        parallel.parse_args(['--ilv-example'])
    with pytest.raises(ValueError, match='requires --data-dir'):
        parallel.prepare_full_method(tmp_path/'missing_data', ilv_example=True)
    path = suite/manifest['cells'][0]['config']
    contents = path.read_bytes()
    try:
        path.write_bytes(contents+b'\n# changed\n')
        with pytest.raises(ValueError, match='Config changed'):
            parallel.verify_full_method(suite)
    finally:
        path.write_bytes(contents)


def test_cross_dataset_baselines_plan_all_54_without_gpu(ilv_import, tmp_path, capsys):
    import ast
    import yaml
    from tools import ablate_v2_transfer_batch as batch
    _, data = ilv_import
    args = parallel.parse_args(['--cross-dataset-baselines', '--suite', str(tmp_path/'baselines'),
        '--data-dir', str(data), '--baseline-projection-dir', str(tmp_path/'projections'), '--dry-run'])
    report = parallel.run(args)
    output = capsys.readouterr().out
    manifest = batch.verify_cross_baselines(args.suite)
    assert len(manifest['cells']) == 54 and output.count('--cross-baseline-worker') == 72
    assert not report['all_complete'] and all(r['status'] == 'pending' for r in report['rows'])
    assert all(len([c for c in manifest['cells'] if c['method'] == m]) == 18 for m in batch.CROSS_METHODS)
    for cell in manifest['cells']:
        cfg = yaml.safe_load((args.suite/cell['config']).read_text())
        if cell['method'] == '3dgr':
            assert cfg['num_proj'] == cfg['val_proj_num'] == cell['views']
            assert cfg['max_iter'] == 15000 and cfg['early_stop_patience'] == 0
            assert 'shared_regularizer' not in cfg and 'med_guidance' not in cfg
            assert cfg['cross_dataset_training_targets'] == 'native_gt_derived_multiresolution'
        elif cell['method'] == 'r2-gaussian':
            assert cfg['iterations'] == 15000 and cfg['max_num_gaussians'] == 500000
            assert cfg['lambda_tv'] == .05 and cfg['lambda_dssim'] == .25
        else:
            assert cfg['random_encoder'] and cfg['selection_metric'] == 'psnr_3d' and cfg['start_fine'] == 0
    for method, root in batch._cross_paths().items():
        if method == 'ilv':
            continue
        source = (root/('train_ct_recon.py' if method == '3dgr' else 'train.py')).read_text(encoding='utf-8-sig')
        rewritten = batch.instrument_cross_trainer(source, method)
        ast.parse(rewritten)
        if method == 'r2-gaussian':
            old = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'training')
            new = next(n for n in ast.parse(rewritten).body if isinstance(n, ast.FunctionDef) and n.name == 'training')
            assert ast.dump(old) == ast.dump(new)  # Optimizer/loss/density-control body is untouched.


def test_cross_dataset_shared_acquisition_generation_and_reuse(ilv_import, tmp_path, monkeypatch):
    import os
    import numpy as np
    import sys
    converter = parallel._ilv_example_converter()
    from ct_protocol import prepare_data
    from tools import ablate_v2_transfer_batch as batch
    _, data = ilv_import
    imported = converter.validate_ilv_example(data)
    first = next(iter(imported['cases']))
    selected = dict(imported, cases={first: imported['cases'][first]})
    monkeypatch.setattr(converter, 'validate_ilv_example', lambda _: selected)
    monkeypatch.setitem(sys.modules, 'astra', SimpleNamespace(set_gpu_index=lambda _: None))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '99')
    calls = []
    def project(volume, angles):
        assert 'CUDA_VISIBLE_DEVICES' not in os.environ
        calls.append((volume.copy(), angles.copy()))
        x = np.arange(512, dtype=np.float32)[None, None, :]
        return np.ascontiguousarray(np.broadcast_to(.01+x*.00001+angles[:, None, None]*.001,
                                                    (len(angles), 512, 512)))
    monkeypatch.setattr(prepare_data, 'project_astra', project)
    output = tmp_path/'observations'
    batch.prepare_cross_projections(data, output)
    assert len(calls) == 1 and len(list(output.glob('*.pickle'))) == 3
    for views in (6, 8, 10):
        path = output/f'{first}_{views}.pickle'
        acquisition = batch._cross_acquisition(path, data/(first+'.npz'), imported['cases'][first]['npz_sha256'])
        assert acquisition['numTrain'] == acquisition['numVal'] == views
        np.testing.assert_array_equal(acquisition['image'], calls[0][0].transpose(2, 1, 0))
    stamps = {p.name: p.stat().st_mtime_ns for p in output.iterdir()}
    batch.prepare_cross_projections(data, output)
    assert len(calls) == 1 and stamps == {p.name: p.stat().st_mtime_ns for p in output.iterdir()}
    path = output/f'{first}_6.pickle'
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='receipt changed'):
        batch.prepare_cross_projections(data, output)


def _cross_baseline_fixture(attempt, cell):
    import csv
    import numpy as np
    from PIL import Image
    from tools import ablate_v2_transfer_batch as batch
    score = dict(amos=40., atlas=60., ribfrac=45., rsna2023=50.)[cell['dataset']]
    history = attempt/'ilv'/cell['scene']/'metrics.csv' if cell['method'] == 'ilv' else attempt/'common_metrics.csv'
    history.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(step=s, psnr_3d=score if s == 100 else score-1, ssim_3d=.8, vol_mse=.01)
            for s in [1, *range(100, 15001, 100)]]
    with history.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for role, path in batch._cross_result_paths(attempt, cell).items():
        path.mkdir(parents=True, exist_ok=True)
        row = rows[1] if role == 'best' else rows[-1]
        metrics = {k: row[k] for k in ('psnr_3d', 'ssim_3d', 'vol_mse')}
        arch.dump_json(path/'metrics.json', dict(method=cell['method'], category=cell['scene'],
            val_proj_views=cell['views'], step=row['step'], metrics=metrics,
            selection_metric='psnr_3d' if role == 'best' else 'fixed_step',
            context=dict(source_volume_sha256=cell['source_sha256']), acquisition_protocol=parallel.transfer.v2.protocol_record()))
        np.save(path/'image_pred.npy', np.zeros((8, 8, 8), dtype=np.float32))
        np.savez_compressed(path/'volume_pred_zyx.npz', data=np.zeros((8, 8, 8), dtype=np.float32))
        np.save(path/'proj_pred.npy', np.zeros((cell['views'], 12, 12), dtype=np.float32))
        for name in ('reconstruction_xyz_gt_pred.png', 'novel_view_synthesis_gt_pred.png'):
            Image.new('L', (4, 4)).save(path/name)


@pytest.mark.parametrize('log_exists', [True, False])
def test_cross_dataset_failure_shows_worker_error_and_preserves_exception(tmp_path, monkeypatch, capsys, log_exists):
    import subprocess
    from tools import ablate_v2_transfer_batch as batch
    attempt = tmp_path/'runs/r2-gaussian/amos_amos_5387_v6/attempt_001'
    attempt.mkdir(parents=True)
    receipt = attempt/'result.json'
    receipt.write_text('{"status":"failed","finished":"now"}', encoding='utf-8')
    before = receipt.read_bytes()
    log = attempt/'console.log'
    if log_exists:
        log.write_text('old output outside tail\n' + 'progress\n'*80 +
                       "ModuleNotFoundError: No module named 'tigre'\n", encoding='utf-8')
    error = subprocess.CalledProcessError(1, ['python', 'worker.py', '--attempt', str(attempt), '--stage', 'init'])
    def fail(_):
        raise error
    monkeypatch.setattr(batch, 'run_cross_baselines', fail)
    args = parallel.parse_args(['--cross-dataset-baselines', '--baseline-methods', 'r2-gaussian'])
    with pytest.raises(subprocess.CalledProcessError) as caught:
        parallel.run(args)
    assert caught.value is error
    output = capsys.readouterr().err
    assert 'stage=init, exit=1' in output and str(log) in output
    if log_exists:
        assert "ModuleNotFoundError: No module named 'tigre'" in output
        assert 'old output outside tail' not in output
    else:
        assert 'Cannot read worker log:' in output
    assert receipt.read_bytes() == before


@pytest.fixture
def r2_launcher():
    import importlib.util
    path = parallel.ROOT.parent/'r2_gaussian/data_generator/naf_dataset/initialize_pcd_all.py'
    spec = importlib.util.spec_from_file_location('native_r2_launcher_test', path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


@pytest.fixture
def r2_completed_initialization(tmp_path):
    import numpy as np
    acquisition = tmp_path/'source.pickle'
    acquisition.write_bytes(b'fixed acquisition')
    cell = dict(method='r2-gaussian', key='amos_amos_5387_v6', acquisition=str(acquisition))
    previous = tmp_path/'runs/r2-gaussian'/cell['key']/'attempt_007'
    current = previous.with_name('attempt_008')
    previous.mkdir(parents=True)
    current.mkdir()
    np.save(previous/'initial_points.npy', np.ones((50000, 4), dtype=np.float64))
    receipt = dict(method='fdk', seed=2027, acquisition_sha256=arch.digest(acquisition),
                   points_sha256=arch.digest(previous/'initial_points.npy'))
    arch.dump_json(previous/'initialization.json', receipt)
    arch.dump_json(previous/'result.json', dict(status='failed', finished='now',
        method='r2-gaussian', cell=cell['key'], acquisition_sha256=arch.digest(acquisition),
        error='CalledProcessError: '+str(['python', '--stage', 'train'])))
    return cell, previous, current


def test_cross_dataset_reuses_only_verified_completed_initialization(
        r2_completed_initialization, monkeypatch, capsys):
    import sys
    cell, previous, current = r2_completed_initialization
    before = {p.name: p.read_bytes() for p in previous.iterdir()}
    monkeypatch.setitem(sys.modules, 'tigre', None)
    monkeypatch.setitem(sys.modules, 'torch', None)
    def forbidden(*a, **k):
        raise AssertionError('A completed initialization must not run FDK again')
    monkeypatch.setattr(parallel, '_r2_fdk_check_inputs', forbidden)
    assert parallel._r2_initialize_native_fdk(cell, current, previous) == 0
    assert (current/'initial_points.npy').read_bytes() == before['initial_points.npy']
    assert (current/'initialization.json').read_bytes() == before['initialization.json']
    assert {p.name: p.read_bytes() for p in previous.iterdir()} == before
    evidence = json.loads((current/'initialization_reuse.json').read_text())
    assert evidence['source_attempt'] == str(previous)
    assert evidence['points_sha256'] == arch.digest(current/'initial_points.npy')
    assert 'REUSE verified R2 initialization: attempt_007; FDK skipped' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        parallel._r2_initialize_native_fdk(cell, current, previous)


@pytest.mark.parametrize('problem', ['points', 'source', 'seed'])
def test_cross_dataset_reuse_rejects_changed_initialization(r2_completed_initialization, problem):
    import numpy as np
    cell, previous, current = r2_completed_initialization
    if problem == 'points':
        np.save(previous/'initial_points.npy', np.full((50000, 4), 2., dtype=np.float64))
    else:
        receipt = json.loads((previous/'initialization.json').read_text())
        receipt['seed' if problem == 'seed' else 'acquisition_sha256'] = 2028 if problem == 'seed' else 'changed'
        arch.dump_json(previous/'initialization.json', receipt)
    with pytest.raises(ValueError, match='identity/hash mismatch'):
        parallel._r2_reuse_verified_initialization(cell, current)
    assert not list(current.iterdir())


@pytest.mark.parametrize('state', ['init_crashed', 'unfinished', 'complete'])
def test_cross_dataset_reuse_requires_proof_init_exited_successfully(r2_completed_initialization, state):
    cell, previous, current = r2_completed_initialization
    status = json.loads((previous/'result.json').read_text())
    if state == 'init_crashed':
        status['error'] = 'CalledProcessError: '+str(['python', '--stage', 'init'])
    elif state == 'unfinished':
        status.pop('finished')
    else:
        status['status'] = 'complete'
    arch.dump_json(previous/'result.json', status)
    assert not parallel._r2_reuse_verified_initialization(cell, current)
    assert not list(current.iterdir())


@pytest.mark.parametrize('version', ['11080', '11060'])
def test_cross_dataset_runtime_environment_uses_verified_toolkit_in_fresh_children(
        r2_launcher, tmp_path, monkeypatch, version):
    import os
    import sys
    cuda_home = tmp_path/'cuda'
    nvcc = cuda_home/'bin/nvcc'
    nvcc.parent.mkdir(parents=True)
    nvcc.touch()
    runtime = cuda_home/'lib64/libcudart.so.11.0'
    runtime.parent.mkdir()
    runtime.touch()
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(r2_launcher.shutil, 'which', lambda *a, **k: str(nvcc))
    environment = dict(PATH='fixture', CUDA_VISIBLE_DEVICES='2', CUDA_DEVICE_ORDER='PCI_BUS_ID',
        LD_PRELOAD='/old/lib/libcudart.so.11.0 /keep/libhelper.so',
        LD_LIBRARY_PATH=os.pathsep.join(['/conda/lib', '/extra/lib']), WANDB_MODE='offline')
    before = dict(environment)
    def probe(command, **kwargs):
        assert command[0] == sys.executable and command[1] == '-c'
        assert 'cudaRuntimeGetVersion' in command[2] and command[3] == str(runtime)
        assert kwargs['env'] == before and kwargs['timeout'] == 10 and kwargs['text']
        return version+'\n'
    monkeypatch.setattr(r2_launcher.subprocess, 'check_output', probe)
    actual = r2_launcher.cuda_runtime_environment(environment)
    assert environment == before and actual is not environment
    if version == '11080':
        assert actual['LD_PRELOAD'] == str(runtime.resolve())+' /keep/libhelper.so'
        assert actual['LD_LIBRARY_PATH'].split(os.pathsep)[0] == str(runtime.parent.resolve())
        for name in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'WANDB_MODE'):
            assert actual[name] == before[name]
    else:
        assert actual == before


def test_cross_dataset_runtime_launches_change_only_r2_workers(monkeypatch):
    import subprocess
    calls = []
    environment = dict(WANDB_MODE='offline', OMP_NUM_THREADS='1')
    def execute(command, **kwargs):
        calls.append((command, kwargs))
        if '--fail' in command:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, 'run', execute)
    monkeypatch.setattr(parallel, '_r2_cuda_environment',
        lambda env: dict(env, LD_PRELOAD='/cuda-11.8/lib64/libcudart.so.11.0'))
    with parallel._r2_runtime_launches():
        for method, stage in [('r2-gaussian', 'init'), ('r2-gaussian', 'train'),
                              ('3dgr', 'train'), ('ilv', 'train')]:
            command = ['python', 'entry.py', '--cross-baseline-worker', '--method', method,
                       '--stage', stage, '--gpu', '2']
            assert subprocess.run(command, env=environment, check=True).returncode == 0
    assert subprocess.run is execute and 'LD_PRELOAD' not in environment
    for index, (command, kwargs) in enumerate(calls):
        assert command[command.index('--gpu')+1] == '2' and kwargs['check']
        assert ('LD_PRELOAD' in kwargs['env']) == (index < 2)
        assert ('PYTHONFAULTHANDLER' in kwargs['env']) == (index < 2)
        assert kwargs['env']['WANDB_MODE'] == 'offline'
    with pytest.raises(subprocess.CalledProcessError):
        with parallel._r2_runtime_launches():
            subprocess.run(['python', '--cross-baseline-worker', '--method', 'r2-gaussian', '--fail'],
                           env=environment, check=True)
    assert subprocess.run is execute


def test_cross_dataset_native_batch_inherits_runtime_skips_complete_and_stops_on_error(
        r2_launcher, tmp_path, monkeypatch, capsys):
    import subprocess
    import sys
    import numpy as np
    for name in ('a', 'b'):
        (tmp_path/(name+'.pickle')).touch()
    completed = tmp_path/'init_a.npy'
    np.save(completed, np.ones((2, 4), dtype=np.float32))
    before = completed.read_bytes()
    monkeypatch.setattr(r2_launcher, 'cuda_runtime_environment',
        lambda env: dict(env, LD_PRELOAD='/cuda-11.8/lib64/libcudart.so.11.0'))
    calls = []
    def execute(command, **kwargs):
        assert command[0] == sys.executable and kwargs['check']
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '2'
        assert kwargs['env']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert kwargs['env']['CUDA_LAUNCH_BLOCKING'] == '1'
        assert kwargs['env']['LD_PRELOAD'] == '/cuda-11.8/lib64/libcudart.so.11.0'
        calls.append(command)
        np.save(command[command.index('--output')+1], np.ones((2, 4), dtype=np.float32))
    monkeypatch.setattr(r2_launcher.subprocess, 'run', execute)
    args = SimpleNamespace(data=str(tmp_path), device=2)
    init = SimpleNamespace(n_points=2, recon_method='fdk')
    r2_launcher.main(args, init)
    assert len(calls) == 1 and Path(calls[0][calls[0].index('--data')+1]).stem == 'b'
    assert completed.read_bytes() == before and (tmp_path/'init_b.npy').is_file()
    assert 'already exists; skip.' in capsys.readouterr().out
    for name in ('c', 'd'):
        (tmp_path/(name+'.pickle')).touch()
    calls.clear()
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(r2_launcher.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        r2_launcher.main(args, init)
    assert len(calls) == 1 and not (tmp_path/'init_d.npy').exists()
    assert 'complete.' not in capsys.readouterr().out


@pytest.mark.parametrize('failure', [None, 'gpu_error', 'invalid_points'])
def test_cross_dataset_r2_init_binds_tigre_gpu_in_actual_native_reconstruction(
        tmp_path, monkeypatch, capsys, failure):
    import os
    import runpy
    import sys
    from types import ModuleType
    import numpy as np
    from ct_protocol import sax_metadata, angle_arrays
    from tools import ablate_v2_transfer_batch as batch
    calls = []
    algorithms = ModuleType('tigre.algorithms')
    expected = np.linspace(0, 1, 64**3, dtype=np.float32).reshape(64, 64, 64)
    def original_fdk(projections, geometry, angles, **kwargs):
        assert kwargs['gpuids'].devices == [0]
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
        assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert projections.flags.c_contiguous and angles.flags.c_contiguous
        assert projections.dtype == angles.dtype == np.float32
        assert os.environ['CUDA_LAUNCH_BLOCKING'] == '1'
        calls.append((projections.copy(), geometry, angles.copy()))
        if failure == 'gpu_error':
            raise RuntimeError('CUDA initialization failed')
        if failure == 'invalid_points':
            return np.full_like(expected, np.inf)
        return expected
    algorithms.fdk = original_fdk
    gpu_module = ModuleType('tigre.utilities.gpu')
    class GpuIds:
        def __init__(self):
            self.devices = [0] if os.environ['CUDA_VISIBLE_DEVICES'] == '1' else []
    gpu_module.GpuIds = GpuIds
    tigre = ModuleType('tigre')
    tigre.__path__ = []
    tigre.algorithms = algorithms
    tigre.geometry = lambda **kw: SimpleNamespace(mode=kw['mode'])
    for name, module in {'tigre': tigre, 'tigre.algorithms': algorithms,
                         'tigre.utilities': ModuleType('tigre.utilities'),
                         'tigre.utilities.gpu': gpu_module,
                         'torch': None, 'open3d': None,
                         'xray_gaussian_rasterization_voxelization': None}.items():
        monkeypatch.setitem(sys.modules, name, module)
    projections = np.arange(6*512*512, dtype=np.float32).reshape(6, 512, 512)
    angles = angle_arrays(6)[0]
    data = sax_metadata((64, 64, 64), 6)
    data.update(image=np.zeros((64, 64, 64), dtype=np.float32),
                train=dict(projections=projections, angles=angles))
    monkeypatch.setattr(batch, '_cross_acquisition', lambda *a: data)
    suite = tmp_path/'suite'
    attempt = suite/'runs/r2-gaussian/amos_amos_5387_v6/attempt_001'
    attempt.mkdir(parents=True)
    (suite/'config.yaml').write_text('{}', encoding='utf-8')
    acquisition = tmp_path/'source.pickle'
    acquisition.write_bytes(b'fixture acquisition')
    cell = dict(method='r2-gaussian', key='amos_amos_5387_v6', config='config.yaml',
                acquisition=str(acquisition), source='fixture.npz', source_sha256='fixture')
    monkeypatch.setattr(batch, 'verify_cross_baselines', lambda _: dict(cells=[cell]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.delenv('CUDA_LAUNCH_BLOCKING', raising=False)
    monkeypatch.delenv('CUDA_DEVICE_ORDER', raising=False)
    argv = ['--method', 'r2-gaussian', '--stage', 'init', '--gpu', '1',
            '--suite', str(suite), '--cell', cell['key'], '--attempt', str(attempt)]
    monkeypatch.setattr(sys, 'argv', [str(parallel.__file__), '--cross-baseline-worker', *argv])
    if failure:
        exception = RuntimeError if failure == 'gpu_error' else ValueError
        message = 'CUDA initialization failed' if failure == 'gpu_error' else 'invalid points'
        with pytest.raises(exception, match=message):
            runpy.run_path(str(parallel.__file__), run_name='__main__')
        assert not (attempt/'initialization.json').exists()
        assert algorithms.fdk is original_fdk
        return
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(parallel.__file__), run_name='__main__')
    assert stopped.value.code == 0 and sys.modules['torch'] is None and sys.modules['open3d'] is None
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], (projections*15.625)[:, ::-1, :])
    np.testing.assert_array_equal(calls[0][2], angles)
    # Independent calculation checks native orientation, seed, sampling defaults,
    # coordinates and density scaling against the complete saved point cloud.
    volume = expected.transpose(2, 1, 0)
    indices = np.argwhere(volume > .05)
    sampled = indices[np.random.RandomState(2027).choice(len(indices), 50000, replace=False)]
    positions = sampled*(2/64)-1
    densities = volume[sampled[:, 0], sampled[:, 1], sampled[:, 2]]*.15
    points = np.concatenate([positions, densities[:, None]], axis=-1)
    np.testing.assert_array_equal(np.load(attempt/'initial_points.npy'), points)
    receipt = json.loads((attempt/'initialization.json').read_text())
    assert receipt['method'] == 'fdk' and receipt['seed'] == 2027
    assert receipt['acquisition_sha256'] == arch.digest(acquisition)
    assert receipt['points_sha256'] == arch.digest(attempt/'initial_points.npy')
    assert algorithms.fdk is original_fdk
    output = capsys.readouterr().out
    assert 'physical_gpu=1; CUDA_VISIBLE_DEVICES=1' in output
    assert 'TIGRE gpuids.devices=[0] (logical)' in output
    assert 'R2 initialization verified: 50000 points; receipt saved' in output
    with pytest.raises(ValueError, match='Physical GPU 9 is not exclusively visible'):
        parallel.run_cross_baseline_worker(['--method', 'r2-gaussian', '--stage', 'init', '--gpu', '9'])
    assert len(calls) == 1


@pytest.mark.parametrize('method,stage', [('r2-gaussian', 'train'), ('3dgr', 'train'), ('ilv', 'train')])
def test_cross_dataset_other_workers_do_not_load_tigre(monkeypatch, method, stage):
    import sys
    from tools import ablate_v2_transfer_batch as batch
    monkeypatch.setitem(sys.modules, 'tigre', None)
    argv = ['--method', method, '--stage', stage, '--gpu', '1']
    seen = []
    monkeypatch.setattr(batch, 'cross_baseline_worker', lambda value: seen.append(value) or 0)
    assert parallel.run_cross_baseline_worker(argv) == 0
    assert seen == [argv]


def test_cross_dataset_fdk_check_uses_native_scaled_inputs_without_torch(tmp_path, monkeypatch, capsys):
    import sys
    from types import ModuleType
    import numpy as np
    from ct_protocol import sax_metadata, angle_arrays
    from tools import ablate_v2_transfer_batch as batch
    data = sax_metadata((8, 8, 8), 6)
    projections = np.ones((6, 512, 512), dtype=np.float32)
    projections[:, 0, :] = 2
    angles = angle_arrays(6)[0]
    data.update(image=np.zeros((8, 8, 8), dtype=np.float32), train=dict(projections=projections, angles=angles))
    cell = dict(method='r2-gaussian', acquisition='fixture.pickle', source='fixture.npz', source_sha256='fixture')
    monkeypatch.setattr(batch, '_cross_acquisition', lambda *a: data)
    monkeypatch.setattr(batch, 'verify_cross_baselines', lambda *a: dict(cells=[cell]))
    tigre = ModuleType('tigre')
    tigre.__path__ = []
    tigre.geometry = lambda **kw: SimpleNamespace(mode=kw['mode'])
    algorithms = ModuleType('tigre.algorithms')
    gpu_module = ModuleType('tigre.utilities.gpu')
    gpu_module.GpuIds = lambda: SimpleNamespace(devices=[0])
    seen = []
    def fdk(values, geo, actual_angles, gpuids):
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
        assert gpuids.devices == [0] and values.flags.c_contiguous
        assert actual_angles.flags.c_contiguous and values.dtype == actual_angles.dtype == np.float32
        np.testing.assert_array_equal(actual_angles, angles)
        np.testing.assert_array_equal(values[:, -1, :], 31.25)
        np.testing.assert_array_equal(values[:, 0, :], 15.625)
        np.testing.assert_allclose(geo.sVoxel, [2, 2, 2])
        np.testing.assert_allclose(geo.dVoxel, [.25, .25, .25])
        np.testing.assert_allclose(geo.sDetector, [3, 3*np.sqrt(2)])
        assert geo.DSO == 15.625 and geo.DSD == 23.4375
        seen.append(geo)
        return np.zeros((8, 8, 8), dtype=np.float32)
    algorithms.fdk = fdk
    tigre.algorithms = algorithms
    for name, module in {'tigre': tigre, 'tigre.algorithms': algorithms,
                         'tigre.utilities': ModuleType('tigre.utilities'),
                         'tigre.utilities.gpu': gpu_module, 'torch': None}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '99')
    monkeypatch.delenv('CUDA_DEVICE_ORDER', raising=False)
    assert parallel._r2_fdk_check_worker(['--suite', str(tmp_path), '--gpu', '1', '--torch-context', 'off']) == 0
    assert len(seen) == 1 and not list(tmp_path.iterdir())
    output = capsys.readouterr().out
    assert 'torch_imported=False' in output and 'FDK CHECK PASS' in output


def test_cross_dataset_fdk_check_isolates_failures_and_preserves_attempts(tmp_path, monkeypatch, capsys):
    import subprocess
    from tools import ablate_v2_transfer_batch as batch
    suite = tmp_path/'suite'
    suite.mkdir()
    receipt = suite/'result.json'
    receipt.write_text('{"status":"failed","finished":"now"}', encoding='utf-8')
    before = receipt.read_bytes()
    cell = dict(method='r2-gaussian', key='amos_amos_5387_v6', acquisition='fixture.pickle',
                source='fixture.npz', source_sha256='fixture')
    monkeypatch.setattr(batch, '_cross_acquisition', lambda *a: {})
    monkeypatch.setattr(batch, 'verify_cross_baselines', lambda *a: dict(cells=[cell]))
    monkeypatch.setattr(parallel, '_r2_cuda_environment',
        lambda env: dict(env, LD_PRELOAD='/cuda-11.8/lib64/libcudart.so.11.0'))
    calls = []
    def execute(command, **kw):
        if command[0] in ('nvidia-smi', 'nvcc'):
            return SimpleNamespace(returncode=0, stdout='environment check\n', stderr='')
        assert '--r2-fdk-check-worker' in command and '--attempt' not in command
        assert command[command.index('--gpu')+1] == '1'
        assert kw['env']['CUDA_VISIBLE_DEVICES'] == '1'
        assert kw['env']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert kw['env']['LD_PRELOAD'] == '/cuda-11.8/lib64/libcudart.so.11.0'
        context = command[command.index('--torch-context')+1]
        blocking = kw['env']['CUDA_LAUNCH_BLOCKING']
        calls.append((context, blocking))
        return SimpleNamespace(returncode=int(blocking == '0'), stdout='probe output\n', stderr='')
    monkeypatch.setattr(subprocess, 'run', execute)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '99')
    args = parallel.parse_args(['--baseline-check-r2-init', '--suite', str(suite), '--gpus', '1'])
    assert parallel.run(args) == 1
    assert calls == [('off', '0'), ('off', '1'), ('on', '0'), ('on', '1')]
    assert receipt.read_bytes() == before and list(suite.iterdir()) == [receipt]
    output = capsys.readouterr().out
    assert output.count('FDK CHECK RESULT:') == 4
    args.dry_run = True
    assert parallel.run(args) == 0 and len(calls) == 4
    assert receipt.read_bytes() == before
    assert parallel.parse_args(['--baseline-check-r2-init']).suite.name == 'ilv_example_baselines_20261209'


def test_cross_dataset_cuda_memcheck_keeps_same_gpu_and_uses_no_torch(tmp_path, monkeypatch, capsys):
    import subprocess
    monkeypatch.setattr(parallel.shutil, 'which', lambda name: 'compute-sanitizer' if name == 'compute-sanitizer' else None)
    seen = []
    def execute(command, **kw):
        seen.append((command, kw))
        return SimpleNamespace(stdout='Invalid __global__ read in FDK kernel\n', stderr='', returncode=97)
    monkeypatch.setattr(subprocess, 'run', execute)
    argv = ['python', 'entry.py', '--r2-fdk-check-worker', '--suite', str(tmp_path),
            '--gpu', '1', '--torch-context', 'on']
    env = dict(CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_LAUNCH_BLOCKING='1')
    parallel._r2_fdk_sanitizer(argv, env)
    command, kw = seen[0]
    assert command[:5] == ['compute-sanitizer', '--tool', 'memcheck', '--error-exitcode', '97']
    assert command[command.index('--torch-context')+1] == 'off'
    assert command[command.index('--gpu')+1] == '1' and kw['env'] == env
    assert '--attempt' not in command and not list(tmp_path.iterdir())
    assert 'Invalid __global__ read' in capsys.readouterr().out


def test_cross_dataset_pipeline_completes_and_skips_all_methods(ilv_import, tmp_path, monkeypatch):
    from tools import ablate_v2_transfer_batch as batch
    _, data = ilv_import
    projections = tmp_path/'acquisitions'
    projections.mkdir()
    ilv_case_info = parallel._ilv_example_converter().ilv_case_info
    for scene in ilv_case_info():
        for views in (6, 8, 10):
            (projections/f'{scene}_{views}.pickle').write_bytes(b'mocked projection; no GPU numerics')
    monkeypatch.setattr(batch, '_cross_acquisition', lambda *a: {})
    calls = []
    def execute(cmd, **kwargs):
        attempt = Path(cmd[cmd.index('--attempt')+1])
        method, key, stage = (cmd[cmd.index(flag)+1] for flag in ('--method', '--cell', '--stage'))
        manifest = batch.verify_cross_baselines(attempt.parents[3])
        cell, = [c for c in manifest['cells'] if c['method'] == method and c['key'] == key]
        calls.append((method, key, stage))
        if stage == 'train':
            _cross_baseline_fixture(attempt, cell)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(batch.subprocess, 'run', execute)
    args = parallel.parse_args(['--cross-dataset-baselines', '--suite', str(tmp_path/'suite'),
        '--data-dir', str(data), '--baseline-projection-dir', str(projections), '--wandb-mode', 'disabled',
        '--workers-per-gpu', '2'])
    report = parallel.run(args)
    assert report['all_complete'] and len(calls) == 72
    assert sum(stage == 'init' for _, _, stage in calls) == 18
    for method in batch.CROSS_METHODS:
        for views in ('6', '8', '10'):
            aggregate = report['aggregates'][method][views]
            assert aggregate['case_mean']['psnr_3d'] == 52.5
            assert aggregate['dataset_macro_mean']['psnr_3d'] == 48.75
    parallel.run(args)
    assert len(calls) == 72
    manifest = batch.verify_cross_baselines(args.suite)
    cell = manifest['cells'][0]
    _, attempt, _ = batch._cross_attempt(args.suite, cell)
    (batch._cross_result_paths(attempt, cell)['best']/'image_pred.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact changed'):
        batch.report_cross_baselines(args.suite)


def test_cross_dataset_observer_uses_same_step_volume_and_images(tmp_path, monkeypatch):
    import numpy as np
    from ct_protocol import results
    from tools import ablate_v2_transfer_batch as batch
    original = results.save_result_bundle
    monkeypatch.setattr(results, 'save_result_bundle', lambda *a, **kw: original(*a, **dict(kw, tile_size=16)))
    gt = np.linspace(0, 1, 8**3, dtype=np.float32).reshape(8, 8, 8)
    projections = np.linspace(.01, .1, 6*12*12, dtype=np.float32).reshape(6, 12, 12)
    cell = dict(method='r2-gaussian', scene='test', views=6, source_sha256='a'*64)
    state = dict(attempt=tmp_path, cell=cell, truth_xyz=gt, angles=batch.v2.angle_arrays(6)[1], best_psnr=-float('inf'))
    for step, noise in ((1, .1), (100, .02), (15000, .05)):
        batch.cross_observe(state, gt+noise, step, pred_projections=projections, gt_projections=projections)
    best = json.loads((tmp_path/'results/best/metrics.json').read_text())
    final = json.loads((tmp_path/'results/final/metrics.json').read_text())
    assert best['step'] == 100 and final['step'] == 15000
    assert best['method'] == 'r2-gaussian' and best['metrics']['psnr_3d'] > final['metrics']['psnr_3d']
    assert best['context']['gt_derived_auxiliary_targets'] is False
    np.testing.assert_array_equal(np.load(tmp_path/'results/best/image_pred.npy'), np.clip(gt+.02, 0, 1))
    native = tmp_path/'native'
    native.mkdir()
    state.update(attempt=native, cell=dict(cell, method='3dgr'), best_psnr=-float('inf'))
    batch.cross_observe(state, gt+.02, 100, pred_projections=projections, gt_projections=projections)
    record = json.loads((native/'results/best/metrics.json').read_text())
    assert record['context']['gt_derived_auxiliary_targets'] is True


@pytest.fixture
def fresh_method(tmp_path, monkeypatch):
    import numpy as np
    dataset = tmp_path/'data'
    dataset.mkdir()
    volume = np.linspace(0, 1, 128**3, dtype=np.float32).reshape(128, 128, 128)
    for scene in parallel.INNOVATION_SCENES:
        np.savez_compressed(dataset/(scene+'.npz'), data=volume)
    return tmp_path/'formal', dataset


def _fixture_images(directory, step, values, tag):
    import numpy as np
    from PIL import Image
    out = directory/'images'/tag
    out.mkdir(parents=True, exist_ok=True)
    names = ['reconstruction_xyz_gt_pred.png', 'reconstruction_xyz_abs_error.png',
             'novel_view_synthesis_gt_pred.png', 'novel_view_synthesis_abs_error.png']
    for name in names:
        Image.new('L', (8, 8)).save(out/name)
    np.savez_compressed(out/'reconstruction.npz', data=np.zeros((8, 8, 8)))
    arch.dump_json(out/'metrics.json', dict(step=step, selection=tag, metrics=dict(zip(arch.METRICS, values)),
        files={n: arch.digest(out/n) for n in names+['reconstruction.npz']}))


def _complete_grid_warmup(suite, manifest, exp, raw_template):
    import copy
    import torch
    cfg = parallel.capacity.read_config(suite, exp)
    directory = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'/'outputs'/'fixture'
    (directory/'checkpoints').mkdir(parents=True)
    checkpoint = directory/'checkpoints/last_model.pth'
    torch.save(dict(iteration=5000, config=cfg, acquisition_protocol=manifest['acquisition_protocol']), checkpoint)
    records = [dict(event='test', global_step=s, **dict(zip(arch.METRICS, (35. if s == 4000 else 22., .7, .01))),
                    **{'test/gaussian_count': 300000}) for s in range(0, 5001, 100)]
    if exp['condition'] == 'W_fixed':
        records.append(dict(event='fixed_budget_verified', gaussian_count=300000, checks=5000, density_control=False))
        raw = copy.deepcopy(raw_template)
        raw['metadata']['checkpoint_sha256'] = arch.digest(checkpoint)
        torch.save(raw, directory/'checkpoints/frozen_volume_prior.pt')
    else:
        records.append(dict(event='growth_budget_verified', observed_steps=5000, exact_checks=1,
                            cap=300000, final_count=300000, peak_count=300000))
    train, val = parallel.transfer.v2.angle_arrays(exp['views'])
    records.append(dict(event='run_end', stopped_iteration=5000, stop_reason='stop_after_iter',
        acquisition_protocol=manifest['acquisition_protocol'],
        eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist())))
    (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    arch.dump_json(directory.parent.parent/'result.json', dict(status='complete', exit_code=0, finished='now',
        run_directory=directory.relative_to(suite).as_posix()))
    _fixture_images(directory, 4000, (35., .7, .01), 'best')
    _fixture_images(directory, 5000, (22., .7, .01), 'final')
    return checkpoint


def _cpu_functions(path, names):
    """Read actual implementations without importing training/GPU entry points."""
    import ast
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from skimage import img_as_ubyte
    from skimage.metrics import structural_similarity
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions} == set(names)
    ns = dict(np=np, torch=torch, cv2=cv2, Image=Image, img_as_ubyte=img_as_ubyte,
              compare_ssim=structural_similarity, structural_similarity=structural_similarity,
              get_mse=lambda x, y: torch.mean((x-y)**2))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def test_full_method_actual_image_exports_keep_numeric_volume_and_rng(tmp_path):
    import ast
    import functools
    import numpy as np
    import torch
    from PIL import Image
    helpers = ['_normalize_pair_to_u8', '_normalize01_np', '_select_axis_indices',
               '_volume_axis_slice', '_resize_sharp_u8', '_crop_projection_foreground_pair']
    panels = ['make_reconstruction_xyz_gt_pred_panel', 'make_reconstruction_xyz_error_panel',
              'make_novel_view_gt_pred_panel', 'make_novel_view_error_panel']
    ns = _cpu_functions(parallel.ROOT/'utils.py', helpers+panels)
    torch.manual_seed(9)
    volume = torch.rand(1, 12, 14, 16, 1)
    projections = torch.rand(2, 24, 24)
    runtime = {n: functools.partial(ns[n], tile_size=32) for n in panels}
    runtime.update(image_directory=tmp_path, test_output=volume, test_data=(None, volume*.9),
                   test_proj_output=projections, val_projs=projections*.95,
                   config=dict(display_image_num=2), test_log_payload=dict(zip(arch.METRICS, (30., .9, .001))))
    state = torch.random.get_rng_state().clone()
    for tag, step in [('best', 5800), ('final', 15000)]:
        runtime['iteration'] = step-1
        parallel._full_method_save_outputs(runtime, tag)
        record = json.loads((tmp_path/tag/'metrics.json').read_text())
        assert record['step'] == step and record['selection'] == tag
        with np.load(tmp_path/tag/'reconstruction.npz') as saved:
            assert np.array_equal(saved['data'], volume.squeeze().numpy())
        for name in record['files']:
            assert arch.digest(tmp_path/tag/name) == record['files'][name]
            if name.endswith('.png'):
                with Image.open(tmp_path/tag/name) as img:
                    img.verify()
    assert torch.equal(state, torch.random.get_rng_state())
    source = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8-sig')
    for transformed in (parallel._instrument_full_method_images(source),
                        parallel._instrument_full_method_images(parallel._instrument_tv_comparison(source))):
        ast.parse(transformed, feature_version=(3, 9))
        assert transformed.count('_full_method_save_outputs(locals(), "best")') == 1
        assert transformed.count('_full_method_save_outputs(locals(), "final")') == 1


def test_full_method_local_peer_volume_and_projection_metrics_agree():
    import numpy as np
    import torch
    root = parallel.ROOT.parent
    if not (root/'SAX-NeRF/src/utils/util.py').is_file():
        pytest.skip('Peer repositories are not installed here; no cross-method claim')
    gr_names = ['get_psnr_3d_sax', 'get_ssim_3d_sax', 'get_psnr_sax',
                '_prepare_ssim_inputs_sax', '_ssim_sax', 'get_ssim_sax']
    gr = [_cpu_functions(p, gr_names) for p in [parallel.ROOT/'train_ct_recon.py', root/'train_ct_recon.py']]
    saga = _cpu_functions(root/'SAGA-CT/modules/metrics.py', ['get_psnr_3d', 'get_ssim_3d',
        'projection_psnr_sax', 'projection_ssim_mean', '_prepare_projection_pair_np', '_sax_ssim'])
    sax = _cpu_functions(root/'SAX-NeRF/src/utils/util.py', ['get_psnr_3d', 'get_ssim_3d',
        'get_psnr', 'get_ssim', '_prepare_ssim_inputs', 'ssim'])
    rng = np.random.default_rng(2027)
    gt = rng.uniform(0, 1, (13, 15, 17)).astype(np.float32)
    pred = np.clip(gt+rng.normal(0, .04, gt.shape), 0, 1).astype(np.float32)
    for a, b in [(pred, gt), (gt, gt), (np.zeros_like(gt), gt)]:
        expected = [sax[k](a, b) for k in ('get_psnr_3d', 'get_ssim_3d')]
        for metric in gr:
            assert [metric[k](a, b) for k in ('get_psnr_3d_sax', 'get_ssim_3d_sax')] == pytest.approx(expected, abs=1e-12)
        assert [saga[k](a, b) for k in ('get_psnr_3d', 'get_ssim_3d')] == pytest.approx(expected, abs=1e-12)
    for scale, offset in [(.08, 0.), (4., -1.)]:
        a = torch.from_numpy(rng.uniform(0, 1, (6, 32, 40)).astype(np.float32))*scale+offset
        b = a*.9+scale*.02
        expected = [float(sax['get_psnr'](a, b)), sax['get_ssim'](a, b)]
        for metric in gr:
            assert [metric['get_psnr_sax'](a, b), metric['get_ssim_sax'](a, b)] == pytest.approx(expected, abs=1e-6)
        # SAGA explicitly caps near-zero projection MSE at 100; use non-affine perturbation.
        b[0, 12, 12] += scale*.1
        expected = [float(sax['get_psnr'](a, b)), sax['get_ssim'](a, b)]
        assert [saga['projection_psnr_sax'](a, b), saga['projection_ssim_mean'](a, b)] == pytest.approx(expected, abs=1e-6)


def test_full_method_dataset_validation(tmp_path):
    import numpy as np
    template = dict(img_size=[3, 4, 5])
    path = tmp_path/'jaw.npz'
    np.savez(path, data=np.arange(60).reshape(3, 4, 5))
    assert parallel._full_method_dataset('jaw', template, tmp_path) == path
    np.savez(path, data=np.ones((3, 4, 5)))
    with pytest.raises(ValueError, match='finite, nonconstant'):
        parallel._full_method_dataset('jaw', template, tmp_path)


def test_full_method_fresh_dry_run_configs_and_old_directory_guard(fresh_method, capsys):
    import yaml
    suite, data = fresh_method
    args = parallel.parse_args(['--full-method', '--suite', str(suite), '--data-dir', str(data),
                                '--full-method-initialization', 'fbp', '--dry-run', '--workers-per-gpu', '2'])
    report = parallel.run(args)
    manifest = parallel.verify_full_method(suite)
    assert len(manifest['cells']) == 15 and len(manifest['experiments']) == 45
    assert sum(p.name.endswith('_Full_s2027.yaml') for p in (suite/'configs').iterdir()) == 15
    assert all(r['status'] == 'pending_warmups' for r in report['rows'])
    assert not report['all_complete'] and report['aggregates']['6']['mean_best'] is None
    output = capsys.readouterr().out
    assert output.count('--full-method-worker') == 30
    assert 'medgemma/inference' not in output
    for exp in manifest['experiments']:
        cfg = parallel.capacity.read_config(suite, exp)
        assert cfg['num_proj'] == cfg['val_proj_num'] == exp['views'] in (6, 8, 10)
        assert cfg['data'] == exp['scene'] and 'med_guidance' not in cfg
        assert cfg['early_stop_patience'] == 0 and cfg['max_iter'] == 15000
        assert cfg['save_result_images'] and not exp.get('reused_directory')
        if exp['condition'] == 'Full':
            assert cfg['tv_comparison'] == parallel._full_method_settings()
            shipped = yaml.safe_load((parallel.ROOT/'configs/full_method_v2'/f'{exp["scene"]}_{exp["views"]}.yaml').read_text())
            assert 'med_guidance' not in shipped and shipped['save_result_images']
    contract = json.loads((suite/'protocol_contract.json').read_text())
    assert contract['splits']['6']['train_angles_deg'] == pytest.approx([0, 30, 60, 90, 120, 150])
    assert contract['splits']['6']['val_angles_deg'] == pytest.approx([15, 45, 75, 105, 135, 165])
    assert not list((suite/'runs').glob('*'))
    assert parallel.parse_args(['--full-method']).suite == parallel.SART_FULL_METHOD_DEFAULT
    assert parallel.parse_args(['--full-method', '--full-method-initialization', 'fbp']).suite == parallel.FULL_METHOD_DEFAULT
    old = suite.parent/'old_results'
    old.mkdir()
    (old/'keep.txt').write_text('historical result')
    with pytest.raises(ValueError, match='new empty'):
        parallel.prepare_full_method(old, data)
    assert (old/'keep.txt').read_text() == 'historical result'
    args.transfer_suites = [old]
    with pytest.raises(ValueError, match='does not consume'):
        parallel.run(args)


@pytest.mark.parametrize('views', [6, 8, 10])
def test_full_method_binding_view_audit_worker_adapter_best_and_skip(fresh_method, monkeypatch, capsys, tmp_path, views):
    import torch
    from test_frozen_regularization import build_bundle
    root, data = fresh_method
    suite, manifest = parallel.prepare_full_method(root, data)
    rawdir = tmp_path/'raw_grid'
    rawdir.mkdir()
    raw = build_bundle(rawdir)[-1]
    key = f'abdomen_v{views}'
    pairs = [e for e in manifest['experiments'] if e['cell'] == key and e['condition'] != 'Full']
    checkpoints = [_complete_grid_warmup(suite, manifest, e, raw) for e in pairs]
    bad = torch.load(checkpoints[1], weights_only=False)
    bad['config']['num_proj'] = 12
    torch.save(bad, checkpoints[1])
    with pytest.raises(ValueError, match='Cross-scene/view'):
        parallel._bind_full_method(suite, manifest)
    bad['config']['num_proj'] = views
    torch.save(bad, checkpoints[1])
    manifest = parallel._bind_full_method(suite, manifest)
    assert set(manifest['states']) == {key}
    exp, = [e for e in manifest['experiments'] if e['cell'] == key and e['condition'] == 'Full']
    assert exp['locked_lambda'] > 0
    assert manifest['states'][key]['expected_setup']['actual_reference_gradient_fraction'] == pytest.approx(.03)
    before = arch.digest(suite/'manifest.json')
    assert parallel._bind_full_method(suite, manifest) == manifest
    assert arch.digest(suite/'manifest.json') == before
    calls = []
    def worker(argv):
        view = parallel.verify_innovation_ablation(suite)
        assert view['states']['abdomen'] == manifest['states'][key]
        assert view['experiments'] == [exp]
        calls.append(argv)
    with monkeypatch.context() as patcher:
        patcher.setattr(parallel, '_innovation_worker', worker)
        patcher.setattr(parallel, 'verify_full_method', lambda _: manifest)
        parallel._full_method_worker(['--innovation-suite', str(suite), '--config', str(suite/exp['config']),
                                     '--entry', str(parallel.ROOT/'train_ct_recon.py'), '--gpu', '0'])
    assert len(calls) == 1
    view = dict(manifest, states={'abdomen': manifest['states'][key]})
    log = _complete_innovation_fixture(suite, view, exp, 32.)
    records = arch.read_jsonl(log)
    last = next(r for r in records if r.get('global_step') == 15000 and r.get('event') == 'test')
    _fixture_images(log.parent, 15000, [last[k] for k in arch.METRICS], 'final')
    report = parallel.report_full_method(suite)
    row, = [r for r in report['rows'] if r['scene'] == 'abdomen' and r['views'] == views]
    assert row['status'] == 'complete' and row['paper_best']['step'] == 4000
    assert row['paper_best']['test/ssim_3d'] == .7
    assert row['images']['best']['step'] == 4000
    assert row['images']['final']['step'] == 15000
    args = parallel.parse_args(['--full-method', '--suite', str(root), '--dry-run'])
    training = parallel.training_args(args, suite, ['0'])
    training.ids, training.dry_run = [e['id'] for e in pairs]+[exp['id']], True
    arch.run(training)
    assert capsys.readouterr().out.count('SKIP complete:') == 3
    (log.parent/'images/final/reconstruction.npz').write_bytes(b'corrupt')
    report = parallel.report_full_method(suite)
    row, = [r for r in report['rows'] if r['scene'] == 'abdomen' and r['views'] == views]
    assert row['status'] == 'invalid' and 'image_export' in row['audit_errors'][-1]


@pytest.mark.parametrize('initialization,external', [('fbp', False), ('sart_tv', False), ('sart_tv', True)])
def test_full_method_pipeline_all_stages_new_then_same_batch_skip(fresh_method, monkeypatch, tmp_path, initialization, external, request):
    from test_frozen_regularization import build_bundle
    root, data = fresh_method
    if external:
        _, data = request.getfixturevalue('ilv_import')
    rawdir = tmp_path/'pipeline_raw'
    rawdir.mkdir()
    raw = build_bundle(rawdir)[-1]
    calls = []
    if initialization == 'sart_tv':
        monkeypatch.setattr(parallel, '_audit_sart_initialization', lambda directory, cfg, resumed:
            dict(volume_sha256=cfg['data'], observed_sha256=cfg['num_proj'],
                 fbp_sha256='same', settings=cfg['sart_tv_initialization'], seconds=1.))
    def execute(cmd, **kwargs):
        config = Path(cmd[cmd.index('--config')+1])
        suite = config.parent.parent
        manifest = arch.read_manifest(suite)
        exp, = [e for e in manifest['experiments'] if suite/e['config'] == config]
        calls.append((exp['scene'], exp['views'], exp['condition'], cmd))
        if exp['condition'] in ('W_fixed', 'W_growth_full'):
            _complete_grid_warmup(suite, manifest, exp, raw)
        else:
            view = dict(manifest, states={exp['scene']: manifest['states'][exp['cell']]})
            psnr = dict(amos=40., atlas=60., ribfrac=45., rsna2023=50.)[
                manifest['case_info'][exp['scene']]['dataset']] if external else 36.
            log = _complete_innovation_fixture(suite, view, exp, psnr)
            records = arch.read_jsonl(log)
            ev = [r for r in records if r.get('event') == 'test']
            best = max(ev, key=lambda r: r[arch.METRICS[0]])
            final = next(r for r in ev if r['global_step'] == 15000)
            for tag, r in [('best', best), ('final', final)]:
                _fixture_images(log.parent, r['global_step'], [r[k] for k in arch.METRICS], tag)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(arch.subprocess, 'run', execute)
    args = parallel.parse_args(['--full-method', '--suite', str(root), '--data-dir', str(data),
                                '--full-method-initialization', initialization,
                                '--workers-per-gpu', '2', '--wandb-mode', 'disabled',
                                *(['--ilv-example'] if external else [])])
    report = parallel.run(args)
    assert report['all_complete'] and all(a['complete'] for a in report['aggregates'].values())
    worker = '--sart-full-method-worker' if initialization == 'sart_tv' else '--full-method-worker'
    conditions = 18 if external else 15
    assert len(calls) == conditions*3 and all(worker in c[3] for c in calls)
    assert report['main_initialization'] == initialization
    assert sum(c[2] in ('W_fixed', 'W_growth_full') for c in calls) == conditions*2
    assert sum(c[2] == 'Full' for c in calls) == conditions
    assert all(r['images']['best']['step'] > 5000 for r in report['rows'])
    assert len(list((root/'outputs').glob('*/best/reconstruction.npz'))) == conditions
    assert len(list((root/'outputs').glob('*/final/reconstruction.npz'))) == conditions
    if external:
        for views in ('6', '8', '10'):
            groups = report['dataset_aggregates'][views]
            expected = {source: sum(r['paper_best'][arch.METRICS[0]] for r in report['rows']
                if r['dataset'] == source and str(r['views']) == views)/group['case_count']
                for source, group in groups.items()}
            assert groups['atlas']['case_count'] == 3
            assert report['macro_dataset_aggregates'][views]['mean_best'][arch.METRICS[0]] == pytest.approx(sum(expected.values())/4)
            assert report['aggregates'][views]['mean_best'][arch.METRICS[0]] != report['macro_dataset_aggregates'][views]['mean_best'][arch.METRICS[0]]
    parallel.run(args)
    assert len(calls) == conditions*3


def test_new_full_method_defaults_to_sart_only_for_main_trajectory(fresh_method, capsys):
    import copy
    suite, data = fresh_method
    old = parallel._full_method_templates()
    args = parallel.parse_args(['--full-method', '--suite', str(suite), '--data-dir', str(data), '--dry-run'])
    report = parallel.run(args)
    manifest = parallel.verify_full_method(suite)
    assert manifest['kind'] == parallel.SART_FULL_METHOD_KIND
    assert report['main_initialization'] == 'sart_tv'
    assert capsys.readouterr().out.count('--sart-full-method-worker') == 30
    for exp in manifest['experiments']:
        cfg = parallel.capacity.read_config(suite, exp)
        expected = parallel._full_method_config(copy.deepcopy(old[exp['condition']]),
                    exp['scene'], exp['views'], manifest['scene_data'][exp['scene']]['path'])
        if exp['condition'] == 'W_fixed':
            assert cfg == expected
        else:
            assert cfg.pop('initialization_method') == 'sart_tv'
            assert cfg.pop('sart_tv_initialization') == dict(sweeps=2, relaxation=.5, tv_strength=.005, tv_steps=20)
            assert cfg == expected
        assert 'med_guidance' not in cfg and not cfg.get('consensus_enabled')
    original = (suite/'manifest.json').read_bytes()
    args.full_method_initialization = 'fbp'
    with pytest.raises(ValueError, match='Cannot change initialization'):
        parallel.run(args)
    assert (suite/'manifest.json').read_bytes() == original


def test_sart_worker_keeps_auxiliary_fbp_and_composes_unchanged_r(tmp_path, monkeypatch):
    import ast
    suite = tmp_path.resolve()
    entries = [dict(condition=name, config=name+'.yaml', cell='abdomen_v6', scene='abdomen')
               for name in ('W_fixed', 'Full')]
    state = dict(reference={'saved': True}, fork={'same': True})
    manifest = dict(kind=parallel.SART_FULL_METHOD_KIND, experiments=entries, states={'abdomen_v6': state})
    monkeypatch.setattr(parallel, 'verify_full_method', lambda _: manifest)
    calls = []
    monkeypatch.setattr(parallel, '_full_method_worker', lambda _: calls.append('FBP auxiliary'))
    original = parallel._instrument_tv_comparison
    def main(argv):
        view = parallel.verify_innovation_ablation(suite)
        assert view['states']['abdomen'] is state and view['experiments'] == [entries[1]]
        source = parallel._instrument_tv_comparison((parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8-sig'))
        ast.parse(source, feature_version=(3, 9))
        assert source.count('fbp_recon_low_reso = _full_method_sart_initialization(locals())') == 1
        assert 'frozen_regularizer = _comparison_setup(config, opts, resume_payload, start_iteration)' in source
        assert '_full_method_save_outputs(locals(), "best")' in source
        calls.append('SART main with R')
    monkeypatch.setattr(parallel, '_innovation_worker', main)
    for exp in entries:
        parallel._sart_full_method_worker(['--innovation-suite', str(suite), '--config', str(suite/exp['config']),
                                          '--entry', str(parallel.ROOT/'train_ct_recon.py'), '--gpu', '0'])
    assert calls == ['FBP auxiliary', 'SART main with R']
    assert parallel._instrument_tv_comparison is original


def test_tv_catalog_has_equal_budgets_and_no_duplicate_conditions():
    specs = parallel._tv_comparison_specs()
    assert len(specs) == 64 and sum(not s['reused'] for s in specs) == 62
    assert {s['reused'] for s in specs if s['reused']} == {'C3_growth_full', 'T4_growth_edge'}
    assert len({json.dumps(s['settings'], sort_keys=True) for s in specs}) == 64
    for method in ('uniform_axis', 'uniform_iso', 'edge', 'eptv', 'awtv'):
        grid = [s for s in specs if s['settings']['method'] == method and
                (s['condition'].startswith(('U_', 'L_')) or s['condition'] == 'T4_growth_edge')]
        assert len(grid) == 9
    with pytest.raises(ValueError, match='requires'):
        parallel.run(parallel.parse_args(['--tv-groups', 'uniform']))


@pytest.mark.parametrize('method,parameter', [('edge', 1.4), ('uniform_axis', 0),
    ('uniform_iso', 0), ('eptv', .075), ('awtv', .03)])
def test_tv_penalties_have_finite_correct_frozen_weight_gradients(method, parameter):
    import torch
    torch.manual_seed(4)
    volume = torch.rand(5, 6, 7, dtype=torch.float64, requires_grad=True)
    settings = dict(method=method, parameter=parameter)
    weights, _ = parallel._tv_comparison_weights(volume, torch.ones_like(volume), settings)
    assert all(not w.requires_grad for w in weights)
    function = lambda u: parallel._tv_comparison_penalty(u, weights, method)
    assert torch.autograd.gradcheck(function, (volume,), fast_mode=True, atol=1e-5)
    flat = torch.ones_like(volume, requires_grad=True)
    loss = function(flat)
    gradient, = torch.autograd.grad(loss, flat)
    assert loss == 0 and torch.isfinite(gradient).all() and not gradient.any()


def test_tv_literature_formulas_and_directional_weight_placement():
    import torch
    u = torch.arange(27, dtype=torch.float64).reshape(3, 3, 3)/100
    delta = parallel._tv_backward_differences(u)
    magnitude = sum(d.square() for d in delta).sqrt()
    weights, details = parallel._tv_comparison_weights(u, torch.ones_like(u), dict(method='eptv', parameter=.1))
    sigma = torch.quantile(magnitude[magnitude > 1e-12], .1).clamp_min(1e-6)
    assert torch.equal(weights[0], torch.exp(-(magnitude/sigma).square()))
    assert details['sigma'] == float(sigma)
    weights, _ = parallel._tv_comparison_weights(u, torch.ones_like(u), dict(method='awtv', parameter=.03))
    expected = ((sum(torch.exp(-(d/.03).square())*d.square() for d in delta)+1e-12).sqrt()-1e-6).mean()
    assert torch.equal(parallel._tv_comparison_penalty(u, weights, 'awtv'), expected)
    ones = [torch.ones_like(u)]*3
    assert torch.equal(parallel._tv_comparison_penalty(u, ones, 'awtv'),
                       parallel._tv_comparison_penalty(u, ones[:1], 'uniform_iso'))


def test_tv_gradient_matching_common_lambda_and_online_update_clock(history):
    import torch
    bundle = torch.load(history[4], weights_only=True)
    reference = bundle['features']['normalized_reference']
    specs = {s['condition']: s['settings'] for s in parallel._tv_comparison_specs()}
    edge = parallel.ComparisonTV(bundle, specs['T4_growth_edge'], reference, lambda _: None)
    assert edge.coefficient == pytest.approx(bundle['coefficients']['structure'], rel=1e-7)
    for name in ('U_uniform_axis_4', 'U_uniform_iso_4', 'L_eptv_1_1', 'L_awtv_1_1'):
        reg = parallel.ComparisonTV(bundle, specs[name], reference, lambda _: None)
        assert reg.evidence['actual_reference_gradient_fraction'] == pytest.approx(.1)
        fixed = parallel.ComparisonTV(bundle, specs['K_'+name], reference, lambda _: None)
        assert fixed.coefficient == bundle['coefficients']['structure']
        assert fixed.evidence['initial_weight_sha256'] == reg.evidence['initial_weight_sha256']
    events = []
    dynamic = parallel.ComparisonTV(bundle, specs['D_external_100'], reference, events.append)
    initial_hashes = dynamic.evidence['initial_weight_sha256']
    assert initial_hashes == edge.evidence['initial_weight_sha256']
    raw = reference*bundle['metadata']['normalization']['scale']+bundle['metadata']['normalization']['lower']
    coefficient = dynamic.coefficient
    for iteration in range(5000, 5200):
        value = dynamic.loss(raw.flip(0).requires_grad_(True), iteration)
        assert torch.isfinite(value)
    assert events[0]['updates'] == events[1]['updates'] == 0
    assert events[-1]['updates'] == 1
    assert events[1]['weight_sha256'] == initial_hashes
    assert events[-1]['weight_sha256'] != initial_hashes
    assert dynamic.coefficient == coefficient


def test_tv_prepare_preserves_sources_and_dry_runs_all_unique_arms(history, capsys):
    import ast
    import hashlib
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    before = {p: arch.digest(p) for p in args.suite.rglob('*') if p.is_file()}
    command = parallel.parse_args(['--suite', str(args.suite), '--tv-comparison', '--dry-run', '--workers-per-gpu', '2'])
    manifest = parallel.run(command)
    suite = args.suite/'tv_comparison_v1'
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert not (suite/'runs').exists()
    output = capsys.readouterr().out
    assert output.count('--tv-comparison-worker') == 62
    assert '--timing-training-worker' not in output and '--body-training-worker' not in output
    assert not (suite/'active_run.lock').exists()
    assert len({e['resume_sha256'] for e in manifest['experiments']}) == 1
    assert parallel.prepare_tv_comparison(args.suite)[1] == manifest
    assert hashlib.sha256(parallel._timing_operator_source().encode()).hexdigest() == (
        '8d62aaf54a545d2f4e266382958eb08f6e56a161a804fd5daaf1c67223a63420')
    source = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    modified = parallel._instrument_tv_comparison(source)
    ast.parse(modified, feature_version=(3, 9))
    assert modified.count('_comparison_setup(') == 1
    assert 'test_data' not in parallel._tv_comparison_operator_source()
    with pytest.raises(ValueError, match='anchor'):
        parallel._instrument_tv_comparison(modified)
    report = parallel.report_tv_comparison(suite)
    assert all(not g['complete'] and g['oracle_final_psnr_winner'] is None for g in report['grids'].values())
    assert not report['all_complete']
    assert [c['label'] for c in report['contrasts']] == ['T4_growth_edge - C3_growth_full']
    assert report['contrasts'][0]['delta_final'] is None


def test_tv_scheduler_skips_completed_controls_and_completed_new_runs(history, capsys):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    suite, manifest = parallel.prepare_tv_comparison(args.suite)
    exp = parallel.capacity.unique(manifest, 'R_self')
    attempt = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'
    attempt.mkdir(parents=True)
    receipt = attempt/'result.json'
    arch.dump_json(receipt, dict(status='complete', exit_code=0, finished='now'))
    old = arch.digest(receipt)
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--tv-comparison', '--tv-groups', 'reference', '--dry-run']))
    output = capsys.readouterr().out
    assert output.count('--tv-comparison-worker') == 5 and 'R_fbp' in output
    assert arch.digest(receipt) == old
    arch.dump_json(receipt, dict(status='running'))
    with pytest.raises(RuntimeError, match='Active or unknown'):
        parallel.run(parallel.parse_args(['--suite', str(args.suite), '--tv-comparison', '--dry-run', '--retry-failed']))


@pytest.mark.parametrize('name,source_name', [('R_self', 'self'), ('R_fbp', 'fbp')])
def test_tv_worker_restores_declared_reference_and_backpropagates(history, monkeypatch, name, source_name):
    """Exercise the real worker/setup with a tiny renderer, not a GPU training run."""
    import torch
    from med_guidance.regional_allocation import volume_digest
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    suite, manifest = parallel.prepare_tv_comparison(args.suite)
    exp = parallel.capacity.unique(manifest, name)
    output = suite/'worker_events.jsonl'
    ref = manifest['reference']
    # Keep the real setup/guard/seeding/argv wiring, replace only the heavy trainer.
    fake = f'''
import json
import torch
import yaml
from pathlib import Path
from types import SimpleNamespace
train_log_path = Path({str(output)!r})
def append_jsonl(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event)+'\\n')
config = yaml.safe_load(Path({str(suite/exp['config'])!r}).read_text(encoding='utf-8'))
opts = SimpleNamespace(resume={exp['resume_checkpoint']!r}, fork_step=5000,
    resume_sha256={exp['resume_sha256']!r}, frozen_volume_prior={ref['frozen_volume_prior']!r},
    frozen_volume_prior_sha256={ref['frozen_volume_prior_sha256']!r})
bundle = torch.load(opts.frozen_volume_prior, weights_only=True)
normal = bundle['metadata']['normalization']
u = bundle['features']['normalized_reference']
self_raw = (u.flip(0)*normal['scale']+normal['lower'])[None, ..., None]
fbp_recon = (u.flip(1)*normal['scale']+normal['lower'])[None, ..., None]
gaussians = SimpleNamespace(grid_sample=lambda _: self_raw)
grid = None
reg = _comparison_setup(config, opts, {{'restored': True}}, 5000)
append_jsonl(train_log_path, reg.evidence)
query = self_raw[0, ..., 0].clone().requires_grad_(True)
loss = reg.loss(query, 5000)
loss.backward()
assert query.grad is not None and torch.isfinite(query.grad).all() and query.grad.abs().sum() > 0
'''
    monkeypatch.setattr(parallel, 'verify_tv_comparison', lambda _: manifest)
    monkeypatch.setattr(parallel, '_instrument_tv_comparison', lambda _: fake)
    parallel._tv_comparison_worker(['--comparison-suite', str(suite), '--entry', str(parallel.ROOT/'train_ct_recon.py'),
        '--config', str(suite/exp['config']), '--gpu', '0'])
    events = arch.read_jsonl(output)
    setup = next(e for e in events if e['event'] == 'tv_comparison_setup')
    bundle = torch.load(ref['frozen_volume_prior'], weights_only=True)
    u, normal = bundle['features']['normalized_reference'], bundle['metadata']['normalization']
    raw = u.flip(0 if source_name == 'self' else 1)*normal['scale']+normal['lower']
    assert setup['reference_sha256'] == volume_digest((raw-normal['lower'])/normal['scale'])
    assert setup['settings']['reference'] == source_name
    assert setup['actual_reference_gradient_fraction'] == pytest.approx(.1)
    assert events[-1]['event'] == 'tv_comparison_cost'


def _complete_tv_fixture(suite, manifest, name, psnr=25.):
    """Synthetic execution evidence only; no GPU rendering or training."""
    exp = parallel.capacity.unique(manifest, name)
    attempt = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'
    directory = attempt/'outputs'/'fixture'
    directory.mkdir(parents=True)
    coefficient = exp['settings']['eta']*.01
    records = [dict(event='tv_comparison_setup', settings=exp['settings'], coefficient=coefficient,
                    normalization=dict(lower=0., scale=1.), calibration_reference_sha256='common',
                    reference_sha256=exp['settings']['reference'],
                    initial_weight_sha256=[exp['settings']['reference']],
                    operator_sha256=manifest['operator_sha256'], prior_sha256=manifest['reference']['frozen_volume_prior_sha256']),
               dict(event='fork_state', global_step=5000, checkpoint_sha256=exp['resume_sha256']),
               dict(event='growth_budget_verified', observed_steps=15000, cap=300000, peak_count=300000,
                    final_count=300000, exact_checks=10001)]
    for step in range(5100, 15001, 100):
        records.append(dict(event='test', global_step=step, **{'test/psnr_3d': psnr, 'test/ssim_3d': .8,
                       'test/vol_mse': .01, 'test/gaussian_count': 300000}))
    for step in (5001, *range(5100, 15001, 100)):
        interval = exp['settings']['update_interval']
        records.append(dict(event='tv_comparison_step', global_step=step, coefficient=coefficient, tv_loss=.1,
            raw_volume_tv_gradient_norm=.1, updates=(step-5001)//interval if interval else 0,
            own_ramp=min(1., (step-5000)/200), blend=min(1., (step-5000)/1000)))
    train, val = parallel.transfer.v2.angle_arrays(exp['views'])
    records.append(dict(event='run_end', stopped_iteration=15000, stop_reason='max_iter',
        acquisition_protocol=manifest['acquisition_protocol'],
        eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist())))
    log = directory/'train_log.jsonl'
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    arch.dump_json(attempt/'result.json', dict(status='complete', exit_code=0, finished='now',
        run_directory=directory.relative_to(suite).as_posix()))
    return log


def test_tv_report_requires_runtime_weight_evidence_and_full_late_window(history):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    suite, manifest = parallel.prepare_tv_comparison(args.suite)
    exp = parallel.capacity.unique(manifest, 'D_self_100')
    log = _complete_tv_fixture(suite, manifest, exp['condition'])
    records = arch.read_jsonl(log)
    def save(values):
        log.write_text(''.join(json.dumps(r)+'\n' for r in values), encoding='utf-8')
    assert parallel._tv_comparison_row(suite, manifest, exp)['status'] == 'complete'
    save([r for r in records if not (r.get('event') == 'test' and r.get('global_step') == 14100)])
    row = parallel._tv_comparison_row(suite, manifest, exp)
    assert row['status'] == 'invalid' and 'tv_final_or_late_window_incomplete' in row['audit_errors']
    records[-2]['updates'] = 0
    save(records)
    row = parallel._tv_comparison_row(suite, manifest, exp)
    assert row['status'] == 'invalid' and 'tv_loss_or_update_evidence_invalid' in row['audit_errors']


def _awtv_source_fixture(history):
    root = history[0].suite
    parallel.full.prepare(history[0])
    complete_new_baseline(history)
    source, original = parallel.prepare_tv_comparison(root)
    for name in parallel._awtv_refinement_controls():
        _complete_tv_fixture(source, original, name)
    return root, source, original


def test_awtv_extension_only_four_new_cells_preserves_operator_and_source(history, capsys):
    import hashlib
    root, source, original = _awtv_source_fixture(history)
    before = {p: arch.digest(p) for p in root.rglob('*') if p.is_file()}
    old = {json.dumps(e['settings'], sort_keys=True) for e in original['experiments']}
    suite, manifest = parallel.prepare_awtv_refinement(root)
    assert len(manifest['experiments']) == 4
    assert all(not e['reused'] and json.dumps(e['settings'], sort_keys=True) not in old for e in manifest['experiments'])
    assert {(e['settings']['eta'], e['settings']['reference'], e['settings']['update_interval'])
            for e in manifest['experiments']} == {(.01, 'self', 1), (.02, 'self', 1), (.03, 'self', 0), (.03, 'external', 0)}
    assert all(e['settings']['parameter'] == .03 and e['resume_sha256'] == original['original_fork']['resume_sha256']
               for e in manifest['experiments'])
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert manifest['operator_sha256'] == original['operator_sha256'] == (
        '92cd0f16c0ca0bd81856ec5e8a665d4d0efc532a01763aa5444c234d04a0e8a1')
    assert hashlib.sha256(parallel._timing_operator_source().encode()).hexdigest() == (
        '8d62aaf54a545d2f4e266382958eb08f6e56a161a804fd5daaf1c67223a63420')
    assert parallel.prepare_awtv_refinement(root)[1] == manifest
    parallel.run(parallel.parse_args(['--suite', str(root), '--awtv-refinement', '--dry-run', '--workers-per-gpu', '2']))
    output = capsys.readouterr().out
    assert output.count('--tv-comparison-worker') == 4 and '--timing-training-worker' not in output
    assert not (suite/'runs').exists() and not (root/'active_full_rerun.lock').exists()
    assert all(arch.digest(p) == sha for p, sha in before.items())
    (suite/'design_source.txt').write_text('changed design', encoding='utf-8')
    with pytest.raises(ValueError, match='design'):
        parallel.verify_tv_comparison(suite)


def test_awtv_extension_requires_complete_controls_and_pins_their_evidence(history):
    root = history[0].suite
    parallel.full.prepare(history[0])
    complete_new_baseline(history)
    source, original = parallel.prepare_tv_comparison(root)
    with pytest.raises(ValueError, match='controls must already be complete'):
        parallel.prepare_awtv_refinement(root)
    assert not (root/'awtv_refinement_v1').exists()
    for name in parallel._awtv_refinement_controls():
        log = _complete_tv_fixture(source, original, name)
    suite, _ = parallel.prepare_awtv_refinement(root)
    with log.open('a', encoding='utf-8') as stream:
        stream.write('{}\n')
    with pytest.raises(ValueError, match='input changed'):
        parallel.verify_tv_comparison(suite)


def test_awtv_extension_runs_only_four_then_report_checks_pair_inputs(history, monkeypatch, capsys):
    root, source, original = _awtv_source_fixture(history)
    before = {p: arch.digest(p) for p in source.rglob('*') if p.is_file()}
    calls = []
    def execute(training):
        suite = training.suite
        manifest = parallel.verify_tv_comparison(suite)
        assert training.workers_per_gpu == 2 and len(training.ids) == 4
        for exp in manifest['experiments']:
            assert exp['id'] in training.ids
            entry, command = arch.training_command(training, suite, exp, suite/'unused_attempt', '0')
            assert '--tv-comparison-worker' in command and '--comparison-suite' in command
            assert entry == Path(parallel.__file__).resolve()
            calls.append(exp['condition'])
            _complete_tv_fixture(suite, manifest, exp['condition'], psnr=26.)
    with monkeypatch.context() as context:
        context.setattr(arch, 'run', execute)
        report = parallel.run(parallel.parse_args(['--suite', str(root), '--awtv-refinement', '--workers-per-gpu', '2']))
    assert len(calls) == 4 and report['all_complete'] and len(report['runs']) == 8
    assert len(report['contrasts']) == 10 and all(c['factor_attribution_eligible'] for c in report['contrasts'])
    contrast = next(c for c in report['contrasts'] if c['label'] == 'AW_frozen_self_003 - L_awtv_0_1')
    assert contrast['delta_final']['test/psnr_3d'] == 1.
    assert contrast['delta_late_mean']['test/psnr_3d'] == 1.
    suite = root/'awtv_refinement_v1'
    snapshot = {p: arch.digest(p) for p in (suite/'runs').rglob('*') if p.is_file()}
    capsys.readouterr()
    parallel.run(parallel.parse_args(['--suite', str(root), '--awtv-refinement', '--dry-run']))
    output = capsys.readouterr().out
    assert output.count('SKIP complete:') == 4 and '--tv-comparison-worker' not in output
    assert all(arch.digest(p) == sha for p, sha in snapshot.items())
    assert all(arch.digest(p) == sha for p, sha in before.items())
    # A reference mismatch leaves the numerical result visible but blocks causal attribution.
    exp = parallel.capacity.unique(parallel.verify_tv_comparison(suite), 'AW_frozen_self_003')
    receipt = arch.latest_receipt(suite, exp)
    log = suite/receipt['run_directory']/'train_log.jsonl'
    records = arch.read_jsonl(log)
    records[0]['initial_weight_sha256'] = ['different']
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    report = parallel.run(parallel.parse_args(['--suite', str(root), '--awtv-refinement-report']))
    contrast = next(c for c in report['contrasts'] if c['label'] == 'AW_frozen_self_003 - L_awtv_0_1')
    assert not contrast['factor_attribution_eligible'] and contrast['delta_final']['test/psnr_3d'] == 1.
    assert contrast['failed_pair_checks'] == ['initial_weight_sha256']
    assert contrast['coefficient_ratio_matches']
    output = capsys.readouterr().out
    assert 'Pair audit: failed=initial_weight_sha256;' in output
    # Changing the reference is intentional in reference contrasts, not a failed prerequisite.
    reference = next(c for c in report['contrasts'] if c['label'] == 'AW_frozen_external_003 - AW_frozen_self_003')
    assert reference['factor_attribution_eligible'] and reference['failed_pair_checks'] == []
    assert not reference['input_checks']['initial_weight_sha256']
    assert 'initial_weight_sha256' not in reference['required_pair_checks']
    # Equal reference hashes are not enough if the actual lambda scaling differs.
    records[0]['initial_weight_sha256'] = ['self']
    for record in records:
        if 'coefficient' in record:
            record['coefficient'] *= 1.1
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    report = parallel.run(parallel.parse_args(['--suite', str(root), '--awtv-refinement-report']))
    contrast = next(c for c in report['contrasts'] if c['label'] == 'AW_frozen_self_003 - L_awtv_0_1')
    assert report['all_complete'] and contrast['failed_pair_checks'] == ['coefficient_ratio_matches']
    assert contrast['actual_coefficient_ratio'] == pytest.approx(1.1)
    assert contrast['expected_ratio_if_same_weights'] == 1.
    assert not contrast['factor_attribution_eligible']
    assert 'Pair audit: failed=coefficient_ratio_matches;' in capsys.readouterr().out
    assert all(arch.digest(p) == sha for p, sha in before.items())


def test_module_best_uses_psnr_checkpoint_and_shared_prefix():
    metric = lambda p, s: dict(zip(arch.METRICS, (p, s, .01)))
    prefix = dict(status='complete', evaluations={'3000': metric(30., .7), '5000': metric(29., .8),
                                                  '15000': metric(80., 1.)})
    row = dict(status='complete', evaluations={'5500': metric(31., .75), '6000': metric(30., .9),
                                               '15000': metric(25., .6)})
    result = parallel._module_best(row, prefix)
    assert result['paper_best']['step'] == 5500
    assert result['paper_best']['test/ssim_3d'] == .75
    assert result['summary']['final']['test/psnr_3d'] == 25.
    assert parallel._module_best(dict(status='not_run', evaluations={}), prefix)['paper_best'] is None
    row['evaluations']['5500'] = metric(29., .75)
    assert parallel._module_best(row, prefix)['paper_best']['step'] == 3000


@pytest.fixture
def sart_module_inputs(tmp_path, monkeypatch):
    import copy
    import numpy as np
    import yaml
    from consensus_prior import comparison as c
    root, pair = tmp_path/'old_root', tmp_path/'completed_pair'
    source, module = root/'awtv_refinement_v1', root/'module_ablation_v1/abdomen'
    for directory in (source, module, pair):
        directory.mkdir(parents=True)
    for path in (source/'manifest.json', module/'manifest.json', module/'input_contract.json'):
        arch.dump_json(path, {})
    dataset, runtime = tmp_path/'abdomen.npz', tmp_path/'runtime.py'
    dataset.write_bytes(b'dataset')
    runtime.write_text('unchanged runtime', encoding='utf-8')
    binding = dict(reference_sha256='ref', initial_weight_sha256=['wx', 'wy', 'wz'],
        normalization={'scale': 1.}, calibration_reference_sha256='cal', coefficient=.02,
        settings=parallel._full_method_settings(), dataset_sha256=arch.digest(dataset),
        acquisition_protocol=parallel.transfer.v2.protocol_record())
    (pair/'shared_r.pt').write_bytes(b'pinned shared artifact')
    binding['artifact_sha256'] = arch.digest(pair/'shared_r.pt')
    config = c.growth_initialization_config(dict(initialization_method='sart_tv', consensus_enabled=False,
        acquisition_protocol='unified_ct_v2', data='abdomen', num_proj=6, val_proj_num=6,
        ablation_seed=2027, img_path=str(dataset), save_result_images=True,
        reference_cache=str(pair/'initializer_cache')))
    initial_volume = np.ones((1, 2, 2, 2), dtype=np.float32)
    initial = dict(initial_sha256=c.array_digest(initial_volume), gaussian_parameter_sha256='gaussians',
        observed_sha256='observed', data_sha256='data', scientific_sources={'training': 'same'})
    cache = Path(config['reference_cache'])
    cache.mkdir()
    np.savez(cache/'saved.npz', reference=initial_volume, metadata=json.dumps({'sha256': initial['initial_sha256']}))
    evaluations = {str(s): dict(zip(arch.METRICS, (30., .8, .001))) for s in [1, *range(100, 15001, 100)]}
    controls = {}
    for name in ('B0_native_15k', 'B1_native_R'):
        directory = module/name
        directory.mkdir()
        (directory/'train_log.jsonl').write_text('', encoding='utf-8')
        controls[name] = dict(condition=name, status='complete', directory=str(directory),
                             evaluations=evaluations, setup=binding)
    old_module = dict(scene='abdomen', views=6, seed=2027, steps=15000,
        native_config={'img_path': str(dataset)}, experiments=[{'condition': n} for n in controls], external_sha256={})
    monkeypatch.setattr(parallel, 'verify_module_case', lambda _: old_module)
    monkeypatch.setattr(parallel, '_module_row', lambda s, m, e: copy.deepcopy(controls[e['condition']]))
    source_checks = []
    def source_audit(path):
        source_checks.append(path)
        return source, {}, {}, dict(img_path=str(dataset)), dict(setup=binding)
    monkeypatch.setattr(c, '_gr_source', source_audit)
    monkeypatch.setattr(c, '_gr_sources', lambda: {str(runtime): arch.digest(runtime)})
    monkeypatch.setattr(c, '_gr_completed_run', lambda m, name, d: _read_json(Path(d)/'train_summary.json'))
    runs, pins = {}, {str(runtime): arch.digest(runtime), str(Path(parallel.__file__).resolve()): 'old orchestration'}
    for method in ('fbp', 'sart_tv'):
        directory = pair/method
        directory.mkdir()
        path = directory/'config.yaml'
        path.write_text(yaml.safe_dump(dict(config, initialization_method=method, shared_regularizer=binding)), encoding='utf-8')
        pins[str(path)] = arch.digest(path)
        runs[method] = dict(config=str(path), output=str(directory))
        arch.dump_json(directory/'receipt.json', dict(status='complete', run_directory=str(directory)))
        arch.dump_json(directory/'train_summary.json', dict(initialization=initial))
        arch.dump_json(directory/'initialization.json', initial)
        np.save(directory/'initial_volume.npy', initial_volume)
        records = [dict(event='test', global_step=int(s), **v) for s, v in evaluations.items()]
        (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    saved = dict(kind='abdomen6_gr_initialization_v1', main_steps=15000, runs=runs, pins=pins,
        source_suite=str(source), source_manifest_sha256=arch.digest(source/'manifest.json'), binding=binding)
    arch.dump_json(pair/'gr_manifest.json', saved)
    return root, pair, runtime, source_checks


def test_fresh_module_prepares_without_any_old_results(fresh_method, monkeypatch, capsys):
    suite, dataset = fresh_method
    def forbidden(*args, **kwargs):
        pytest.fail('Fresh mode attempted to read a historical suite')
    monkeypatch.setattr(parallel, '_sart_module_inputs', forbidden)
    monkeypatch.setattr(parallel, 'prepare_innovation_ablation', forbidden)
    argv = ['--module-ablation', '--fresh-module', '--module-initialization', 'sart_tv',
            '--suite', str(suite), '--data-dir', str(dataset), '--dry-run']
    report = parallel.run(parallel.parse_args(argv))
    manifest = parallel.verify_fresh_module(suite)
    assert not report['all_complete'] and len(manifest['experiments']) == 6
    assert capsys.readouterr().out.count('--fresh-module-worker') == 3
    assert not (suite/'runs').exists()
    assert Path(manifest['dataset']) == dataset/'abdomen.npz'
    for exp in manifest['experiments']:
        cfg = parallel.capacity.read_config(suite, exp)
        assert 'med_guidance' not in cfg and cfg['early_stop_patience'] == 0
        assert cfg['save_result_images'] and not exp.get('resume_checkpoint')
    assert parallel.parse_args(['--module-ablation', '--fresh-module']).suite == parallel.FRESH_MODULE_DEFAULT
    with pytest.raises(ValueError, match='does not consume'):
        parallel.run(parallel.parse_args(argv+['--gr-pair-suite', 'deleted_pair']))


def test_fresh_module_six_stage_pipeline_uses_own_forks_and_shared_R(fresh_method, monkeypatch, tmp_path):
    import torch
    from test_frozen_regularization import build_bundle
    suite, dataset = fresh_method
    rawdir = tmp_path/'fresh_raw'
    rawdir.mkdir()
    raw = build_bundle(rawdir)[-1]
    monkeypatch.setattr(parallel, '_audit_sart_initialization', lambda d, cfg, resumed:
        dict(volume_sha256='same', observed_sha256='same', fbp_sha256='same',
             settings=cfg['sart_tv_initialization'], seconds=1.))
    calls = []
    def execute(args):
        manifest = parallel.verify_fresh_module(args.suite)
        for exp in manifest['experiments']:
            if exp['id'] not in args.ids or arch.latest_receipt(args.suite, exp):
                continue
            _, command = arch.training_command(args, args.suite, exp, args.suite/'unused', '0')
            assert '--fresh-module-worker' in command
            name = exp['condition']
            calls.append(name)
            if name.startswith('W_'):
                _complete_grid_warmup(args.suite, manifest, exp, raw)
                continue
            if name.startswith('B'):
                directory = _complete_module_fixture(args.suite, parallel._fresh_module_view(manifest), exp)
                if name == 'B0_native_15k':
                    log = directory/'train_log.jsonl'
                    records = arch.read_jsonl(log)
                    for record in records:
                        if record.get('event') == 'test' and record['global_step'] in (4000, 5500):
                            record['test/psnr_3d'] = 29. if record['global_step'] == 4000 else 31.
                    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
                    _fixture_images(directory, 4000, (29., .85, .01), 'best')
                    parallel._fresh_module_prefix_images(dict(iteration=4999, output_directory=str(directory),
                        config=parallel.capacity.read_config(args.suite, exp)))
                    _fixture_images(directory, 5500, (31., .75, .01), 'best')
                else:
                    _fixture_images(directory, 5500, (28., .75, .01), 'best')
                _fixture_images(directory, 15000, (24., .85, .01), 'final')
            elif name == 'Full':
                view = dict(manifest, states={'abdomen': manifest['states']['abdomen_v6']})
                log = _complete_innovation_fixture(args.suite, view, exp, 32.)
                _fixture_images(log.parent, 5100, (32., .8, .01), 'best')
                _fixture_images(log.parent, 15000, (32., .8, .01), 'final')
            else:
                directory = args.suite/'runs'/f'{exp["id"]}_s2027/attempt_001/outputs/fixture'
                directory.mkdir(parents=True)
                train, val = parallel.transfer.v2.angle_arrays(6)
                records = [dict(event='fork_state', global_step=5000, checkpoint_sha256=exp['resume_sha256']),
                    dict(event='growth_budget_verified', observed_steps=15000, cap=300000,
                         peak_count=300000, final_count=300000, exact_checks=10001)]
                records += [dict(event='test', global_step=s, **dict(zip(arch.METRICS, (30., .8, .01))),
                                 **{'test/gaussian_count': 300000}) for s in range(5100, 15001, 100)]
                records.append(dict(event='run_end', stopped_iteration=15000, stop_reason='max_iter',
                    acquisition_protocol=manifest['acquisition_protocol'],
                    eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist())))
                (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
                arch.dump_json(directory.parent.parent/'result.json', dict(status='complete', exit_code=0,
                    finished='now', run_directory=directory.relative_to(args.suite).as_posix()))
                _fixture_images(directory, 5100, (30., .8, .01), 'best')
                _fixture_images(directory, 15000, (30., .8, .01), 'final')
    monkeypatch.setattr(arch, 'run', execute)
    argv = ['--module-ablation', '--fresh-module', '--module-initialization', 'sart_tv',
            '--suite', str(suite), '--data-dir', str(dataset)]
    report = parallel.run(parallel.parse_args(argv))
    assert report['all_complete'] and len(calls) == 6
    assert all(report['shared_R_checks'].values())
    assert report['rows'][0]['paper_best']['step'] == 5500
    assert report['rows'][2]['paper_best']['step'] == 4000
    assert report['rows'][2]['images']['best']['step'] == 4000
    manifest = parallel.verify_fresh_module(suite)
    entries = {e['condition']: e for e in manifest['experiments']}
    assert entries['G_sart_no_R']['resume_sha256'] == entries['Full']['resume_sha256']
    assert entries['B1_native_R']['frozen_volume_prior_sha256'] == entries['Full']['frozen_volume_prior_sha256']
    before = {p: arch.digest(p) for p in (suite/'runs').rglob('*') if p.is_file()}
    parallel.run(parallel.parse_args(argv))
    assert len(calls) == 6 and all(arch.digest(p) == v for p, v in before.items())


def test_fresh_module_no_R_requires_own_verified_checkpoint(tmp_path):
    checkpoint = tmp_path/'boundary.pth'
    checkpoint.write_bytes(b'boundary')
    opts = SimpleNamespace(fork_step=5000, resume=str(checkpoint), resume_sha256=arch.digest(checkpoint), frozen_volume_prior='')
    cfg = dict(growth_comparison_initialization='full', frozen_regularization_mode='none')
    assert parallel._fresh_module_no_r(cfg, opts, {'iteration': 5000}, 5000) is None
    with pytest.raises(ValueError, match='No-R branch'):
        parallel._fresh_module_no_r(dict(cfg, frozen_regularization_mode='structure'), opts, {'iteration': 5000}, 5000)
    opts.frozen_volume_prior = 'unexpected.pt'
    with pytest.raises(ValueError, match='No-R branch'):
        parallel._fresh_module_no_r(cfg, opts, {'iteration': 5000}, 5000)


def test_fresh_module_worker_instruments_native_images_and_no_R_resume(tmp_path, monkeypatch):
    import ast
    suite = tmp_path/'fresh'
    suite.mkdir()
    entries = [dict(condition=n, config=n+'.yaml', resume_checkpoint='own.pth')
               for n in ('B0_native_15k', 'B1_native_R', 'G_sart_no_R', 'Full', 'W_fixed')]
    manifest = dict(experiments=entries, states={}, kind='v2_fresh_sart_GR_module_v1')
    monkeypatch.setattr(parallel, 'verify_fresh_module', lambda _: manifest)
    original_module, original_sart = parallel._instrument_module_trainer, parallel._instrument_full_method_sart
    raw = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    calls = []
    def native(argv):
        text = parallel._instrument_module_trainer(raw)
        tree = ast.parse(text, feature_version=(3, 9))
        # Snapshot must execute inside the training loop, not after step 15000.
        assert any(isinstance(n, ast.For) and any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
            and isinstance(s.value.func, ast.Name) and s.value.func.id == '_fresh_module_prefix_images'
            for s in n.body) for n in ast.walk(tree))
        assert '_full_method_save_outputs(locals(), "best")' in text
        calls.append('native')
    def sart(argv):
        name = Path(argv[argv.index('--config')+1]).stem
        assert parallel.verify_full_method(suite)['kind'] == parallel.SART_FULL_METHOD_KIND
        text = parallel._instrument_full_method_sart(raw)
        ast.parse(text, feature_version=(3, 9))
        if name == 'G_sart_no_R':
            assert '_fresh_module_no_r(config, opts, resume_payload, start_iteration)' in text
            assert 'frozen_regularizer = load_shared_regularizer' not in text
        else:
            assert 'frozen_regularizer = load_shared_regularizer' in text
        calls.append(name)
    monkeypatch.setattr(parallel, '_module_worker', native)
    monkeypatch.setattr(parallel, '_sart_full_method_worker', sart)
    for exp in entries:
        parallel._fresh_module_worker(['--fresh-module-suite', str(suite), '--config', str(suite/exp['config']),
            '--entry', str(parallel.ROOT/'train_ct_recon.py'), '--gpu', '0'])
    assert calls == ['native', 'native', 'G_sart_no_R', 'Full', 'W_fixed']
    assert parallel._instrument_module_trainer is original_module
    assert parallel._instrument_full_method_sart is original_sart


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _complete_sart_module(directory, manifest):
    import numpy as np
    directory.mkdir(parents=True)
    initial = manifest['controls']['GR_sart_tv']['initialization']
    np.save(directory/'initial_volume.npy', np.ones((1, 2, 2, 2), dtype=np.float32))
    for name in ('best_volume.npy', 'final_volume.npy'):
        np.save(directory/name, np.ones((1, 2, 2, 2), dtype=np.float32))
    (directory/'images').mkdir()
    from PIL import Image
    for tag in ('best', 'final'):
        Image.new('L', (2, 2)).save(directory/f'images/{tag}.png')
    records = [dict(event='test', global_step=s,
        **dict(zip(arch.METRICS, (32., .77, .002) if s == 6000 else (28., .88, .003))))
        for s in [1, *range(100, 15001, 100)]]
    records.append(dict(event='growth_budget_verified', cap=300000, final_count=300000,
                        observed_steps=15000, exact_checks=10001))
    (directory/'train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    train, val = parallel.transfer.v2.angle_arrays(6)
    summary = dict(config=manifest['config'], status='completed', stop_reason='max_iter',
        stopped_iteration=15000, max_iter=15000, initialization=initial, best_iteration=6000,
        final_metrics=dict(psnr_3d=28., ssim_3d=.88, vol_mse=.003),
        acquisition_protocol=manifest['binding']['acquisition_protocol'],
        eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist()),
        **{'test/best_psnr_3d': 32., 'test/best_ssim_3d': .77, 'test/best_vol_mse': .002})
    arch.dump_json(directory/'train_summary.json', summary)
    return summary


def test_sart_module_completed_import_keeps_runtime_strict(sart_module_inputs):
    root, pair, runtime, checks = sart_module_inputs
    data = parallel._sart_module_inputs(root, pair)
    assert len(checks) == 1 and data['completed_import_audit']['R_operators_verified']
    assert len(data['completed_import_audit']['orchestration_changes']) == 1
    import yaml
    full = yaml.safe_load((pair/'sart_tv/config.yaml').read_text(encoding='utf-8'))
    assert dict(data['config'], shared_regularizer=data['binding']) == full
    runtime.write_text('changed scientific runtime', encoding='utf-8')
    with pytest.raises(ValueError, match='input changed'):
        parallel._sart_module_inputs(root, pair)


def test_sart_module_schedules_only_one_missing_run_and_skips_complete(sart_module_inputs, monkeypatch):
    import subprocess
    root, pair, _, _ = sart_module_inputs
    before = {p: arch.digest(p) for p in root.rglob('*') if p.is_file()}
    argv = ['--module-ablation', '--module-initialization', 'sart_tv', '--suite', str(root),
            '--gr-pair-suite', str(pair), '--gpus', '0']
    prepared = parallel.run(parallel.parse_args(argv+['--dry-run']))
    assert prepared['new_conditions'] == ['G_sart_no_R']
    suite = root/'sart_module_ablation_v1/abdomen'
    assert not (suite/'runs').exists()
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        assert '--growth-full' in command and '--gr-suite' not in command
        assert '--resume' not in command and '--full-method' not in command
        output = Path(command[command.index('--output_path')+1])
        _complete_sart_module(output/'outputs/fixture', prepared)
    monkeypatch.setattr(subprocess, 'run', execute)
    report = parallel.run(parallel.parse_args(argv))
    assert len(calls) == 1 and report['all_complete']
    assert [r['module_label'] for r in report['rows']] == ['B', 'B+G_sart', 'B+R', 'B+G_sart+R']
    assert report['rows'][1]['paper_best']['test/ssim_3d'] == .77
    assert report['rows'][1]['summary']['final']['test/ssim_3d'] == .88
    parallel.run(parallel.parse_args(argv))
    assert len(calls) == 1
    assert all(arch.digest(p) == sha for p, sha in before.items())


def test_sart_module_audit_rejects_initializer_R_and_best_step_corruption(sart_module_inputs):
    import copy
    root, pair, _, _ = sart_module_inputs
    suite, manifest = parallel.prepare_sart_module(root, pair)
    directory = suite/'test_completion'
    original = _complete_sart_module(directory, manifest)
    parallel._sart_module_completed(manifest, directory)
    for edit in (lambda r: r['initialization'].update(gaussian_parameter_sha256='different'),
                 lambda r: r.update({'test/best_ssim_3d': .88}),
                 lambda r: r['eval_protocol'].update(val_angles_rad=[0.])):
        bad = copy.deepcopy(original)
        edit(bad)
        arch.dump_json(directory/'train_summary.json', bad)
        with pytest.raises(ValueError):
            parallel._sart_module_completed(manifest, directory)
    arch.dump_json(directory/'train_summary.json', original)
    with (directory/'train_log.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(event='tv_comparison_step'))+'\n')
    with pytest.raises(ValueError, match='unexpectedly used R'):
        parallel._sart_module_completed(manifest, directory)


def test_sart_module_failed_attempt_is_preserved_and_never_auto_retried(sart_module_inputs, monkeypatch):
    import subprocess
    root, pair, _, _ = sart_module_inputs
    suite, manifest = parallel.prepare_sart_module(root, pair)
    argv = ['--module-ablation', '--module-initialization', 'sart_tv', '--suite', str(root),
            '--gr-pair-suite', str(pair)]
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        parallel.run(parallel.parse_args(argv))
    receipt_path = suite/'runs/G_sart_no_R/receipt.json'
    failed = _read_json(receipt_path)
    assert failed['status'] == 'failed' and failed['finished'] and Path(failed['console_log']).exists()
    for flags in ([], ['--dry-run']):
        with pytest.raises(ValueError, match='Active/failed'):
            parallel.run(parallel.parse_args(argv+flags))
    assert len(calls) == 1 and _read_json(receipt_path) == failed
    # Retry is allowed only after a finished failure, never for an active worker.
    arch.dump_json(receipt_path, dict(status='running', started='now'))
    with pytest.raises(ValueError, match='Active/failed'):
        parallel.run(parallel.parse_args(argv+['--retry-failed']))
    assert len(calls) == 1


def _module_history(history, monkeypatch):
    import copy
    import yaml
    root, batch = _innovation_history(history, monkeypatch)
    baseline = arch.read_manifest(root/'baseline')
    for scene in parallel.INNOVATION_SCENES[1:]:
        source = batch/(scene+'6')
        data = arch.read_manifest(source)
        for name in ('C0_native', 'W_growth_full'):
            exp = copy.deepcopy(parallel.capacity.unique(baseline, name))
            cfg = parallel.capacity.read_config(root/'baseline', exp)
            cfg['data'] = scene
            exp.update(id=f'{scene}_v6_{name}', scene=scene)
            path = source/exp['config']
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            exp['config_sha256'] = arch.digest(path)
            data['experiments'].append(exp)
            directory = source/name
            directory.mkdir()
            (directory/'train_log.jsonl').write_text('', encoding='utf-8')
        arch.dump_json(source/'manifest.json', data)
    old_load = parallel.capacity.load_row
    def load(suite, manifest, exp):
        row = old_load(suite, manifest, exp)
        if exp['condition'] in ('C0_native', 'W_growth_full'):
            end = 5400 if exp['condition'] == 'C0_native' else 5000
            row.update(status='complete', stopped_iteration=end,
                evaluations={str(s): dict(zip(arch.METRICS, (23., .65, .02))) for s in range(0, end+1, 100)})
        return row
    monkeypatch.setattr(parallel.capacity, 'load_row', load)
    return root, batch


def _complete_module_fixture(suite, manifest, exp):
    import torch
    directory = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'/'outputs'/'fixture'
    directory.mkdir(parents=True)
    records = [dict(event='module_setup', global_step=5000 if exp['regularizer'] else 0,
        regularizer=exp['regularizer'], early_stop_patience=0, growth=False, operator_sha256=manifest['operator_sha256'])]
    if exp['regularizer']:
        records.append(dict(event='fork_state', global_step=5000, checkpoint_sha256=exp['resume_sha256']))
        bundle = torch.load(exp['frozen_volume_prior'], weights_only=True)
        reg = parallel.InnovationTV(bundle, manifest['settings'], bundle['features']['normalized_reference'],
                                    lambda _: None, locked_lambda=manifest['coefficient'])
        snapshot = directory/'module_initial.pt'
        torch.save(dict(reference=bundle['features']['normalized_reference'], weights=reg.weights,
                        normalization=reg.normalization, coefficient=reg.coefficient), snapshot)
        records.append(dict(reg.evidence, operator_sha256=manifest['operator_sha256'],
            prior_sha256=exp['frozen_volume_prior_sha256'], initial_artifact=snapshot.name,
            initial_artifact_sha256=arch.digest(snapshot)))
        for step in (5001, *range(5100, 15001, 100)):
            records.append(dict(event='tv_comparison_step', global_step=step, coefficient=reg.coefficient,
                updates=0, tv_loss=.1, own_ramp=min(1., (step-5000)/200), blend=min(1., (step-5000)/1000)))
    else:
        checkpoint = directory/'checkpoints/module_native_5000.pth'
        checkpoint.parent.mkdir()
        cfg = parallel.capacity.read_config(suite, exp)
        cfg['img_size'] = tuple(cfg['img_size'])  # Real trainer normalization.
        torch.save(dict(iteration=5000, model_args={}, rng_state={'torch': torch.get_rng_state()},
                        config=cfg, acquisition_protocol=manifest['acquisition_protocol']), checkpoint)
        records.append(dict(event='module_native_export', global_step=5000, checkpoint_sha256=arch.digest(checkpoint)))
    for step in range(5100 if exp['regularizer'] else 0, 15001, 100):
        records.append(dict(event='test', global_step=step, **{'test/psnr_3d': 28. if step == 5500 else 24.,
            'test/ssim_3d': .75 if step == 5500 else .85, 'test/vol_mse': .01, 'test/gaussian_count': 70000}))
    train, val = parallel.transfer.v2.angle_arrays(6)
    records.append(dict(event='run_end', stopped_iteration=15000, stop_reason='max_iter',
        acquisition_protocol=manifest['acquisition_protocol'], eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist())))
    log = directory/'train_log.jsonl'
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    arch.dump_json(directory.parent.parent/'result.json', dict(status='complete', exit_code=0, finished='now',
        run_directory=directory.relative_to(suite).as_posix()))
    return directory


def test_module_prepare_run_reuse_and_best_report(history, monkeypatch, capsys):
    root, _ = _module_history(history, monkeypatch)
    before = {p: arch.digest(p) for p in root.rglob('*') if p.is_file()}
    argv = ['--suite', str(root), '--module-ablation', '--innovation-scenes', 'abdomen']
    parallel.run(parallel.parse_args(argv+['--dry-run']))
    output = capsys.readouterr().out
    assert output.count('--module-worker') == 1 and 'No extra warmup' in output
    suite = root/'module_ablation_v1/abdomen'
    manifest = parallel.verify_module_case(suite)
    native = parallel.capacity.read_config(suite, manifest['experiments'][0])
    native.pop('module_ablation')
    assert native == dict(manifest['native_config'], early_stop_patience=0)
    empty = parallel.report_module_case(suite)
    assert not empty['all_complete'] and empty['rows'][0]['paper_best'] is None
    calls = []
    def execute(args):
        data = parallel.verify_module_case(args.suite)
        exp, = [e for e in data['experiments'] if e['id'] in args.ids]
        calls.append(exp['condition'])
        _, command = arch.training_command(args, args.suite, exp, args.suite/'unused', '0')
        assert '--module-worker' in command
        if exp['regularizer']:
            assert '--resume' in command and exp['fork_step'] == 5000
        _complete_module_fixture(args.suite, data, exp)
    with monkeypatch.context() as context:
        context.setattr(arch, 'run', execute)
        reports = parallel.run(parallel.parse_args(argv))
    report, = reports
    assert calls == ['B0_native_15k', 'B1_native_R'] and report['all_complete']
    assert len(report['contrasts']) == 5
    assert all(p['exact_prefix_pair'] for p in report['contrasts'] if p['factor'] == 'R')
    assert report['rows'][0]['paper_best']['step'] == 5500
    assert report['rows'][0]['paper_best']['test/ssim_3d'] == .75
    assert report['rows'][0]['summary']['final']['test/psnr_3d'] == 24.
    assert report['historical_C0']['stopped_iteration'] == 5400
    assert all(arch.digest(p) == sha for p, sha in before.items())
    capsys.readouterr()
    parallel.run(parallel.parse_args(argv+['--dry-run']))
    assert capsys.readouterr().out.count('SKIP complete:') == 2
    updated = parallel.verify_module_case(suite)
    reg = updated['experiments'][1]
    directory = suite/arch.latest_receipt(suite, reg)['run_directory']
    (directory/'module_initial.pt').write_bytes(b'corrupt')
    report = parallel.report_module_case(suite)
    assert report['rows'][2]['status'] == 'invalid' and not report['all_complete']
    assert report['best_metric_interaction'] is None


def test_module_native_export_and_R_backward_cpu(history, monkeypatch):
    import ast
    import torch
    root, _ = _module_history(history, monkeypatch)
    _, innovation = parallel.prepare_innovation_ablation(root, scenes=['abdomen'])
    suite, manifest = parallel.prepare_module_case(root, innovation, 'abdomen')
    instrumented = parallel._instrument_module_trainer((parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8'))
    tree = ast.parse(instrumented)
    assert any(isinstance(n, ast.For) and any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
        and isinstance(s.value.func, ast.Name) and s.value.func.id == '_module_checkpoint' for s in n.body) for n in ast.walk(tree))
    monkeypatch.setattr(parallel, 'verify_module_case', lambda _: manifest)
    native_checkpoint = None
    for exp in manifest['experiments']:
        directory = suite/exp['condition']
        directory.mkdir()
        if exp['regularizer']:
            exp.update(resume_checkpoint=str(native_checkpoint), resume_sha256=arch.digest(native_checkpoint), fork_step=5000)
        fake = f'''
import json, torch, yaml
from pathlib import Path
from types import SimpleNamespace
train_log_path = Path({str(directory/'train_log.jsonl')!r})
def append_jsonl(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event)+'\\n')
config = yaml.safe_load(Path({str(suite/exp['config'])!r}).read_text(encoding='utf-8'))
config['img_size'] = tuple(config['img_size'])
opts = SimpleNamespace(resume={exp.get('resume_checkpoint', '')!r}, fork_step={exp.get('fork_step')!r},
    resume_sha256={exp.get('resume_sha256', '')!r}, frozen_volume_prior={exp.get('frozen_volume_prior', '')!r},
    frozen_volume_prior_sha256={exp.get('frozen_volume_prior_sha256', '')!r})
reg = _module_setup(None, config, opts, {{'restored': True}} if opts.resume else None, 5000 if opts.resume else 0)
if reg is None:
    model = SimpleNamespace(capture=lambda: {{'optimizer': 'fixture'}})
    _module_checkpoint(model, config, 4999, {str(directory/'checkpoints')!r})
    assert not Path({str(directory/'checkpoints/module_native_5000.pth')!r}).exists()
    _module_checkpoint(model, config, 5000, {str(directory/'checkpoints')!r})
else:
    bundle = torch.load(opts.frozen_volume_prior, weights_only=True)
    norm = reg.normalization
    query = (bundle['features']['normalized_reference'].flip(0)*norm['scale']+norm['lower']).requires_grad_(True)
    reg.loss(query, 5000).backward()
    assert query.grad is not None and torch.isfinite(query.grad).all() and query.grad.abs().sum() > 0
'''
        monkeypatch.setattr(parallel, '_instrument_module_trainer', lambda _, text=fake: text)
        parallel._module_worker(['--module-suite', str(suite), '--entry', str(parallel.ROOT/'train_ct_recon.py'),
            '--config', str(suite/exp['config']), '--gpu', '0'])
        if not exp['regularizer']:
            native_checkpoint = directory/'checkpoints/module_native_5000.pth'
            payload = torch.load(native_checkpoint, weights_only=False)
            assert payload['iteration'] == 5000 and payload['rng_state'] and payload['model_args']
        else:
            saved = torch.load(directory/'module_initial.pt', weights_only=True)
            assert saved['coefficient'] == manifest['coefficient']


def test_module_transfer_reuses_the_existing_calibrated_arm(history, monkeypatch):
    root, batch = _module_history(history, monkeypatch)
    calls = []
    def execute(args):
        manifest = arch.read_manifest(args.suite)
        exp, = [e for e in manifest['experiments'] if e['id'] in args.ids]
        calls.append((manifest['kind'], exp['condition'], exp['scene']))
        if manifest['kind'] == 'v2_GR_module_v1':
            _complete_module_fixture(args.suite, manifest, exp)
        else:
            assert exp['condition'] == 'I_calibrated' and args.suite == root/'innovation_ablation_v1'
            _complete_innovation_fixture(args.suite, manifest, exp, 29.)
    with monkeypatch.context() as context:
        context.setattr(arch, 'run', execute)
        reports = parallel.run(parallel.parse_args(['--suite', str(root), '--module-ablation',
            '--innovation-scenes', 'chest', '--transfer-suites', str(batch)]))
    assert [c[1] for c in calls] == ['B0_native_15k', 'B1_native_R', 'I_calibrated']
    assert all(c[2] == 'chest' for c in calls)
    assert reports[0]['all_complete'] and reports[0]['scene'] == 'chest'
    assert not (root/'module_ablation_v1/abdomen').exists()


def test_innovation_regularizer_isolates_spatial_alignment_and_coefficient(history):
    import copy
    import torch
    bundle = torch.load(history[4], weights_only=True)
    reference = bundle['features']['normalized_reference']
    settings = dict(method='awtv', reference='external', update_interval=0,
                    eta=.03, parameter=.03, coefficient='matched')
    old = parallel.ComparisonTV(bundle, settings, reference, lambda _: None)
    new = parallel.InnovationTV(bundle, settings, reference, lambda _: None)
    assert old.coefficient == new.coefficient and old.evidence['initial_weight_sha256'] == new.evidence['initial_weight_sha256']
    query = reference.flip(0).clone().requires_grad_(True)
    assert torch.equal(old.loss(query, 5200), new.loss(query, 5200))
    shifted = parallel.InnovationTV(bundle, dict(settings, coefficient='locked_abdomen'), reference,
                                   lambda _: None, shifted=True, locked_lambda=old.coefficient)
    assert shifted.coefficient == old.coefficient
    assert shifted.evidence['aligned_weight_sha256'] == old.evidence['initial_weight_sha256']
    assert shifted.evidence['initial_weight_sha256'] != old.evidence['initial_weight_sha256']
    for a, b in zip(old.weights, shifted.weights):
        assert torch.equal(a.flatten().sort().values, b.flatten().sort().values)
    # Data-loss scaling changes calibrated lambda, while the numeric transfer lambda stays fixed.
    other = copy.deepcopy(bundle)
    other['metadata']['data_gradient_norm'] *= 2
    calibrated = parallel.InnovationTV(other, settings, reference, lambda _: None)
    locked = parallel.InnovationTV(other, dict(settings, coefficient='locked_abdomen'), reference,
                                  lambda _: None, locked_lambda=old.coefficient)
    assert calibrated.coefficient == 2*old.coefficient and locked.coefficient == old.coefficient
    assert calibrated.evidence['actual_reference_gradient_fraction'] == pytest.approx(.03)
    assert locked.evidence['actual_reference_gradient_fraction'] == pytest.approx(.015)
    with pytest.raises(ValueError, match='recorded abdomen'):
        parallel.InnovationTV(bundle, dict(settings, coefficient='locked_abdomen'), reference, lambda _: None)


def _innovation_history(history, monkeypatch, equal_chest_lambda=False):
    """Completed histories with real tiny prior tensors; no reconstruction is executed."""
    import copy
    import torch
    import yaml
    root = history[0].suite
    parallel.full.prepare(history[0])
    complete_new_baseline(history)
    for exp in arch.read_manifest(root/'baseline')['experiments']:
        if exp['condition'] in ('C3_growth_full', 'T4_growth_edge'):
            (root/'baseline'/exp['condition']/'train_log.jsonl').write_text(json.dumps(
                dict(event='fork_state', global_step=5000, checkpoint_sha256=exp['resume_sha256']))+'\n', encoding='utf-8')
    source, original = parallel.prepare_tv_comparison(root)
    for name in parallel._awtv_refinement_controls():
        _complete_tv_fixture(source, original, name)
    uniform_log = _complete_tv_fixture(source, original, 'U_uniform_iso_0')
    uniform = parallel.capacity.unique(original, 'U_uniform_iso_0')
    bundle = torch.load(uniform['frozen_volume_prior'], weights_only=True)
    reg = parallel.ComparisonTV(bundle, uniform['settings'], bundle['features']['normalized_reference'], lambda _: None)
    records = arch.read_jsonl(uniform_log)
    records[0].update(reg.evidence)
    for record in records:
        if 'coefficient' in record:
            record['coefficient'] = reg.coefficient
    uniform_log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    refined, manifest = parallel.prepare_awtv_refinement(root)
    for name in ('AW_frozen_external_003', 'AW_frozen_self_003', 'AW_dynamic_002'):
        log = _complete_tv_fixture(refined, manifest, name)
        exp = parallel.capacity.unique(manifest, name)
        bundle = torch.load(exp['frozen_volume_prior'], weights_only=True)
        reference = bundle['features']['normalized_reference']
        if exp['settings']['reference'] == 'self':
            reference = reference.flip(0)
        reg = parallel.ComparisonTV(bundle, exp['settings'], reference, lambda _: None)
        records = arch.read_jsonl(log)
        records[0].update(reg.evidence)
        for record in records:
            if 'coefficient' in record:
                record['coefficient'] = reg.coefficient
        log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    baseline = arch.read_manifest(root/'baseline')
    batch = root.parent/'transfers'
    directories = {root/'baseline'}
    for index, scene in enumerate(('chest', 'foot', 'head', 'jaw')):
        child = batch/(scene+'6')
        (child/'configs').mkdir(parents=True)
        data = copy.deepcopy(baseline)
        data.update(kind='v2_growth_edge_transfer', scene=scene, views=6, seed=2027,
                    protocol_root=str(parallel.transfer.v2.PROTOCOL_ROOT))
        data['experiments'] = [e for e in data['experiments'] if e['condition'] in ('C3_growth_full', 'T4_growth_edge')]
        prior = child/'edge.pt'
        bundle = torch.load(history[4], weights_only=True)
        bundle['metadata']['data_gradient_norm'] *= 1 if equal_chest_lambda and scene == 'chest' else index+2
        torch.save(bundle, prior)
        for exp in data['experiments']:
            before = parallel.capacity.unique(baseline, exp['condition'])
            cfg = parallel.capacity.read_config(root/'baseline', before)
            cfg['data'] = scene
            exp.update(id=f'{scene}_v6_{exp["condition"]}', scene=scene,
                       frozen_volume_prior=str(prior), frozen_volume_prior_sha256=arch.digest(prior))
            path = child/exp['config']
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            exp['config_sha256'] = arch.digest(path)
        arch.dump_json(child/'manifest.json', data)
        directories.add(child)
    old_load = parallel.capacity.load_row
    def load(suite, manifest, exp):
        suite = Path(suite)
        if suite not in directories or exp['condition'] not in ('C3_growth_full', 'T4_growth_edge'):
            return old_load(suite, manifest, exp)
        values = {str(s): {'test/psnr_3d': 25., 'test/ssim_3d': .8, 'test/vol_mse': .01}
                  for s in range(5100, 15001, 100)}
        return dict(exp, status='complete', directory=str(suite/exp['condition']), evaluations=values)
    monkeypatch.setattr(parallel.capacity, 'load_row', load)
    for directory in directories:
        for exp in arch.read_manifest(directory)['experiments']:
            if exp['condition'] not in ('C3_growth_full', 'T4_growth_edge'):
                continue
            output = directory/exp['condition']
            output.mkdir(exist_ok=True)
            (output/'train_log.jsonl').write_text(json.dumps(dict(event='fork_state', global_step=5000,
                checkpoint_sha256=exp['resume_sha256']))+'\n', encoding='utf-8')
    return root, batch


def test_innovation_prepare_discovery_pins_and_dry_run(history, monkeypatch, capsys):
    import copy
    root, batch = _innovation_history(history, monkeypatch)
    before = {p: arch.digest(p) for folder in (root, batch) for p in folder.rglob('*') if p.is_file()}
    with pytest.raises(ValueError, match='Need exactly one'):
        parallel.prepare_innovation_ablation(root, [batch/'chest6'])
    assert not (root/'innovation_ablation_v1').exists()
    manifest = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation',
        '--transfer-suites', str(batch), '--dry-run', '--workers-per-gpu', '2']))
    suite = root/'innovation_ablation_v1'
    output = capsys.readouterr().out
    assert output.count('--innovation-worker') == 11 and '--tv-comparison-worker' not in output
    assert len(manifest['controls']) == 14 and not (suite/'runs').exists()
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert parallel.prepare_innovation_ablation(root)[1] == manifest
    report = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-report']))
    assert len(report['runs']) == 25 and not report['all_complete']
    assert not report['calibration_transfer']['complete']
    assert report['calibration_transfer']['mean_delta_final'] is None
    assert all(arch.digest(p) == sha for p, sha in before.items())
    changed = copy.deepcopy(manifest)
    changed['experiments'][0]['settings']['eta'] = .1
    arch.dump_json(suite/'manifest.json', changed)
    with pytest.raises(ValueError, match='settings'):
        parallel.verify_innovation_ablation(suite)
    arch.dump_json(suite/'manifest.json', manifest)
    with pytest.raises(ValueError, match='requires'):
        parallel.run(parallel.parse_args(['--transfer-suites', str(batch)]))


def test_innovation_abdomen_runs_without_transfer_sources(history, monkeypatch, capsys):
    root, _ = _innovation_history(history, monkeypatch)
    argv = ['--suite', str(root), '--innovation-ablation', '--innovation-scenes', 'abdomen',
            '--transfer-suites', str(root/'still_on_hk')]
    manifest = parallel.run(parallel.parse_args(argv+['--dry-run']))
    assert manifest['scenes'] == ['abdomen'] and len(manifest['experiments']) == 3
    assert len(manifest['controls']) == 6
    assert capsys.readouterr().out.count('--innovation-worker') == 3
    calls = []
    def execute(args):
        for exp in manifest['experiments']:
            assert exp['id'] in args.ids
            calls.append(exp['id'])
            _complete_innovation_fixture(args.suite, manifest, exp, 27.)
    with monkeypatch.context() as context:
        context.setattr(arch, 'run', execute)
        report = parallel.run(parallel.parse_args(argv))
    assert len(calls) == 3 and report['prepared_complete'] and not report['all_complete']
    assert report['pending_source_scenes'] == ['chest', 'foot', 'head', 'jaw']
    assert report['calibration_transfer']['scenes_required'] == ['chest', 'foot', 'head', 'jaw']
    assert not report['calibration_transfer']['complete']
    assert report['calibration_transfer']['mean_delta_final'] is None
    assert len(report['runs']) == 9 and len(report['contrasts']) == 8
    capsys.readouterr()
    parallel.run(parallel.parse_args(argv+['--dry-run']))
    output = capsys.readouterr().out
    assert output.count('SKIP complete:') == 3 and '--innovation-worker' not in output
    with pytest.raises(ValueError, match='requires'):
        parallel.run(parallel.parse_args(['--innovation-scenes', 'abdomen']))
    with pytest.raises(ValueError, match='require'):
        parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-report',
                                          '--innovation-scenes', 'abdomen']))


def test_innovation_appends_scenes_without_rewriting_completed_inputs(history, monkeypatch, capsys):
    root, batch = _innovation_history(history, monkeypatch)
    suite, first = parallel.prepare_innovation_ablation(root, scenes=['abdomen'])
    for exp in first['experiments']:
        _complete_innovation_fixture(suite, first, exp, 27.)
    before = {p: arch.digest(p) for p in suite.rglob('*') if p.is_file()}
    # Missing source fails before changing the already runnable abdomen suite.
    with pytest.raises(ValueError, match='Need exactly one'):
        parallel.prepare_innovation_ablation(root, [batch/'chest6'])
    assert all(arch.digest(p) == sha for p, sha in before.items())
    # Interrupt the extension at its commit: the previous manifest and input
    # snapshot must still verify; retry adopts only byte-identical orphan configs.
    def interrupt_commit(*_):
        raise OSError('simulated interrupted manifest commit')
    with monkeypatch.context() as context:
        context.setattr(parallel.os, 'replace', interrupt_commit)
        with pytest.raises(OSError, match='interrupted manifest'):
            parallel.prepare_innovation_ablation(root, [batch], scenes=['chest'])
    assert parallel.verify_innovation_ablation(suite) == first
    assert all(arch.digest(p) == sha for p, sha in before.items())
    capsys.readouterr()
    second = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation',
        '--innovation-scenes', 'chest', '--transfer-suites', str(batch), '--dry-run']))
    output = capsys.readouterr().out
    assert second['scenes'] == ['abdomen', 'chest']
    assert output.count('--innovation-worker') == 2 and 'SKIP complete:' not in output
    for exp in second['experiments']:
        if exp['scene'] == 'chest':
            _complete_innovation_fixture(suite, second, exp, 28.)
    partial = parallel.report_innovation_ablation(suite)
    assert partial['prepared_complete'] and not partial['all_complete']
    assert partial['pending_source_scenes'] == ['foot', 'head', 'jaw']
    assert not partial['calibration_transfer']['complete']
    capsys.readouterr()
    # Only the unbound scenes require discovery; the duplicate chest is irrelevant.
    import shutil
    shutil.copytree(batch/'chest6', batch/'duplicate_chest')
    full = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation',
        '--transfer-suites', str(batch), '--dry-run']))
    output = capsys.readouterr().out
    assert output.count('--innovation-worker') == 6 and output.count('SKIP complete:') == 5
    assert full['scenes'] == list(parallel.INNOVATION_SCENES)
    assert full['experiments'][:3] == first['experiments']
    assert full['states']['abdomen'] == first['states']['abdomen']
    assert full['anchor_coefficient'] == first['anchor_coefficient']
    assert all(full['external_sha256'][p] == sha for p, sha in first['external_sha256'].items())
    assert all(arch.digest(p) == sha for p, sha in before.items() if p.name != 'manifest.json')
    assert parallel.prepare_innovation_ablation(root)[1] == full


def test_innovation_identical_lambda_alias_and_ambiguous_sources(history, monkeypatch, capsys):
    import shutil
    root, batch = _innovation_history(history, monkeypatch, equal_chest_lambda=True)
    duplicate = batch/'duplicate_chest'
    shutil.copytree(batch/'chest6', duplicate)
    with pytest.raises(ValueError, match='exactly one'):
        parallel.prepare_innovation_ablation(root, [batch])
    selected = [batch/(scene+'6') for scene in ('chest', 'foot', 'head', 'jaw')]
    manifest = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation',
        '--transfer-suites', *map(str, selected), '--dry-run']))
    aliases = [e for e in manifest['experiments'] if e.get('alias_of')]
    assert len(aliases) == 1 and aliases[0]['id'] == 'chest_v6_I_locked'
    output = capsys.readouterr().out
    assert output.count('--innovation-worker') == 10
    # Alias rows are copied from the actual completed objective, never a second receipt.
    suite = root/'innovation_ablation_v1'
    calibrated = next(e for e in manifest['experiments'] if e['id'] == aliases[0]['alias_of'])
    _complete_innovation_fixture(suite, manifest, calibrated, 28.)
    row = parallel._innovation_row(suite, manifest, aliases[0])
    assert row['status'] == 'complete' and row['summary']['final']['test/psnr_3d'] == 28.
    assert arch.latest_receipt(suite, aliases[0]) is None


def _complete_innovation_fixture(suite, manifest, exp, psnr):
    import torch
    view = dict(manifest, reference=manifest['states'][exp['scene']]['reference'])
    # The common helper selects by condition; transfer condition names repeat across scenes.
    view['experiments'] = [exp]
    log = _complete_tv_fixture(suite, view, exp['condition'], psnr)
    bundle = torch.load(exp['frozen_volume_prior'], weights_only=True)
    reference = bundle['features']['normalized_reference']
    if exp['settings']['reference'] == 'fbp':
        reference = reference.flip(1)
    reg = parallel.InnovationTV(bundle, exp['settings'], reference, lambda _: None,
                               exp['shifted'], exp['locked_lambda'])
    snapshot = log.parent/'innovation_initial.pt'
    torch.save(dict(reference=reference, weights=reg.weights, coefficient=reg.coefficient,
                    normalization=reg.normalization), snapshot)
    records = arch.read_jsonl(log)
    records[0].update(reg.evidence, initial_artifact=snapshot.name, initial_artifact_sha256=arch.digest(snapshot))
    for record in records:
        if 'coefficient' in record:
            record['coefficient'] = reg.coefficient
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    return log


def test_innovation_run_report_skips_complete_and_rejects_corrupt_artifacts(history, monkeypatch, capsys):
    root, batch = _innovation_history(history, monkeypatch)
    calls = []
    def execute(args):
        manifest = parallel.verify_innovation_ablation(args.suite)
        for exp in manifest['experiments']:
            if exp.get('alias_of'):
                assert exp['id'] not in args.ids
                continue
            _, command = arch.training_command(args, args.suite, exp, args.suite/'unused', '0')
            assert '--innovation-worker' in command
            calls.append(exp['id'])
            _complete_innovation_fixture(args.suite, manifest, exp, 28. if exp['condition'] == 'I_calibrated' else 27.)
    with monkeypatch.context() as context:
        context.setattr(arch, 'run', execute)
        report = parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation',
                                                 '--transfer-suites', str(batch)]))
    assert len(calls) == 11 and report['all_complete']
    assert len(report['contrasts']) == 20
    assert all(c['paired_inputs_valid'] for c in report['contrasts'])
    assert report['calibration_transfer']['mean_delta_final']['test/psnr_3d'] == 1.
    suite = root/'innovation_ablation_v1'
    before = {p: arch.digest(p) for p in (suite/'runs').rglob('*') if p.is_file()}
    capsys.readouterr()
    parallel.run(parallel.parse_args(['--suite', str(root), '--innovation-ablation', '--dry-run']))
    output = capsys.readouterr().out
    assert output.count('SKIP complete:') == 11 and '--innovation-worker' not in output
    assert all(arch.digest(p) == sha for p, sha in before.items())
    exp = next(e for e in parallel.verify_innovation_ablation(suite)['experiments'] if e['condition'] == 'I_shifted')
    receipt = arch.latest_receipt(suite, exp)
    snapshot = suite/receipt['run_directory']/'innovation_initial.pt'
    snapshot.write_bytes(b'corrupt saved initial arrays')
    report = parallel.report_innovation_ablation(suite)
    bad = next(r for r in report['runs'] if r['condition'] == 'I_shifted')
    assert not report['all_complete'] and bad['status'] == 'invalid'
    assert not any(c['factor'] == 'spatial_alignment' for c in report['contrasts'])


def test_innovation_worker_uses_saved_external_inputs_and_preserves_backward_path(history, monkeypatch):
    import torch
    from med_guidance.regional_allocation import volume_digest
    root, batch = _innovation_history(history, monkeypatch)
    suite, manifest = parallel.prepare_innovation_ablation(root, [batch])
    # Source-pin checks are covered separately; replace only the heavy trainer below.
    monkeypatch.setattr(parallel, 'verify_innovation_ablation', lambda _: manifest)
    selected = [e for e in manifest['experiments'] if e['scene'] == 'abdomen' or
                (e['scene'] == 'chest' and e['condition'] == 'I_locked')]
    for exp in selected:
        directory = suite/('worker_'+exp['id'])
        directory.mkdir()
        output = directory/'train_log.jsonl'
        fake = f'''
import json
import torch
import yaml
from pathlib import Path
from types import SimpleNamespace
train_log_path = Path({str(output)!r})
def append_jsonl(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event)+'\\n')
config = yaml.safe_load(Path({str(suite/exp['config'])!r}).read_text(encoding='utf-8'))
config['img_size'] = tuple(config['img_size'])
config['fork_checkpoint_sha256'] = {exp['resume_sha256']!r}
opts = SimpleNamespace(resume={exp['resume_checkpoint']!r}, fork_step=5000,
    resume_sha256={exp['resume_sha256']!r}, frozen_volume_prior={exp['frozen_volume_prior']!r},
    frozen_volume_prior_sha256={exp['frozen_volume_prior_sha256']!r})
bundle = torch.load(opts.frozen_volume_prior, weights_only=True)
normal = bundle['metadata']['normalization']
u = bundle['features']['normalized_reference']
fbp_recon = (u.flip(1)*normal['scale']+normal['lower'])[None, ..., None]
reg = _comparison_setup(config, opts, {{'restored': True}}, 5000)
append_jsonl(train_log_path, reg.evidence)
query = (u.flip(0)*normal['scale']+normal['lower']).clone().requires_grad_(True)
for iteration in (5000, 5001, 5100):
    loss = reg.loss(query, iteration)
    gradient, = torch.autograd.grad(loss, query)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
assert reg.updates == ({exp['settings']['update_interval']} > 0)*2
'''
        monkeypatch.setattr(parallel, '_instrument_tv_comparison', lambda _, text=fake: text)
        parallel._innovation_worker(['--innovation-suite', str(suite), '--entry', str(parallel.ROOT/'train_ct_recon.py'),
                                     '--config', str(suite/exp['config']), '--gpu', '0'])
        events = arch.read_jsonl(output)
        setup = events[0]
        snapshot = torch.load(directory/setup['initial_artifact'], weights_only=True)
        assert arch.digest(directory/setup['initial_artifact']) == setup['initial_artifact_sha256']
        assert volume_digest(snapshot['reference']) == setup['reference_sha256']
        assert events[-1]['event'] == 'tv_comparison_cost'
        if exp['locked_lambda'] is not None:
            assert snapshot['coefficient'] == exp['locked_lambda']


def test_timing_envelope_matches_legacy_tv_and_decouples_resolution():
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    settings = dict(resolution_start=5000, resolution_ramp=1000, tv_start=5000,
                    tv_ramp=200, tv_blend=1000)
    reference = FrozenVolumeRegularizer.__new__(FrozenVolumeRegularizer)
    reference.mode, reference.start_step, reference.ramp = 'structure', 5000, 200
    reference.normalization = dict(lower=.1, scale=.8)
    reference.shape, reference.coefficient, reference.device_weights = (6, 6, 6), .125, None
    reference.weights = [torch.ones((5, 6, 6)), torch.ones((6, 5, 6)), torch.ones((6, 6, 5))]
    reference.evidence = {}
    reg = parallel.TimingTV(reference, settings)
    volume = torch.arange(216, dtype=torch.float32).reshape(6, 6, 6).div(216).requires_grad_()
    for iteration in (0, 4999, 5000, 5099, 5199, 5999, 6000, 14999):
        alpha = min(1., max(0., (iteration-5000+1)/1000))
        expected = alpha*reference.loss(volume, iteration)
        actual = reg.loss(volume, iteration)
        assert torch.equal(actual, expected)
        if iteration >= 5000:
            ga, = torch.autograd.grad(actual, volume, retain_graph=True)
            ge, = torch.autograd.grad(expected, volume, retain_graph=True)
            assert torch.equal(ga, ge)
    assert parallel._timing_fractions(1, dict(settings, tv_start=0)) == (0, .000005)
    assert parallel._timing_fractions(1, dict(settings, resolution_start=0)) == (1, 0)
    assert parallel._timing_fractions(7501, dict(settings, tv_start=7500)) == (1, .000005)


def test_early_timing_tv_renders_full_lattice_and_backpropagates():
    import torch
    from med_guidance.frozen_volume_regularizer import FrozenVolumeRegularizer
    settings = dict(resolution_start=5000, resolution_ramp=1000, tv_start=0, tv_ramp=200, tv_blend=1000)
    reference = FrozenVolumeRegularizer.__new__(FrozenVolumeRegularizer)
    reference.shape, reference.normalization = (4, 4, 4), dict(lower=0., scale=1.)
    reference.weights = [torch.ones((3, 4, 4)), torch.ones((4, 3, 4)), torch.ones((4, 4, 3))]
    reference.coefficient, reference.device_weights, reference.evidence = .1, None, {}
    reg = parallel.TimingTV(reference, settings)
    parameter = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4, 1).requires_grad_()
    calls, events = [], []
    model = SimpleNamespace(get_xyz=torch.zeros(2, 3),
        grid_sample=lambda grid: calls.append(grid) or parameter)
    low = torch.ones(1, 2, 2, 2, 1, requires_grad=True)
    loss = parallel._timing_loss(reg, model, 'full grid', low, 0, settings, events.append)
    loss.backward()
    assert calls == ['full grid'] and parameter.grad.abs().sum() > 0 and low.grad is None
    assert events[0]['extra_full_volume'] and events[0]['tv_loss'] > 0
    # Reuse the existing full-resolution forward during transition/full stages.
    calls.clear()
    parallel._timing_loss(reg, model, 'unused', parameter, 5000, settings, events.append)
    assert not calls and not events[-1]['extra_full_volume']
    parallel._timing_loss(None, model, 'unused', low, 0, dict(settings, tv_start=None), events.append)
    assert not calls and events[-1]['tv_loss'] == 0


def test_timing_instrumentation_preserves_density_and_uses_independent_loss_clocks():
    import ast
    source = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    modified = parallel._instrument_timing_trainer(source)
    ast.parse(modified, feature_version=(3, 9))
    assert modified.count('_timing_loss(') == modified.count('_timing_setup(') == 1
    assert 'if frozen_regularizer is not None and iteration >= low_reso_stage:' not in modified
    assert 'if freeze_densify_after_low_res:\n        densify_until_iter = min(densify_until_iter, low_reso_stage)' in modified
    assert "growth_comparison.observe(iteration+1)" in modified
    assert 'timing_resolution_start > 0' in modified
    assert source.count('gaussians.densify_and_prune(') == modified.count('gaussians.densify_and_prune(')
    with pytest.raises(ValueError, match='anchor'):
        parallel._instrument_timing_trainer(source.replace('alpha = (iteration - low_reso_stage + 1)', 'alpha = 0'))


def _complete_timing_fixture(suite, manifest, name):
    """Synthetic execution evidence for scheduler/report tests; no renderer."""
    exp = parallel.capacity.unique(manifest, name)
    attempt = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'
    directory = attempt/'outputs'/'fixture'
    directory.mkdir(parents=True)
    checkpoint_dir = directory/'checkpoints'
    checkpoint_dir.mkdir()
    settings, end = exp['settings'], exp['expected_steps']
    records = [dict(event='timing_setup', settings=settings,
                    operator_sha256=manifest['operator_sha256']),
               dict(event='initial_state', parameter_sha256='same-init')]
    if exp['role'] == 'warmup':
        initial = checkpoint_dir/'timing_initial.pth'
        initial.write_bytes(b'initial checkpoint scheduling fixture')
        (checkpoint_dir/'last_model.pth').write_bytes(b'step 2500 checkpoint scheduling fixture')
        records.append(dict(event='timing_initial_export', global_step=0, checkpoint_sha256=arch.digest(initial)))
    else:
        records.append(dict(event='fork_state', global_step=exp['fork_step'],
                            checkpoint_sha256=exp['resume_sha256'], gaussian_count=50000))
    if settings['tv_start'] is not None:
        records.append(dict(event='frozen_regularization', component_variant='gradient_edge',
                            prior_sha256=manifest['reference']['frozen_volume_prior_sha256']))
    for step in range(exp.get('fork_step', 0)+100, end+1, 100):
        full, tv = parallel._timing_fractions(step, settings)
        records += [dict(event='test', global_step=step, **{
            'test/psnr_3d': 20+step/15000, 'test/ssim_3d': .8, 'test/vol_mse': .01,
            'test/gaussian_count': 300000 if step >= 5000 else 50000}),
            dict(event='timing_step', global_step=step, full_fraction=full, tv_fraction=tv,
                 tv_loss=tv, extra_full_volume=bool(tv and step <= settings['resolution_start']))]
    train, val = parallel.transfer.v2.angle_arrays(6)
    records += [dict(event='growth_budget_verified', observed_steps=end, cap=300000,
                     peak_count=300000, final_count=300000 if end >= 5000 else 50000,
                     exact_checks=max(0, end-4999)),
                dict(event='run_end', stopped_iteration=end, stop_reason='max_iter',
                     acquisition_protocol=manifest['acquisition_protocol'],
                     eval_protocol=dict(train_angles_rad=train.tolist(), val_angles_rad=val.tolist()))]
    log = directory/'train_log.jsonl'
    log.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    arch.dump_json(attempt/'result.json', dict(status='complete', exit_code=0, finished='now',
        run_directory=directory.relative_to(suite).as_posix()))
    return directory


def test_timing_prepare_reuses_controls_and_never_changes_existing_artifacts(history):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    before = {p: arch.digest(p) for p in args.suite.rglob('*') if p.is_file()}
    suite, manifest = parallel.prepare_timing_ablation(args.suite)
    assert len(manifest['experiments']) == 9
    assert sum(e['role'] == 'measured' for e in manifest['experiments']) == 6
    assert {e['condition'] for e in manifest['experiments'] if e.get('reused')} == {'C3_growth_full', 'T4_growth_edge'}
    assert parallel.prepare_timing_ablation(args.suite)[1] == manifest
    assert all(arch.digest(p) == sha for p, sha in before.items())
    original = arch.read_manifest(args.suite/'baseline')
    cfg = parallel.capacity.read_config(args.suite/'baseline', parallel.capacity.unique(original, 'C3_growth_full'))
    for exp in manifest['experiments']:
        candidate = parallel.capacity.read_config(suite, exp)
        for key in ('low_reso_stage', 'densify_until_iter', 'non_xyz_lr_decay_start',
                    'non_xyz_lr_decay_end', 'growth_comparison_full_step', 'num_gaussian', 'max_gaussians'):
            assert candidate.get(key) == cfg.get(key)
    warmdir = _complete_timing_fixture(suite, manifest, 'W_timing_2500')
    assert parallel._timing_row(suite, manifest, parallel.capacity.unique(manifest, 'W_timing_2500'))['status'] == 'complete'
    manifest = parallel._bind_timing_prefix(suite, manifest)
    for name in ('A_T0', 'A_R0', 'A_T2500', 'A_R2500'):
        exp = parallel.capacity.unique(manifest, name)
        assert warmdir in Path(exp['resume_checkpoint']).parents
        assert exp['fork_step'] == (2500 if '2500' in name else 0)
    assert parallel._bind_timing_prefix(suite, manifest) == manifest
    exp = parallel.capacity.unique(manifest, 'A_T0')
    directory = _complete_timing_fixture(suite, manifest, 'A_T0')
    row = parallel._timing_row(suite, manifest, exp)
    assert row['status'] == 'complete' and not row['audit_errors']
    assert parallel._timing_summary(row)['final']['test/psnr_3d'] == 21
    report = parallel.report_timing_ablation(suite)
    assert (suite/'timing_report.json').is_file() and (suite/'timing_summary.csv').is_file()
    assert next(r for r in report['runs'] if r['condition'] == 'A_T0')['summary']['late_evaluations'] == 11
    # A run that claims an early start but actually gates TV off must fail audit.
    path = directory/'train_log.jsonl'
    records = arch.read_jsonl(path)
    for record in records:
        if record.get('event') == 'timing_step' and record['global_step'] <= 5000:
            record['tv_loss'] = 0
    path.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    assert 'early_TV_not_applied_on_full_lattice' in parallel._timing_row(suite, manifest, exp)['audit_errors']
    # Tampering with the checkpoint is detected before any new launch.
    (warmdir/'checkpoints/timing_initial.pth').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Timing input changed'):
        parallel.verify_timing_ablation(suite)


def test_timing_run_orders_prefix_and_excludes_completed_controls(history, monkeypatch):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    calls = []
    def run(training):
        manifest = arch.read_manifest(training.suite)
        calls.append(training.ids)
        for exp in manifest['experiments']:
            if exp['id'] not in training.ids:
                continue
            assert not exp.get('reused')
            if arch.latest_receipt(training.suite, exp):
                continue
            _, command = arch.training_command(training, training.suite, exp, training.suite/'unused', '0')
            assert '--timing-training-worker' in command
            if exp['role'] == 'measured':
                assert '--resume' in command
            _complete_timing_fixture(training.suite, manifest, exp['condition'])
    monkeypatch.setattr(arch, 'run', run)
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *a: pytest.fail('No MedGemma'))
    report = parallel.run(parallel.parse_args(['--timing-ablation', '--suite', str(args.suite)]))
    assert calls[0] == ['abdomen_v6_W_timing_2500'] and len(calls[1]) == 6
    assert all(r['status'] == 'complete' for r in report['runs'] if r.get('role') == 'measured')
    suite = args.suite/'timing_ablation_v1'
    receipts = {p: arch.digest(p) for p in suite.rglob('result.json')}
    parallel.run(parallel.parse_args(['--timing-ablation', '--suite', str(args.suite)]))
    assert {p: arch.digest(p) for p in suite.rglob('result.json')} == receipts
    calls.clear()
    parallel.run(parallel.parse_args(['--timing-ablation-report', '--suite', str(args.suite)]))
    assert not calls
    old_load = parallel.capacity.load_row
    def controls_with_metrics(s, m, e):
        row = old_load(s, m, e)
        if e['condition'] in ('C3_growth_full', 'T4_growth_edge'):
            row['evaluations'] = {str(step): dict(zip(arch.METRICS, (20., .8, .01)))
                                  for step in range(100, 15001, 100)}
        return row
    monkeypatch.setattr(parallel.capacity, 'load_row', controls_with_metrics)
    report = parallel.report_timing_ablation(suite)
    # The new 2500-step prefix has recorded evaluations before this intervention.
    # The 7500 arm resumes at 5000, so this fixture has no divergent pre-fork data.
    contrast = next(c for c in report['contrasts'] if c['child'] == 'A_R2500')
    assert contrast['delta_final']['test/psnr_3d'] == 1.
    assert contrast['attribution'] == 'pre_intervention_difference'
    assert contrast['pre_intervention_max_psnr_gap'] > 0
    assert not contrast['exact_shared_checkpoint']


def test_timing_dry_run_and_late_only_need_no_new_prefix(history, monkeypatch, capsys):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.run(parallel.parse_args(['--timing-ablation', '--suite', str(args.suite), '--dry-run']))
    assert 'Pending dependency' in capsys.readouterr().out
    suite = args.suite/'timing_ablation_v1'
    assert not list(suite.rglob('result.json'))
    parallel.run(parallel.parse_args(['--timing-ablation', '--suite', str(args.suite),
                                     '--timing-conditions', 'A_T7500', 'A_R7500', '--dry-run']))
    output = capsys.readouterr().out
    assert '--timing-training-worker' in output and 'W_timing_2500' not in output
    assert '--fork-step 5000' in output
    with pytest.raises(ValueError, match='requires'):
        parallel.run(parallel.parse_args(['--timing-conditions', 'A_T0']))


def test_timing_late_mean_does_not_use_an_incomplete_window():
    values = {str(step): dict(zip(arch.METRICS, (20, .8, .01))) for step in range(14000, 15001, 100)}
    row = dict(evaluations=values)
    assert parallel._timing_summary(row)['late_mean']['test/psnr_3d'] == 20
    values.pop('14500')
    assert parallel._timing_summary(row)['late_mean'] is None


def test_timing_retry_preserves_failed_attempt_and_rejects_active_attempt(history, capsys):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    suite, manifest = parallel.prepare_timing_ablation(args.suite)
    exp = parallel.capacity.unique(manifest, 'A_T7500')
    attempt = suite/'runs'/f'{exp["id"]}_s2027'/'attempt_001'
    attempt.mkdir(parents=True)
    receipt = attempt/'result.json'
    arch.dump_json(receipt, dict(status='failed', exit_code=1, finished='now'))
    before = arch.digest(receipt)
    command = ['--timing-ablation', '--suite', str(args.suite), '--timing-conditions',
               'A_T7500', '--dry-run']
    with pytest.raises(RuntimeError, match='retry-failed'):
        parallel.run(parallel.parse_args(command))
    parallel.run(parallel.parse_args(command + ['--retry-failed']))
    assert 'attempt_002' in capsys.readouterr().out
    assert arch.digest(receipt) == before and not (attempt.parent/'attempt_002').exists()
    arch.dump_json(receipt, dict(status='running'))
    with pytest.raises(RuntimeError, match='Active or unknown'):
        parallel.run(parallel.parse_args(command + ['--retry-failed']))
    with pytest.raises(SystemExit):
        parallel.parse_args(['--timing-ablation', '--sampling-ablation'])


def _completed_phase_a(history):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    suite, manifest = parallel.prepare_timing_ablation(args.suite)
    _complete_timing_fixture(suite, manifest, 'W_timing_2500')
    manifest = parallel._bind_timing_prefix(suite, manifest)
    for exp in manifest['experiments']:
        if exp['role'] == 'measured':
            _complete_timing_fixture(suite, manifest, exp['condition'])
    return suite, manifest


def test_timing_interaction_reuses_initial_state_without_modifying_phase_a(history):
    import hashlib
    source, original = _completed_phase_a(history)
    before = {p: arch.digest(p) for p in history[0].suite.rglob('*') if p.is_file()}
    suite, manifest = parallel.prepare_timing_interaction(history[0].suite)
    assert [e['condition'] for e in manifest['experiments']] == ['A_R0_T0', 'A_R0_T5000']
    initial = parallel.capacity.unique(original, 'A_T0')
    source_config = parallel.capacity.read_config(source, initial)
    for exp in manifest['experiments']:
        assert exp['fork_step'] == 0 and exp['resume_checkpoint'] == initial['resume_checkpoint']
        assert exp['resume_sha256'] == initial['resume_sha256'] and exp['expected_steps'] == 15000
        cfg = parallel.capacity.read_config(suite, exp)
        assert cfg['timing_ablation']['resolution_start'] == 0
        assert cfg['timing_ablation']['tv_start'] == (0 if exp['condition'] == 'A_R0_T0' else 5000)
        assert not cfg['timing_ablation']['export_initial'] and not cfg.get('stop_after_step')
        assert {k: v for k, v in cfg.items() if k != 'timing_ablation'} == {
            k: v for k, v in source_config.items() if k != 'timing_ablation'}
    assert parallel.prepare_timing_interaction(history[0].suite)[1] == manifest
    assert all(arch.digest(p) == sha for p, sha in before.items())
    # This is the deployed phase-A operator, not a new hash silently replacing it.
    assert hashlib.sha256(parallel._timing_operator_source().encode()).hexdigest() == (
        '8d62aaf54a545d2f4e266382958eb08f6e56a161a804fd5daaf1c67223a63420')
    old = parallel.capacity.unique(original, 'A_T0')
    directory = source/arch.latest_receipt(source, old)['run_directory']
    with (directory/'train_log.jsonl').open('a', encoding='utf-8') as stream:
        stream.write('{}\n')
    with pytest.raises(ValueError, match='Timing input changed'):
        parallel.verify_timing_interaction(suite)


def test_timing_interaction_requires_completed_phase_a_and_dry_runs_only_two(history, capsys):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.prepare_timing_ablation(args.suite)
    with pytest.raises(ValueError, match='controls/prefix'):
        parallel.prepare_timing_interaction(args.suite)
    assert not (args.suite/'timing_interaction_v1').exists()
    # Supply the saved evidence without executing any GPU worker.
    source = args.suite/'timing_ablation_v1'
    original = arch.read_manifest(source)
    _complete_timing_fixture(source, original, 'W_timing_2500')
    original = parallel._bind_timing_prefix(source, original)
    for name in ('A_T0', 'A_R0'):
        _complete_timing_fixture(source, original, name)
    capsys.readouterr()
    parallel.run(parallel.parse_args(['--timing-interaction', '--suite', str(args.suite),
                                     '--gpus', '0', '--workers-per-gpu', '2', '--dry-run']))
    output = capsys.readouterr().out
    assert output.count('--timing-training-worker') == 2 and output.count('--fork-step 0') == 2
    assert '--fork-step 5000' not in output and 'W_timing_2500_s2027.yaml' not in output
    assert not list((args.suite/'timing_interaction_v1').rglob('result.json'))
    with pytest.raises(SystemExit):
        parallel.parse_args(['--timing-interaction', '--timing-ablation'])
    with pytest.raises(ValueError, match='requires --timing-ablation'):
        parallel.run(parallel.parse_args(['--timing-interaction', '--timing-conditions', 'A_T0']))


def test_timing_interaction_schedules_only_new_arms_and_reports_drift(history, monkeypatch):
    source, original = _completed_phase_a(history)
    args = history[0]
    before = {p: arch.digest(p) for p in args.suite.rglob('*') if p.is_file()}
    old_load = parallel.capacity.load_row
    def baseline_metrics(s, m, e):
        row = old_load(s, m, e)
        if e['condition'] in ('C3_growth_full', 'T4_growth_edge'):
            score = 19 if e['condition'] == 'C3_growth_full' else 22
            row['evaluations'] = {str(step): dict(zip(arch.METRICS, (score, .8, .01)))
                                  for step in range(100, 15001, 100)}
        return row
    monkeypatch.setattr(parallel.capacity, 'load_row', baseline_metrics)
    launched = []
    def execute(training):
        assert training.suite.name == 'timing_interaction_v1' and training.workers_per_gpu == 2
        manifest = arch.read_manifest(training.suite)
        assert set(training.ids) == {'abdomen_v6_A_R0_T0', 'abdomen_v6_A_R0_T5000'}
        for exp in manifest['experiments']:
            if arch.latest_receipt(training.suite, exp):
                continue
            _, command = arch.training_command(training, training.suite, exp, training.suite/'unused', '0')
            assert '--timing-training-worker' in command and command[command.index('--fork-step')+1] == '0'
            _complete_timing_fixture(training.suite, manifest, exp['condition'])
            launched.append(exp['condition'])
    monkeypatch.setattr(arch, 'run', execute)
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *a: pytest.fail('No MedGemma'))
    command = ['--timing-interaction', '--suite', str(args.suite), '--workers-per-gpu', '2']
    report = parallel.run(parallel.parse_args(command))
    assert report['all_complete'] and len(launched) == 2
    assert report['interaction']['final']['test/psnr_3d'] == -1
    contrast = next(c for c in report['contrasts'] if c['child'] == 'A_R0_T5000' and c['parent'] == 'A_R0')
    assert contrast['exact_shared_checkpoint'] and contrast['shared_checkpoint_step'] == 0
    assert contrast['pre_intervention_evaluations'] == 50 and contrast['pre_intervention_max_psnr_gap'] == 0
    suite = args.suite/'timing_interaction_v1'
    receipts = {p: arch.digest(p) for p in suite.rglob('result.json')}
    parallel.run(parallel.parse_args(command))
    assert len(launched) == 2 and all(arch.digest(p) == sha for p, sha in receipts.items())
    monkeypatch.setattr(arch, 'run', lambda *a: pytest.fail('Report must not train'))
    parallel.run(parallel.parse_args(['--timing-interaction-report', '--suite', str(args.suite)]))
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert (suite/'interaction_report.json').is_file() and (suite/'interaction_summary.csv').is_file()
    row = next(r for r in report['runs'] if r['condition'] == 'A_R0_T5000')
    path = Path(row['directory'])/'train_log.jsonl'
    records = arch.read_jsonl(path)
    next(r for r in records if r.get('event') == 'test' and r['global_step'] == 100)['test/psnr_3d'] += .2
    path.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    report = parallel.report_timing_interaction(suite)
    contrast = next(c for c in report['contrasts'] if c['child'] == 'A_R0_T5000' and c['parent'] == 'A_R0')
    assert contrast['attribution'] == 'pre_intervention_difference'
    assert contrast['pre_intervention_max_psnr_gap'] == pytest.approx(.2)


def test_timing_interaction_effect_sign_missing_windows_and_invalid_cells():
    names = ('A_R0_T5000', 'A_R0_T0', 'T4_growth_edge', 'A_T0')
    rows = {name: dict(status='complete', summary={scope: dict(zip(arch.METRICS, values))
              for scope in ('final', 'late_mean')}) for name, values in zip(names,
              ((29, .89, .001), (26, .84, .004), (27, .88, .002), (26, .85, .003)))}
    effect = parallel._timing_interaction_effect(rows)
    assert effect['final'] == pytest.approx(dict(zip(arch.METRICS, (2, .02, -.002))))
    rows['A_T0']['summary']['late_mean'] = None
    assert parallel._timing_interaction_effect(rows)['late_mean'] is None
    rows['A_T0']['status'] = 'invalid'
    assert parallel._timing_interaction_effect(rows)['final'] is None


def test_body_trainer_injection_has_one_hook_and_passes_no_gt():
    import ast
    source = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    result = parallel._instrument_body_trainer(source)
    hook = '        _body_sampling_step(gaussians, grid, ct_projector, projs, iteration+1)\n'
    assert result.count(hook) == 1 and result.replace(hook, '') == source.lstrip('\ufeff')
    ast.parse(result, feature_version=(3, 9))
    with pytest.raises(ValueError, match='per-iteration'):
        parallel._instrument_body_trainer(source.replace('growth_comparison.observe(iteration+1)', 'pass'))


def test_newborn_injection_changes_only_setup_and_density_call():
    import ast
    source = (parallel.ROOT/'train_ct_recon.py').read_text(encoding='utf-8')
    modified = parallel._instrument_sampling_trainer(source)
    ast.parse(modified, feature_version=(3, 9))
    assert modified.count('_sampling_setup(') == modified.count('_sampling_densify(') == 1
    restored = modified.replace(
        '    frozen_regularizer = _sampling_setup(frozen_regularizer, config, train_log_path)\n', '')
    restored = restored.replace(
        "_sampling_densify(gaussians, grid, iteration, max_grad=config['max_grad'], "
        "min_intensity=config['min_intensity'], sigma_extent=config['sigma_extent'])",
        "gaussians.densify_and_prune(config['max_grad'], config['min_intensity'], sigma_extent=config['sigma_extent'])")
    assert restored == source.lstrip('\ufeff')


def test_guided_birth_changes_only_native_newborn_positions(monkeypatch):
    import torch
    from model_harness import load_model_class, make_model, populate_adam
    cls = load_model_class(monkeypatch)
    original, guided = make_model(cls), make_model(cls)
    for model in (original, guided):
        populate_adam(model)
        model.max_gaussians = 14
        with torch.no_grad():
            model._scaling[:3].fill_(torch.tensor(.008).log())
            model._scaling[3:].fill_(torch.tensor(.08).log())
        model._xyz.grad = torch.ones_like(model._xyz)
    grid = torch.stack(torch.meshgrid(*([torch.linspace(0, 1, 8)]*3), indexing='ij'), -1)[None]
    events = []
    targets = [2, 4, 8, 10, 12]
    controller = parallel.BodyGuidedBirth([targets], 100, events.append)
    kwargs = dict(max_grad=.01, min_intensity=.0001, sigma_extent=2)
    torch.manual_seed(2027)
    with torch.no_grad():
        original.densify_and_prune(**kwargs)
    state = torch.get_rng_state()
    torch.manual_seed(2027)
    controller.densify(guided, grid, 100, **kwargs)
    assert torch.equal(torch.get_rng_state(), state)  # No additional RNG consumption.
    assert guided.last_density_stats == original.last_density_stats
    assert len(guided.get_xyz) == len(original.get_xyz) <= 14
    for name in ('_intensity', '_scaling', '_rotation'):
        assert torch.equal(getattr(guided, name), getattr(original, name))
    assert torch.equal(guided._xyz[3:8], grid.reshape(-1, 3)[targets])
    assert torch.equal(guided._xyz[:3], original._xyz[:3])
    for left, right in zip(guided.optimizer.param_groups, original.optimizer.param_groups):
        for key, value in guided.optimizer.state[left['params'][0]].items():
            assert torch.equal(value, original.optimizer.state[right['params'][0]][key])
    assert events[0]['redirected'] == 5 and events[0]['appended'] == 9
    assert events[0]['global_step'] == 101
    # An ordinary append outside native densification (e.g. G's top-up) is untouched.
    xyz = torch.tensor([[.123, .234, .345]])
    with torch.no_grad():
        guided.densification_postfix(xyz, guided._intensity[:1],
                                    guided._scaling[:1], guided._rotation[:1])
    assert torch.equal(guided._xyz[-1:], xyz) and len(events) == 1


def test_sampling_factorial_reuses_controls_and_preserves_old_body_operator(history, monkeypatch):
    import numpy as np
    import torch
    from test_v2_medgemma_tv import complete_inference, predicted_tissue
    args = history[0]
    plan = parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.full.prepare_semantic(args.suite, plan)
    child = args.suite/'medgemma'
    volume = torch.from_numpy(np.load(child/'snapshot/intermediate_volume.npy'))
    complete_inference(child, predicted_tissue(volume))
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--diagnose-body']))
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--plan-body-sampling',
                                     '--new-samples', '4', '--sampling-stride', '4']))
    body_suite, body_manifest = parallel.prepare_body_reconstruction(args.suite)
    old = {p: arch.digest(p) for p in args.suite.rglob('*') if p.is_file()}
    suite, manifest = parallel.prepare_sampling_ablation(args.suite)
    assert len(manifest['experiments']) == 9
    measured = [e for e in manifest['experiments'] if e['role'] == 'measured']
    assert {e['factors'] for e in measured} == {'', 'S', 'G', 'T', 'GS', 'GT', 'ST', 'GST'}
    assert {e['condition'] for e in measured if e.get('reused')} == {
        'C0_native', 'C3_growth_full', 'T4_growth_edge'}
    assert all(arch.digest(p) == sha for p, sha in old.items())
    assert parallel.verify_body_reconstruction(body_suite) == body_manifest
    assert parallel.prepare_sampling_ablation(args.suite)[1] == manifest
    for exp in manifest['experiments']:
        cfg = parallel.capacity.read_config(suite, exp)
        cfg.pop('sampling_ablation', None)
        if exp['condition'] != 'W_GS':
            baseline = arch.read_manifest(args.suite/'baseline')
            parent = parallel.capacity.unique(baseline, exp['audit_as'])
            assert cfg == parallel.capacity.read_config(args.suite/'baseline', parent)
    calls = []
    def launch(a):
        calls.append(a.ids)
        assert a.dry_run and a.defer_report
        for exp in manifest['experiments']:
            if exp['id'] in a.ids:
                _, command = arch.training_command(a, suite, exp, suite/'unused', '0')
                assert '--sampling-training-worker' in command
                assert '--resume' not in command
    monkeypatch.setattr(arch, 'run', launch)
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *_: pytest.fail('Unexpected MedGemma'))
    parallel.run(parallel.parse_args(['--sampling-ablation', '--suite', str(args.suite), '--dry-run']))
    assert calls == [[f'abdomen_v6_{n}' for n in ('S_native', 'T_native', 'ST_native', 'W_GS')]]
    # Report uses all twelve single-factor contrasts; never compares an unaligned best.
    def row(s, m, exp):
        value = 20 + len(exp['factors'])
        evaluations = {str(i): dict(zip(arch.METRICS, (value, .8, .01)))
                       for i in (5100, 5400, 15000)}
        if exp['condition'] == 'C0_native':
            evaluations.pop('15000')
        value = dict(exp, status='complete', evaluations=evaluations)
        if exp['condition'] in ('GS_growth', 'GST_growth_edge'):
            value.update(resume_sha256='new-shared-fork', fork_step=5000,
                         fork_evidence=dict(checkpoint_sha256='new-shared-fork', global_step=5000))
        return value
    monkeypatch.setattr(parallel, '_sampling_row', row)
    report = parallel.run(parallel.parse_args(['--sampling-ablation-report', '--suite', str(args.suite)]))
    assert len(calls) == 1 and len(report['contrasts']) == 12
    comparison = next(p for p in report['contrasts'] if p['child'] == 'S_native' and p['parent'] == 'C0_native')
    assert comparison['common_end_step'] == 5400 and comparison['delta_whole_best'] is None
    assert not comparison['exact_shared_checkpoint']
    assert next(p for p in report['contrasts'] if p['child'] == 'GST_growth_edge'
                and p['parent'] == 'GS_growth')['exact_shared_checkpoint']
    (suite/'target_plan.json').write_text('{}')
    with pytest.raises(ValueError, match='artifact changed'):
        parallel.verify_sampling_ablation(suite)


def test_sampling_audit_does_not_attribute_pre_tv_drift_to_tv():
    metrics = lambda psnr: dict(zip(arch.METRICS, (psnr, .8, .01)))
    parent = dict(condition='S_native', initial_parameter_sha256='same',
                  evaluations={'100': metrics(20), '4900': metrics(23)})
    child = dict(condition='ST_native', initial_parameter_sha256='same',
                 evaluations={'100': metrics(20), '4900': metrics(23.6)})
    audit = parallel._sampling_contrast_audit(child, parent, 'T', False)
    assert audit['attribution_status'] == 'no_intervention_in_common_window'
    assert audit['same_initial_parameters'] and not audit['exact_shared_checkpoint']
    pre = audit['pre_intervention']
    assert pre['common_evaluations'] == 2
    assert pre['first_recorded_difference']['step'] == 4900
    assert pre['max_absolute_gap']['test/psnr_3d'] == pytest.approx(.6)
    # Reaching TV later does not erase the already different trajectories.
    assert parallel._sampling_contrast_audit(child, parent, 'T', True)[
        'attribution_status'] == 'pre_intervention_difference'
    assert parallel._sampling_contrast_audit(child, parent, 'G', True)[
        'attribution_status'] == 'bundled_recipe_single_runs'


def test_sampling_shared_fork_requires_matching_runtime_evidence_not_arm_names():
    metrics = dict(zip(arch.METRICS, (27, .8, .01)))
    parent = dict(condition='GS_growth', resume_sha256='shared', fork_step=5000,
                  evaluations={'5000': metrics})
    child = dict(parent, condition='GST_growth_edge')
    audit = lambda: parallel._sampling_contrast_audit(child, parent, 'T', True)
    assert not audit()['exact_shared_checkpoint']
    parent['fork_evidence'] = child['fork_evidence'] = dict(checkpoint_sha256='shared', global_step=5000)
    assert audit()['attribution_status'] == 'shared_checkpoint_single_pair'
    assert audit()['pre_intervention']['source'] == 'merged_shared_warmup'
    child['fork_evidence'] = dict(checkpoint_sha256='other', global_step=5000)
    assert not audit()['exact_shared_checkpoint']


def test_sampling_audit_does_not_call_missing_preperiod_matched():
    row = dict(evaluations={'200': dict(zip(arch.METRICS, (23, .8, .01)))})
    result = parallel._sampling_contrast_audit(row, row, 'S', True,
                                             [dict(global_step=101, redirected=5)])
    assert result['pre_intervention']['common_evaluations'] == 0
    assert result['pre_intervention']['recorded_difference_detected'] is None
    assert result['pre_intervention']['max_absolute_gap'] is None
    assert result['attribution_status'] == 'independent_runs_single_seed'


def test_body_branch_prepare_reuses_t4_fork_and_only_schedules_new_condition(history, monkeypatch):
    import numpy as np
    import torch
    from test_v2_medgemma_tv import complete_inference, predicted_tissue
    args = history[0]
    plan = parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.full.prepare_semantic(args.suite, plan)
    child = args.suite/'medgemma'
    volume = torch.from_numpy(np.load(child/'snapshot/intermediate_volume.npy'))
    complete_inference(child, predicted_tissue(volume))
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--diagnose-body']))
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--plan-body-sampling', '--new-samples', '4', '--sampling-stride', '4']))
    before = {p: arch.digest(p) for p in args.suite.rglob('*') if p.is_file()}
    suite, manifest = parallel.prepare_body_reconstruction(args.suite)
    assert manifest['uses_medgemma'] is False and len(manifest['experiments']) == 1
    exp, = manifest['experiments']
    parent_manifest = parallel.full.verify_baseline(args.suite)
    parent = parallel.capacity.unique(parent_manifest, 'T4_growth_edge')
    assert exp['resume_sha256'] == parent['resume_sha256'] and exp['resume_checkpoint'] == parent['resume_checkpoint']
    assert exp['frozen_volume_prior_sha256'] == parent['frozen_volume_prior_sha256']
    cfg = parallel.capacity.read_config(suite, exp)
    cfg.pop('body_sampling_reconstruction')
    assert cfg == parallel.capacity.read_config(args.suite/'baseline', parent)
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert parallel.prepare_body_reconstruction(args.suite)[1] == manifest
    calls = []
    def training(a):
        calls.append(a.ids)
        assert a.suite == suite and a.dry_run and a.defer_report
        entry, command = arch.training_command(a, suite, exp, suite/'attempt', '0')
        assert entry == Path(parallel.__file__).resolve()
        assert '--body-training-worker' in command
        assert command[command.index('--resume')+1] == parent['resume_checkpoint']
        assert command[command.index('--fork-step')+1] == '5000'
    monkeypatch.setattr(arch, 'run', training)
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *_: pytest.fail('No MedGemma inference'))
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('No repeated baseline'))
    parallel.run(parallel.parse_args(['--suite', str(args.suite), '--body-guided-reconstruction', '--dry-run']))
    assert calls == [[exp['id']]]
    # Scientific source pins continue to validate after adding the new operator.
    parallel.full.verify_baseline(args.suite)
    parallel.full.verify_semantic(args.suite)
    (suite/'target_plan.json').write_text('{}')
    with pytest.raises(ValueError, match='artifact changed'):
        parallel.verify_body_reconstruction(suite)


@pytest.mark.parametrize('workers,gpus', [(1, ['0']), (2, ['0']), (2, ['0', '1'])])
def test_full_suite_passes_slots_in_order_and_skips_completed_baseline(history, monkeypatch, workers, gpus):
    args = history[0]
    args.workers_per_gpu, args.retry_failed, args.gpus = workers, False, gpus
    calls = []

    def baseline(child):
        assert child.workers_per_gpu == workers and child.gpus == gpus
        assert child.wandb_mode == args.wandb_mode and not child.retry
        calls.append('baseline')
        complete_new_baseline(history)

    def training(child):
        assert calls[-2:] == ['infer', 'bind']
        assert child.workers_per_gpu == workers and child.gpus == gpus
        assert child.wandb_mode == args.wandb_mode and not child.retry
        manifest = parallel.full.verify_semantic(args.suite)
        assert child.ids == [exp['id'] for exp in manifest['experiments']]
        assert child.defer_report and child.original_root is None
        calls.append('training')

    def infer(suite, manifest, gpu):
        assert gpu == gpus[0]
        calls.append('infer')

    monkeypatch.setattr(parallel.transfer, 'run', baseline)
    monkeypatch.setattr(parallel.semantic, 'infer', infer)
    monkeypatch.setattr(parallel.semantic, 'bind_priors', lambda *_: calls.append('bind'))
    monkeypatch.setattr(arch, 'run', training)
    monkeypatch.setattr(parallel.semantic, 'report', lambda *_: calls.append('semantic_report'))
    monkeypatch.setattr(parallel.full, 'report', lambda *_: {'all_complete': True})
    parallel.run(args)
    assert calls == ['baseline', 'infer', 'bind', 'training', 'semantic_report']
    pin = arch.digest(args.suite/'baseline/manifest.json')
    calls.clear()
    parallel.run(args)
    assert calls == ['infer', 'bind', 'training', 'semantic_report']
    assert arch.digest(args.suite/'baseline/manifest.json') == pin
    assert not (args.suite/'active_full_rerun.lock').exists()
    assert not (args.suite/'medgemma/active_run.lock').exists()
    records = list((args.suite/'launches').glob('parallel_*.json'))
    assert len(records) == 2
    for path in records:
        record = json.loads(path.read_text())
        assert record['status'] == 'complete' and record['workers_per_gpu'] == workers


def test_real_scheduler_runs_two_jobs_on_one_gpu_and_preserves_completed(tmp_path, monkeypatch):
    suite = tmp_path/'suite'
    suite.mkdir()
    experiments = [dict(id=name, seed=2027) for name in ('done', 'M1', 'M2', 'M3')]
    arch.dump_json(suite/'manifest.json', dict(experiments=experiments, steps=15000))
    done = suite/'runs/done_s2027/attempt_001/result.json'
    done.parent.mkdir(parents=True)
    arch.dump_json(done, dict(status='complete'))
    done_hash = arch.digest(done)
    failed = suite/'runs/M3_s2027/attempt_001/result.json'
    failed.parent.mkdir(parents=True)
    arch.dump_json(failed, dict(status='failed', finished='2026-10-18', exit_code=1))
    failed_hash = arch.digest(failed)
    entry = tmp_path/'trainer.py'
    entry.write_text('# mocked training entry\n')
    monkeypatch.setattr(arch, 'verify_suite', lambda *_: None)
    monkeypatch.setattr(arch, 'training_command', lambda args, suite, exp, attempt, gpu:
                        (entry, [exp['id'], str(attempt), gpu]))
    monkeypatch.setattr(arch, 'collect_run', lambda *_: {'status': 'complete'})
    barrier, mutex = threading.Barrier(2), threading.Lock()
    active, peak, launched = 0, 0, []

    def subprocess(command, **kwargs):
        nonlocal active, peak
        name, attempt, gpu = command
        assert gpu == '0' and kwargs['env']['WANDB_MODE'] == 'online'
        with mutex:
            active += 1
            peak = max(peak, active)
            launched.append(name)
        try:
            if name in ('M1', 'M2'):
                barrier.wait(timeout=5)
            (Path(attempt)/'outputs/result').mkdir(parents=True)
            return SimpleNamespace(returncode=0)
        finally:
            with mutex:
                active -= 1

    monkeypatch.setattr(arch.subprocess, 'run', subprocess)
    args = parallel.parse_args(['--gpus', '0', '--workers-per-gpu', '2', '--retry-failed'])
    training = parallel.training_args(args, suite, ['0'])
    training.ids = [exp['id'] for exp in experiments]
    parallel.check_attempts(suite, {'experiments': experiments}, args.retry_failed)
    arch.run(training)
    assert peak == 2 and sorted(launched) == ['M1', 'M2', 'M3']
    assert arch.digest(done) == done_hash
    assert arch.digest(failed) == failed_hash
    assert (failed.parent.parent/'attempt_002/result.json').is_file()
    assert len(list((suite/'runs').glob('*/attempt_*'))) == 5
    launched.clear()
    parallel.check_attempts(suite, {'experiments': experiments}, args.retry_failed)
    arch.run(training)
    assert not launched  # All complete: a second invocation submits nothing.


@pytest.mark.parametrize('status,finished,retry,allowed', [
    ('complete', True, False, True),
    ('failed', True, False, False),
    ('failed', True, True, True),
    ('failed', False, True, False),
    ('running', True, True, False),
    ('unknown', True, True, False),
])
def test_retry_only_accepts_finished_failures(tmp_path, status, finished, retry, allowed):
    exp = dict(id='M1', seed=2027)
    receipt = tmp_path/'runs/M1_s2027/attempt_001/result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt, dict(status=status, finished='2026-10-18' if finished else None))
    before = arch.digest(receipt)
    if allowed:
        parallel.check_attempts(tmp_path, {'experiments': [exp]}, retry)
    else:
        with pytest.raises(RuntimeError):
            parallel.check_attempts(tmp_path, {'experiments': [exp]}, retry)
    assert arch.digest(receipt) == before


def test_missing_latest_receipt_does_not_hide_behind_old_completed_attempt(tmp_path):
    exp = dict(id='M1', seed=2027)
    receipt = tmp_path/'runs/M1_s2027/attempt_001/result.json'
    receipt.parent.mkdir(parents=True)
    arch.dump_json(receipt, dict(status='complete'))
    (receipt.parent.parent/'attempt_002').mkdir()
    with pytest.raises(RuntimeError, match='later attempts'):
        parallel.check_attempts(tmp_path, {'experiments': [exp]}, True)


def test_dry_run_does_not_submit_or_change_existing_manifest(history, monkeypatch):
    args = history[0]
    args.workers_per_gpu, args.retry_failed, args.dry_run = 2, False, True
    parallel.full.prepare(args)
    before = arch.digest(args.suite/'baseline/manifest.json')
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('Unexpected training'))
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *_: pytest.fail('Unexpected inference'))
    parallel.run(args)
    assert arch.digest(args.suite/'baseline/manifest.json') == before
    assert not (args.suite/'baseline/runs').exists()
    assert not (args.suite/'medgemma').exists()
    assert not (args.suite/'launches').exists()


def test_lock_is_shared_with_original_launcher_and_is_not_removed(history, monkeypatch):
    args = history[0]
    args.workers_per_gpu, args.retry_failed = 2, False
    parallel.full.prepare(args)
    lock = args.suite/'active_full_rerun.lock'
    lock.write_text('existing owner')
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('Unexpected training'))
    with pytest.raises(FileExistsError):
        parallel.run(args)
    assert lock.read_text() == 'existing owner'


def test_invalid_slots_rejected_before_preparing(tmp_path):
    args = parallel.parse_args(['--suite', str(tmp_path/'new'), '--workers-per-gpu', '0'])
    with pytest.raises(ValueError, match='at least 1'):
        parallel.run(args)
    assert not args.suite.exists()
    defaults = parallel.parse_args([])
    assert defaults.workers_per_gpu == 1 and defaults.wandb_mode == 'online'


def test_oom_recovery_uses_other_inference_gpu_and_only_launches_m(history, monkeypatch, capsys):
    import numpy as np
    import torch
    from test_v2_medgemma_tv import predicted_tissue

    args = history[0]
    args.phase, args.workers_per_gpu, args.gpus = 'medgemma', 2, ['0']
    args.retry_failed, args.retry_inference, args.inference_gpu = False, False, '1'
    plan = parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.full.prepare_semantic(args.suite, plan)
    suite = args.suite/'medgemma'
    baseline_hash = arch.digest(args.suite/'baseline/manifest.json')
    input_hashes = {p: arch.digest(suite/p) for p in ('snapshot/intermediate_volume.npy', 'inference.yaml')}
    source_hashes = parallel.full.verify_semantic(args.suite)['source_sha256'].copy()
    calls = []
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('Must never rerun C0/C3/T4/warmups'))
    monkeypatch.setattr(parallel.semantic, 'model_fingerprint', lambda *_: {'config.json': 'test'})

    def failed_infer(command, **kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '1'
        calls.append('oom')
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        (output/'partial.txt').write_text('retain failed evidence')
        kwargs['stdout'].write('torch.cuda.OutOfMemoryError: CUDA out of memory\n')
        raise parallel.semantic.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(parallel.semantic.subprocess, 'run', failed_infer)
    monkeypatch.setattr(arch, 'run', lambda *_: pytest.fail('No training after failed inference'))
    with pytest.raises(RuntimeError, match='no training was launched'):
        parallel.run(args)
    assert 'CUDA out of memory' in capsys.readouterr().out
    receipt_hash = arch.digest(suite/'inference_result.json')
    manifest_hash = arch.digest(suite/'manifest.json')
    assert not (suite/'active_run.lock').exists()
    assert not (args.suite/'active_full_rerun.lock').exists()

    def successful_infer(command, **kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '1'
        calls.append('infer')
        output = Path(command[command.index('--output')+1])
        assert not output.exists()
        output.mkdir()
        reference = torch.from_numpy(np.load(suite/'snapshot/intermediate_volume.npy'))
        np.save(output/'tissue_volume.npy', predicted_tissue(reference).numpy(), allow_pickle=False)
        (output/'medgemma_raw.json').write_text('[]')

    def training(child):
        calls.append('M_training')
        assert child.gpus == ['0'] and child.workers_per_gpu == 2
        manifest = parallel.full.verify_semantic(args.suite)
        assert manifest['prior_binding_complete'] and manifest['inference_status'] == 'complete'
        assert child.ids == [exp['id'] for exp in manifest['experiments']]
        assert {exp['condition'] for exp in manifest['experiments']} == set(parallel.semantic.ARMS)

    args.retry_inference = True
    monkeypatch.setattr(parallel.semantic.subprocess, 'run', successful_infer)
    monkeypatch.setattr(arch, 'run', training)
    monkeypatch.setattr(parallel.semantic, 'report', lambda *_: None)
    monkeypatch.setattr(parallel.full, 'report', lambda *_: {'all_complete': True})
    parallel.run(args)
    assert calls == ['oom', 'infer', 'M_training']
    archived, = (suite/'failed_inference').iterdir()
    assert arch.digest(archived/'inference_result.json') == receipt_hash
    assert arch.digest(archived/'manifest_before.json') == manifest_hash
    assert (archived/'localization/partial.txt').read_text() == 'retain failed evidence'
    assert 'CUDA out of memory' in (archived/'inference_console.log').read_text()
    assert arch.digest(args.suite/'baseline/manifest.json') == baseline_hash
    assert all(arch.digest(suite/p) == sha for p, sha in input_hashes.items())
    assert all(arch.digest(arch.ROOT/p) == sha for p, sha in source_hashes.items())
    calls.clear()
    parallel.run(args)
    assert calls == ['M_training']  # Scheduler checks completed training; inference is cached.
    assert len(list((suite/'failed_inference').iterdir())) == 1


def failed_inference_fixture(tmp_path):
    manifest = dict(inference_status='not_run', prior_binding_complete=False,
                    artifact_sha256={}, experiments=[dict(id='M1', seed=2027)])
    arch.dump_json(tmp_path/'manifest.json', manifest)
    arch.dump_json(tmp_path/'inference_result.json', dict(status='failed', error='OutOfMemoryError'))
    (tmp_path/'localization').mkdir()
    (tmp_path/'localization/raw.txt').write_text('original raw')
    (tmp_path/'inference_console.log').write_text('original log')
    (tmp_path/'model_sha256.json').write_text('{}')
    return manifest


@pytest.mark.parametrize('state', ['running', 'missing_receipt', 'training', 'bound', 'pinned'])
def test_inference_retry_rejects_active_unknown_or_consumed_evidence(tmp_path, state):
    manifest = failed_inference_fixture(tmp_path)
    if state == 'running':
        arch.dump_json(tmp_path/'inference_result.json', dict(status='running'))
    elif state == 'missing_receipt':
        (tmp_path/'inference_result.json').unlink()
    elif state == 'training':
        (tmp_path/'runs/M1_s2027/attempt_001').mkdir(parents=True)
    elif state == 'bound':
        manifest['prior_binding_complete'] = True
    elif state == 'pinned':
        manifest['artifact_sha256']['localization/raw.txt'] = arch.digest(tmp_path/'localization/raw.txt')
    with pytest.raises(RuntimeError):
        parallel.archive_failed_inference(tmp_path, manifest)
    assert not (tmp_path/'failed_inference').exists()
    assert (tmp_path/'localization/raw.txt').read_text() == 'original raw'


def test_archive_rolls_back_a_failed_move(tmp_path, monkeypatch):
    manifest = failed_inference_fixture(tmp_path)
    originals = {p: arch.digest(p) for p in tmp_path.rglob('*') if p.is_file()}
    rename = Path.rename

    def fail_move(path, target):
        if path == tmp_path/'model_sha256.json':
            raise OSError('simulated filesystem failure')
        return rename(path, target)

    monkeypatch.setattr(Path, 'rename', fail_move)
    with pytest.raises(OSError, match='filesystem failure'):
        parallel.archive_failed_inference(tmp_path, manifest)
    assert all(arch.digest(p) == sha for p, sha in originals.items())
    record, = (tmp_path/'failed_inference').glob('*/archive_record.json')
    assert json.loads(record.read_text())['status'] == 'rolled_back'


def test_m_phase_rejects_incomplete_baseline_and_dry_run_keeps_failure(history, monkeypatch):
    args = history[0]
    args.phase, args.workers_per_gpu, args.retry_failed, args.retry_inference = 'medgemma', 2, False, True
    parallel.full.prepare(args)
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('Unexpected baseline training'))
    with pytest.raises(ValueError, match='baseline/warmup conditions complete'):
        parallel.run(args)
    complete_new_baseline(history)
    parallel.full.prepare_semantic(args.suite, parallel.full.read_plan(args.suite))
    receipt = args.suite/'medgemma/inference_result.json'
    arch.dump_json(receipt, dict(status='failed', error='OutOfMemoryError'))
    before = arch.digest(receipt)
    args.dry_run = True
    parallel.run(args)
    assert arch.digest(receipt) == before
    assert not (args.suite/'medgemma/failed_inference').exists()


def test_log_command_reads_last_80_lines_without_preparing(tmp_path, capsys):
    log = tmp_path/'medgemma/inference_console.log'
    log.parent.mkdir()
    log.write_text(''.join(f'line_{i:03d}\n' for i in range(100)))
    parallel.run(parallel.parse_args(['--suite', str(tmp_path), '--show-inference-log']))
    output = capsys.readouterr().out
    assert 'line_019' not in output and 'line_020' in output and 'line_099' in output
    assert not (tmp_path/'rerun_manifest.json').exists()


@pytest.fixture
def consensus_case(history, monkeypatch):
    import copy
    import numpy as np
    import yaml
    from med_guidance.guidance_config import GuidanceConfig
    from med_guidance.slice_sampler import sample_slices
    from med_guidance.tissue_single import parse_single_reply
    args = history[0]
    root = args.suite
    plan = parallel.full.prepare(args)
    complete_new_baseline(history)
    parallel.full.prepare_semantic(root, plan)
    suite = root/'medgemma'
    # Small test phantom: five centers, two isolated bone candidates, matching
    # soft tissue across all centers. This reproduces the reported failure.
    config_path = suite/'inference.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    cfg['med_guidance']['slice_stride'] = 4
    config_path.write_text(yaml.safe_dump(cfg))
    manifest = arch.read_manifest(suite)
    manifest['artifact_sha256']['inference.yaml'] = arch.digest(config_path)
    arch.dump_json(suite/'manifest.json', manifest)
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    volume = np.load(suite/'snapshot/intermediate_volume.npy')
    results = []
    for record in sample_slices(volume, 'abdomen', 6, guidance):
        z = record['metadata']['slice_index']
        items, rois, rejected, queries = [], [], [], []
        for cell, label in ((35, 'soft_tissue'), (36, 'bone' if z in (8, 16) else 'unknown')):
            targets = [dict(cell_id=cell)]
            raw = json.dumps(dict(label=label, confidence=.9))
            found, accepted, blocked = parse_single_reply(raw, targets, guidance)
            queries.append(dict(metadata=dict(record['metadata'], tissue_query_mode='single_patch'),
                targets=targets, raw=raw, status='ok', raw_rois=found, rois=accepted, rejected_rois=blocked))
            items += found
            rois += accepted
            rejected += blocked
        results.append(dict(metadata=record['metadata'], raw='\n\n'.join(q['raw'] for q in queries),
            status='ok', raw_rois=items, rois=rois, rejected_rois=rejected, queries=queries))
    (suite/'localization').mkdir()
    arch.dump_json(suite/'localization/medgemma_raw.json', results)
    arch.dump_json(suite/'model_sha256.json', {'model': 'original'})
    arch.dump_json(suite/'inference_result.json', dict(status='failed', error='Both bone and soft_tissue need support'))
    (suite/'inference_console.log').write_text('original failed consensus log')
    monkeypatch.setattr(parallel.semantic, 'model_fingerprint', lambda *_: {'model': 'original'})
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    return root, suite, copy.deepcopy(results)


def mock_localizer(monkeypatch, label='bone', confidence=.9, fail_at=None):
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    calls = []
    monkeypatch.setattr(MedGemmaLocalizer, 'load', lambda *_: None)
    monkeypatch.setattr(MedGemmaLocalizer, 'release', lambda *_: None)

    def predict(self, query):
        calls.append((query['metadata']['slice_index'], query['patch_cells'][0]['cell_id']))
        if len(calls) == fail_at:
            raise RuntimeError('simulated OOM')
        return json.dumps(dict(label=label, confidence=confidence))
    monkeypatch.setattr(MedGemmaLocalizer, 'predict_text', predict)
    return calls


def test_consensus_plan_only_checks_four_new_neighbors_and_preserves_raw(consensus_case, monkeypatch):
    root, suite, original = consensus_case
    before = {path: arch.digest(path) for path in suite.rglob('*') if path.is_file()}
    calls = mock_localizer(monkeypatch)
    parallel._consensus_run(SimpleNamespace(suite=root, gpu='0', dry_run=True, retry_failed=False))
    plan = json.loads((suite/parallel.CONSENSUS_DIRECTORY/'plan.json').read_text())
    assert plan['missing_classes'] == ['bone']
    assert {(job['z'], job['cell_id']) for job in plan['jobs']} == {(7, 36), (9, 36), (15, 36), (17, 36)}
    assert not calls and all(arch.digest(path) == sha for path, sha in before.items())
    assert not (suite/'localization/tissue_volume.npy').exists()


@pytest.mark.parametrize('label,confidence', [('unknown', .9), ('soft_tissue', .9), ('bone', .4)])
def test_unconfirmed_neighbors_never_produce_bone_or_repeat_queries(consensus_case, monkeypatch, label, confidence):
    root, suite, _ = consensus_case
    old_receipt = arch.digest(suite/'inference_result.json')
    calls = mock_localizer(monkeypatch, label, confidence)
    args = SimpleNamespace(suite=root, gpu='0', dry_run=False, retry_failed=False)
    for _ in range(2):
        with pytest.raises(ValueError, match='still lacks two-class'):
            parallel._consensus_run(args)
    assert len(calls) == 4
    report = json.loads((suite/parallel.CONSENSUS_DIRECTORY/'support_report.json').read_text())
    assert report['final_voxels']['bone'] == 0
    assert report['final_voxels']['soft_tissue'] == report['base_voxels']['soft_tissue'] > 0
    assert arch.digest(suite/'inference_result.json') == old_receipt
    assert not (suite/'localization/tissue_volume.npy').exists()
    assert not (root/'active_full_rerun.lock').exists()


def test_confirmed_recovery_installs_audited_prior_without_baseline_or_query_repeats(consensus_case, monkeypatch):
    import numpy as np
    import torch
    root, suite, _ = consensus_case
    old_raw = arch.digest(suite/'localization/medgemma_raw.json')
    old_receipt = arch.digest(suite/'inference_result.json')
    baseline = arch.digest(root/'baseline/manifest.json')
    config = arch.digest(suite/'inference.yaml')
    before = parallel.full.verify_semantic(root)
    source = before['source_sha256'].copy()
    calls = mock_localizer(monkeypatch)
    args = SimpleNamespace(suite=root, gpu='0', dry_run=False, retry_failed=False)
    parallel._consensus_run(args)
    manifest = parallel.full.verify_semantic(root)
    assert manifest['inference_status'] == 'complete'
    assert manifest['inference_protocol']['id'] == parallel.CONSENSUS_PROTOCOL
    assert manifest['source_sha256'] == source
    archive = suite/manifest['inference_protocol']['original_archive']
    assert arch.digest(archive/'localization/medgemma_raw.json') == old_raw
    assert arch.digest(archive/'inference_result.json') == old_receipt
    assert arch.digest(root/'baseline/manifest.json') == baseline
    assert arch.digest(suite/'inference.yaml') == config
    support = torch.from_numpy(np.load(suite/'localization/tissue_volume.npy'))
    assert support[0].count_nonzero() > 0 and support[1].count_nonzero() > 0
    assert not support[0, 10:15].any()  # No interpolation between the two distant anchors.
    parallel._consensus_run(args)
    assert len(calls) == 4
    parallel.semantic.bind_priors(suite, manifest)
    assert parallel.full.verify_semantic(root)['prior_binding_complete']
    assert not (suite/'runs').exists()
    report = parallel.run(parallel.parse_args(['--suite', str(root), '--diagnose-tissue']))
    assert report['both_classes_retained']
    before_audit = {p: arch.digest(p) for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(parallel.semantic, 'infer', lambda *_: pytest.fail('Audit started inference'))
    monkeypatch.setattr(parallel.arch, 'run', lambda *_: pytest.fail('Audit started training'))
    monkeypatch.setattr(parallel.full, 'prepare', lambda *_: pytest.fail('Audit prepared a suite'))
    effect = parallel.run(parallel.parse_args(['--suite', str(root), '--audit-semantic-effect']))
    assert all(arch.digest(p) == sha for p, sha in before_audit.items())
    assert not effect['training_started'] and not effect['model_inference_started']
    assert effect['sampling_protocol'] == parallel.CONSENSUS_PROTOCOL
    assert effect['coverage']['M1_medgemma']['bone']['voxels'] == int((support[0] > 0).sum())
    assert effect['coverage']['M1_medgemma']['soft_tissue']['voxels'] == int((support[1] > 0).sum())
    for label in ('bone', 'soft_tissue'):
        item = effect['coverage']['M1_medgemma'][label]
        assert item['foreground_fraction'] == pytest.approx(item['voxels'] / effect['foreground_voxels'])
    assert effect['comparisons']['M1_medgemma - M2_swapped']['gradient_delta_over_parent'] > 0
    assert len(calls) == 4 and not (suite/'runs').exists()
    new_files = {p for p in root.rglob('*') if p.is_file()} - set(before_audit)
    assert new_files == {suite/'diagnostics/semantic_effect_report.json'}


def test_effect_audit_never_prepares_missing_priors(consensus_case, monkeypatch):
    root, suite, _ = consensus_case
    before = {p: arch.digest(p) for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(parallel.semantic, 'bind_priors', lambda *_: pytest.fail('Unexpected new prior'))
    with pytest.raises(ValueError, match='existing bound M priors'):
        parallel.run(parallel.parse_args(['--suite', str(root), '--audit-semantic-effect']))
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert not (suite/'diagnostics').exists()


def test_recovery_retries_only_failed_generation_and_keeps_previous_answers(consensus_case, monkeypatch):
    root, suite, _ = consensus_case
    calls = mock_localizer(monkeypatch, fail_at=3)
    args = SimpleNamespace(suite=root, gpu='0', dry_run=False, retry_failed=False)
    with pytest.raises(RuntimeError, match='simulated OOM'):
        parallel._consensus_run(args)
    before = {path: arch.digest(path) for path in (suite/parallel.CONSENSUS_DIRECTORY/'queries').rglob('result.json')}
    args.retry_failed = True
    parallel._consensus_run(args)
    assert len(calls) == 5
    assert all(arch.digest(path) == sha for path, sha in before.items())


def test_public_entry_finishes_recovery_subprocess_before_training(history, monkeypatch):
    args = history[0]
    parallel.full.prepare(args)
    complete_new_baseline(history)
    args.workers_per_gpu, args.retry_failed = 2, False
    args.phase, args.recover_consensus, args.retry_inference = 'medgemma', True, False
    args.inference_gpu = '1'
    calls = []
    import subprocess

    def worker(command, **kwargs):
        calls.append('recovery_process_exited')
        assert '--consensus-worker' in command and command[-1] == '1'
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, 'run', worker)
    monkeypatch.setattr(parallel, 'run_semantic', lambda *_: calls.append('training'))
    monkeypatch.setattr(parallel, 'report_suite', lambda *_: {'all_complete': True})
    monkeypatch.setattr(parallel.transfer, 'run', lambda *_: pytest.fail('Unexpected baseline repeat'))
    parallel.run(args)
    assert calls == ['recovery_process_exited', 'training']


def test_login_action_never_prepares_experiments(tmp_path, monkeypatch):
    import sys
    keys = []
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(parallel.getpass, 'getpass', lambda *_: 'test-secret')
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(login=lambda **kw: keys.append(kw) or True))
    monkeypatch.setattr(parallel.full, 'prepare', lambda *_: pytest.fail('Unexpected preparation'))
    assert parallel.run(parallel.parse_args(['--login-wandb', '--suite', str(tmp_path/'unused')])) == 0
    assert keys == [dict(key='test-secret', relogin=True, verify=True, host=None)]
    assert not (tmp_path/'unused').exists()
