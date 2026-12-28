"""Multi-scene scheduling must preserve one run per condition and scene."""
from types import SimpleNamespace
import json

import pytest

from tools import ablate_architecture as arch
from tools import ablate_v2_transfer as transfer
from tools import ablate_v2_transfer_batch as batch


def test_prepare_is_resumable_and_dry_run_starts_no_training(tmp_path, monkeypatch):
    root = tmp_path / 'remaining6'
    scenes = ('foot', 'head', 'jaw')
    args = SimpleNamespace(suite=root, scenes=scenes, seed=2027,
                           baseline_root=None, gradient_fraction=.1)
    batch.prepare(args)
    first = batch.read_plan(root)
    assert first['scenes'] == list(scenes)
    for scene in scenes:
        manifest = transfer.verify(batch.scene_suite(root, scene))
        assert manifest['scene'] == scene and manifest['views'] == 6
        assert len(manifest['experiments']) == 5
    # An old plan can still contain pelvis with no prepared directory or run.
    # Current scope must resume the remaining scenes without touching pelvis.
    first['scenes'].append('pelvis')
    arch.dump_json(root / 'batch_manifest.json', first)
    batch.prepare(args)
    assert batch.read_plan(root) == first
    dry = SimpleNamespace(suite=root, gpus=['0', '1'], workers_per_gpu=1,
                          cpu_threads_per_worker=1, wandb_mode='offline',
                          wandb_project='test', wandb_entity='test', retry=False,
                          dry_run=True)
    batch.run(dry)
    assert not any((batch.scene_suite(root, scene) / 'runs').exists() for scene in scenes)
    assert not batch.scene_suite(root, 'pelvis').exists()
    pending = batch.summarize(root)
    assert [row['scene'] for row in pending] == list(scenes)
    assert all(row['T4_minus_C3_psnr'] is None for row in pending)

    monkeypatch.setattr(batch.capacity, 'load_row', lambda *_: {'status': 'complete'})
    monkeypatch.setattr(batch.transfer, 'run', lambda *_: (_ for _ in ()).throw(
        AssertionError('Completed scene was submitted again')))
    batch.run(dry)


def test_summary_keeps_each_scene_paired_without_cross_scene_average(tmp_path, monkeypatch):
    root = tmp_path / 'batch'
    root.mkdir()
    arch.dump_json(root / 'batch_manifest.json', dict(
        version=1, kind='v2_growth_edge_transfer_batch', scenes=['foot', 'head', 'pelvis'],
        seed=2027, gradient_fraction=.1, baseline_root='native',
        transfer_script_sha256=arch.digest(transfer.__file__)))
    psnr, ssim = arch.METRICS[:2]
    def fake_report(child):
        scene = child.name.removesuffix('6')
        assert scene in ('foot', 'head'), 'Excluded pelvis was read'
        delta = 0.5 if scene == 'foot' else -0.25
        return dict(rows=[dict(condition=name, status='complete',
                               whole_best={psnr: 30.0, ssim: .8, 'step': 5200})
                          for name in transfer.MEASURED + transfer.WARMUPS],
                    comparisons=[dict(child='T4_growth_edge', parent='C3_growth_full',
                                      common_end_step=15000,
                                      delta_common_best={psnr: delta, ssim: .01},
                                      delta_common_postfork_best={psnr: delta, ssim: .01},
                                      delta_fixed_steps={'5200': {psnr: delta/2, ssim: .005}})],
                    primary_contrast_shared_checkpoint=True)
    monkeypatch.setattr(batch.transfer, 'report', fake_report)
    rows = batch.summarize(root)
    assert [row['T4_minus_C3_psnr'] for row in rows] == [0.5, -0.25]
    assert [row['T4_minus_C3_same_step_psnr'] for row in rows] == [0.25, -0.125]
    assert [row['common_end_step'] for row in rows] == [15000, 15000]
    assert (root / 'transfer_batch_report.json').is_file()
    assert (root / 'transfer_batch_summary.csv').is_file()
    report = json.loads((root / 'transfer_batch_report.json').read_text(encoding='utf-8'))
    assert report['all_complete'] and report['excluded_scenes'] == ['pelvis']


def test_new_pelvis_preparation_is_rejected_before_creating_a_suite(tmp_path):
    suite = tmp_path / 'excluded'
    with pytest.raises(ValueError, match='pelvis is excluded'):
        batch.prepare(SimpleNamespace(suite=suite, scenes=['pelvis'], seed=2027,
                                      baseline_root=None, gradient_fraction=.1))
    assert not suite.exists()
