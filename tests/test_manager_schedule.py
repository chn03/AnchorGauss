import json
from pathlib import Path
import torch
import pytest
import subprocess
from types import SimpleNamespace
from model_harness import load_model_class, make_model, training_config
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.debug.visualization import draw_snapshot, draw_recycle


def test_semantics_only_scheduled_and_debug_outputs(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    model.grid_sample = lambda grid: (grid[..., :1] + grid[..., 1:2]) / 2
    config = training_config(phase=12, snapshot_shape=[9,9,9], semantic_update_iters=[2,4,6],
        structural_start_iter=2, confidence_start_iter=0, confidence_eval_interval=1,
        recycle_enabled=False, slice_stride=3, model_input_size=[16,16], gate_start_iter=2)
    config['low_reso_stage'] = 1
    manager = GuidanceManager(model, config, tmp_path)
    calls = []
    class FakeLocalizer:
        def infer_slices(self, records):
            calls.append(manager.iteration)
            return [dict(status='ok', metadata=r['metadata'], raw='test fixture',
                         rois=[dict(structure_name='synthetic', category='test', confidence=.8,
                                    importance=.5, bbox_2d=[100,100,900,900])]) for r in records]
    manager.localizer = FakeLocalizer()
    axis = torch.linspace(0,1,9)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    for iteration in range(8):
        manager.on_iteration_begin(iteration, grid)
        manager.update_tracker()
        manager.on_iteration_end()
    assert calls == [2,4,6]
    assert manager.last_semantic_update_iter == 6
    directory = tmp_path / 'med_guidance' / 'iter_000006'
    images = draw_snapshot(directory, slices_per_axis=1)
    assert len(images) == 3 and all(Path(image).is_file() for image in images)
    draw_recycle(dict(before_zyx=[[.2,.3,.4]],after_zyx=[[.5,.6,.7]]), tmp_path/'recycle.png')
    assert (tmp_path/'recycle.png').is_file()


def test_semantic_disabled_never_loads_localizer_or_slices(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    model.grid_sample = lambda grid: grid[..., :1]
    cfg = training_config(phase=9, semantic_enabled=False, snapshot_shape=[3,3,3],
                          semantic_update_iters=[6000], recycle_enabled=False)
    manager = GuidanceManager(model, cfg, tmp_path)
    axis = torch.linspace(0,1,3)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    manager.on_iteration_begin(6000, grid)
    assert manager.localizer is None and manager.semantic_volume is None
    assert not (tmp_path/'med_guidance'/'iter_006000'/'slices').exists()


def test_failed_worker_cannot_accept_stale_semantic_response(monkeypatch, tmp_path):
    model = make_model(load_model_class(monkeypatch))
    model.grid_sample = lambda grid: grid[..., :1]
    cfg = training_config(phase=12, model_python='/existing/medgemma/python', snapshot_shape=[3,3,3],
        semantic_update_iters=[6000], model_input_size=[16,16], slice_stride=1, recycle_enabled=False)
    manager = GuidanceManager(model, cfg, tmp_path)
    manager.semantic_volume = torch.ones(3,3,3)
    original = manager.semantic_volume.clone()
    def failed_worker(command, **kwargs):
        assert kwargs['env']['HF_HUB_OFFLINE'] == '1'
        assert command[0] == '/existing/medgemma/python'
        Path(command[-1]).write_text('[]', encoding='utf-8')
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(subprocess, 'run', failed_worker)
    axis = torch.linspace(0,1,3)
    grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)[None]
    with pytest.warns(UserWarning, match='worker exited 1'):
        manager.on_iteration_begin(6000, grid)
    assert torch.equal(manager.semantic_volume, original)
