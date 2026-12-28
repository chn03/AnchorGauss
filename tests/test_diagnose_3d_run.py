import importlib.util
import json
from pathlib import Path
import zipfile

import pytest
import yaml


SPEC = importlib.util.spec_from_file_location("diagnose_3d_run", Path(__file__).parents[1] / "tools" / "diagnose_3d_run.py")
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def write_log(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_full_volume_summary_does_not_mix_train_or_double_count_recycle(tmp_path):
    write_log(tmp_path / "train_log.jsonl", [
        {"event": "run_start", "config": {"low_reso_stage": 5000}},
        {"event": "test", "global_step": 2900, "test/psnr_3d": 24., "test/ssim_3d": .6, "test/vol_mse": .004},
        {"event": "train", "global_step": 3000, "train/psnr_3d": 99., "train/gaussian_count": 80000},
        {"event": "test", "global_step": 3000, "test/psnr_3d": 23., "test/ssim_3d": .59, "test/vol_mse": .005},
        {"event": "test", "global_step": 3800, "test/psnr_3d": 20., "test/vol_mse": .01},
        {"event": "test", "global_step": 15000, "test/psnr_3d": 19., "test/vol_mse": .012},
    ])
    write_log(tmp_path / "med_guidance" / "guidance.jsonl", [
        {"event": "recycle", "iteration": 6500, "actual_recycled_count": 12},
        {"event": "allocation_metrics", "iteration": 6599, "completed_steps": 6600, "actual_recycled_count": 12},
        {"event": "recycle", "iteration": 7000, "actual_recycled_count": 0},
    ])
    semantic_dir = tmp_path / "med_guidance" / "iter_006000"
    semantic_dir.mkdir()
    (semantic_dir / "parsed_roi.json").write_text(json.dumps([
        {"status": "ok", "rois": []},
        {"status": "ok", "rois": [{"structure_name": "visible region"}]},
        {"status": "skipped", "rois": []},
    ]))
    report = diagnostic.analyze_run(tmp_path)
    assert report["best_observed"]["step"] == 2900
    assert report["mse_ratio_latest_to_best"] == pytest.approx(3.)
    assert report["actual_recycled_slot_events"] == 12
    assert report["recycle_positive_events"] == 1
    assert report["semantic_updates"][0]["valid_json_slices"] == 2
    assert report["semantic_updates"][0]["nonempty_roi_slices"] == 1
    assert report["largest_adjacent_psnr_drops"][0]["to_step"] == 3800
    by_request = {r["requested_step"]: r for r in report["key_steps"]}
    assert by_request[2900]["train_psnr_3d_same_step"] is None
    assert by_request[3000]["train_grid"] == "64^3 interleaved subgrid"
    assert by_request[15000]["train_grid"] == "full volume"
    # The tool must say which existing evaluation was selected, not invent step 6000.
    assert by_request[6000]["step"] == 3800
    assert diagnostic.markdown(report).find("不代表独立训练病例集") >= 0


def test_bundle_excludes_checkpoint_volume_weights_and_reports_actual_image_step(tmp_path):
    write_log(tmp_path / "train_log.jsonl", [
        {"event": "test", "global_step": 2900, "test/psnr_3d": 23., "test/vol_mse": .005},
    ])
    for relative in ("checkpoints/best_model.pth", "models/weights.bin", "med_guidance/iter_006000/intermediate_volume.npy",
                     "images/slice_show_row1_gt_row2_pred_iter_3000_23dB_ssim0.6.png"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    report = diagnostic.analyze_run(tmp_path)
    assert not report["guidance_log_present"]
    assert report["comparison_images"][0]["image_step"] == 3000
    _, bundle = diagnostic.write_outputs(report, tmp_path / "diagnostics_3d")
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
    assert any(name.endswith(".png") for name in names)
    assert not any(name.endswith((".pth", ".npy", ".bin")) for name in names)
    assert "report_3d.md" in names


def test_invalid_log_is_reported_with_line_number(tmp_path):
    path = tmp_path / "train_log.jsonl"
    path.write_text('{}\n{"broken":\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r":2: invalid JSON"):
        diagnostic.read_jsonl(path)


def test_short_branches_preserve_schedule_and_only_differ_in_density_control(tmp_path):
    path = tmp_path / "checkpoints" / "best_model.pth"
    path.parent.mkdir()
    path.write_bytes(b"not loaded by diagnostic")
    config = {"max_iter": 15000, "max_grad": 1e-5, "low_reso_stage": 5000, "do_density_control": True,
              "img_path": "original_case.npz", "med_guidance": {"enabled": True}}
    report = {"run_dir": str(tmp_path), "config": config, "saved_best_step": 2900}
    out = tmp_path / "diagnostics_3d"
    diagnostic.prepare_density_branches(report, out)
    on = yaml.safe_load((out / "density_on.yaml").read_text())
    off = yaml.safe_load((out / "density_off.yaml").read_text())
    assert {k for k in on if on[k] != off[k]} == {"do_density_control"}
    assert on["max_iter"] == 5000
    assert on["non_xyz_lr_decay_end"] == 15000
    assert on["max_grad"] == pytest.approx(1e-5)
    assert on["early_stop_patience"] == 0
    assert config["max_iter"] == 15000
    report["saved_best_step"] = 5100
    with pytest.raises(ValueError, match="saved best"):
        diagnostic.prepare_density_branches(report, tmp_path / "invalid")
