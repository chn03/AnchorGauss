"""Summarize an existing run's 3D evidence without loading models or changing training."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import zipfile


KEY_STEPS = (3000, 3600, 3800, 6000, 15000)


def read_jsonl(path, required=False):
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON; preserve the original log") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        records.append(record)
    return records


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def metric_row(record):
    return {"step": int(record["global_step"]),
            "psnr_3d": number(record.get("test/psnr_3d")),
            "ssim_3d": number(record.get("test/ssim_3d")),
            "vol_mse": number(record.get("test/vol_mse"))}


def analyze_run(run_dir):
    run_dir = Path(run_dir).resolve()
    records = read_jsonl(run_dir / "train_log.jsonl", required=True)
    config = next((r.get("config", {}) for r in records if r.get("event") == "run_start"), {})
    tests, trains = {}, {}
    for record in records:
        step = number(record.get("global_step"))
        if step is None:
            continue
        if record.get("event") == "test" and number(record.get("test/psnr_3d")) is not None:
            tests[int(step)] = record
        elif record.get("event") == "train":
            trains[int(step)] = record
    tests = [tests[step] for step in sorted(tests)]
    if not tests:
        raise ValueError("No finite test/psnr_3d evaluation records in train_log.jsonl")
    best = max(tests, key=lambda r: r["test/psnr_3d"])
    latest = tests[-1]
    saved_best = {}
    if (run_dir / "best_metrics.json").is_file():
        saved_best = json.loads((run_dir / "best_metrics.json").read_text(encoding="utf-8-sig"))
    best_mse, last_mse = number(best.get("test/vol_mse")), number(latest.get("test/vol_mse"))
    low_stage = config.get("low_reso_stage")
    selected = []
    for wanted in sorted(set(KEY_STEPS + (int(best["global_step"]), int(latest["global_step"])))):
        evaluation = min(tests, key=lambda r: (abs(r["global_step"] - wanted), r["global_step"]))
        row = {"requested_step": wanted, **metric_row(evaluation)}
        train = trains.get(row["step"])
        row["train_psnr_3d_same_step"] = number(train.get("train/psnr_3d")) if train else None
        row["gaussian_count_same_step"] = number(train.get("train/gaussian_count")) if train else None
        row["train_grid"] = ("unknown" if low_stage is None else
                             "64^3 interleaved subgrid" if row["step"] <= low_stage else "full volume")
        selected.append(row)
    drops = []
    for previous, current in zip(tests, tests[1:]):
        delta = current["test/psnr_3d"] - previous["test/psnr_3d"]
        if delta < 0:
            drops.append({"from_step": int(previous["global_step"]),
                          "to_step": int(current["global_step"]), "psnr_delta_db": delta})
    guidance = read_jsonl(run_dir / "med_guidance" / "guidance.jsonl")
    allocations = [r for r in guidance if r.get("event") == "allocation_metrics"]
    recycling = [r for r in guidance if r.get("event") == "recycle"]
    # allocation_metrics repeats aggregate recycle counts: never add those to event totals.
    recycled = sum(number(r.get("actual_recycled_count")) or 0 for r in recycling)
    windows = []
    for lo, hi in ((3000, 4000), (6000, 7000), (12000, 15000)):
        group = [r for r in allocations if lo <= r.get("completed_steps", r.get("iteration", -1) + 1) <= hi]
        windows.append({"from_step": lo, "to_step": hi, "records": group})
    semantics = []
    for directory in sorted((run_dir / "med_guidance").glob("iter_*")):
        if not directory.is_dir() or not re.fullmatch(r"iter_\d+", directory.name):
            continue
        entry = {"iteration": int(directory.name[5:]),
                 "parsed_roi_present": (directory / "parsed_roi.json").is_file(),
                 "semantic_map_present": (directory / "semantic_volume.npy").is_file()}
        error = directory / "semantic_error.json"
        entry["error"] = json.loads(error.read_text(encoding="utf-8-sig")) if error.is_file() else None
        roi_path = directory / "parsed_roi.json"
        if roi_path.is_file():
            roi_results = json.loads(roi_path.read_text(encoding="utf-8-sig"))
            if isinstance(roi_results, list):
                valid = [r for r in roi_results if isinstance(r, dict) and r.get("status") == "ok"]
                entry["valid_json_slices"] = len(valid)
                entry["nonempty_roi_slices"] = sum(bool(r.get("rois")) for r in valid)
        semantics.append(entry)
    images = []
    available = []
    for path in (run_dir / "images").glob("slice_show_row1_gt_row2_pred_iter_*.png"):
        match = re.search(r"_iter_(\d+)_", path.name)
        if match:
            available.append((int(match.group(1)), path))
    for step in sorted({r["step"] for r in selected}):
        if available:
            image_step, path = min(available, key=lambda item: (abs(item[0] - step), item[0], item[1].name))
            images.append({"requested_step": step, "image_step": image_step,
                           "path": path.relative_to(run_dir).as_posix()})
    return {"run_dir": str(run_dir), "config": config,
            "evaluation_protocol": "Single CT; test 3D always compares the full reconstructed volume to the same GT.",
            "best_observed": metric_row(best), "latest_observed": metric_row(latest),
            "saved_best_step": number(saved_best.get("best_iteration")),
            "saved_best_psnr_3d": number(saved_best.get("test/best_psnr_3d")),
            "psnr_change_from_best_db": latest["test/psnr_3d"] - best["test/psnr_3d"],
            "mse_ratio_latest_to_best": last_mse / best_mse if best_mse and last_mse is not None else None,
            "key_steps": selected, "largest_adjacent_psnr_drops": sorted(drops, key=lambda r: r["psnr_delta_db"])[:5],
            "guidance_log_present": (run_dir / "med_guidance" / "guidance.jsonl").is_file(),
            "recycle_event_count": len(recycling), "actual_recycled_slot_events": recycled,
            "recycle_positive_events": sum((number(r.get("actual_recycled_count")) or 0) > 0 for r in recycling),
            "allocation_windows": windows, "semantic_updates": semantics, "comparison_images": images,
            "checkpoints_present": [p.relative_to(run_dir).as_posix()
                                    for p in sorted((run_dir / "checkpoints").glob("*.pth"))]}


def fmt(value):
    return "—" if value is None else f"{value:.6g}" if isinstance(value, (int, float)) else str(value)


def markdown(report):
    best, latest = report["best_observed"], report["latest_observed"]
    lines = ["# 3D 重建诊断", "", f"运行目录：`{report['run_dir']}`", "",
             "本报告仅整理已有日志与文件，未重新渲染、未运行训练，也不据此断言退化原因。", "",
             f"- 日志中最高完整体积 PSNR：第 **{best['step']}** 步，**{fmt(best['psnr_3d'])} dB**。",
             f"- best_metrics.json 记录的保存点：第 **{fmt(report['saved_best_step'])}** 步，**{fmt(report['saved_best_psnr_3d'])} dB**；保存有 min_delta 阈值，可能与精确峰值不同。",
             f"- 最后一次完整体积评价：第 **{latest['step']}** 步，**{fmt(latest['psnr_3d'])} dB**。",
             f"- 最后/最佳时刻体素 MSE 比值：**{fmt(report['mse_ratio_latest_to_best'])}**。", "",
             "## 关键迭代", "", "请求步数与实际记录步数分列；缺少同一步 train 日志时不插值。", "",
             "| 请求步数 | 实际评价步数 | test 3D PSNR | test 3D SSIM | test 体素 MSE | train 3D PSNR | 高斯数量 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["key_steps"]:
        lines.append("| " + " | ".join(fmt(row[k]) for k in
                     ("requested_step", "step", "psnr_3d", "ssim_3d", "vol_mse", "train_psnr_3d_same_step", "gaussian_count_same_step")) + " |")
    lines += ["", "test 3D 始终评价同一份完整 GT；默认前 5000 步 train 3D 评价交错 64³ 子网格，之后评价完整体积。",
              "train 使用本步更新前的输出，test 重新计算更新后的输出。默认 log_iter=200 时，早期 train 日志只采到偏移 (1,1,1)，不是八份子网格的平均。",
              "这些名称不代表独立训练病例集和测试病例集。", "", "## 相邻评价间最大的 PSNR 下降", ""]
    for row in report["largest_adjacent_psnr_drops"]:
        lines.append(f"- {row['from_step']} → {row['to_step']}：{fmt(row['psnr_delta_db'])} dB。")
    lines += ["", "## 引导执行证据", "",
              f"- guidance.jsonl 存在：{report['guidance_log_present']}。缺少日志不能视作执行次数为零。",
              f"- 已记录 recycle 事件：{report['recycle_event_count']}；有实际替换的事件：{report['recycle_positive_events']}。",
              f"- 已记录槽位替换总次数：{report['actual_recycled_slot_events']}（同一槽位重复替换会多次计数；未重复累加 allocation_metrics）。",
              "- 3000–4000、6000–7000、12000–15000 步的原始 allocation_metrics 已保存在 JSON 报告。",
              "- 现有日志不包含独立 clone/split/prune 次数；判断早期断崖仍需终端 Pruning 记录。", ""]
    for entry in report["semantic_updates"]:
        lines.append(f"- iteration={entry['iteration']}：ROI 文件={entry['parsed_roi_present']}；语义图={entry['semantic_map_present']}；合法 JSON 切片={entry.get('valid_json_slices', '未知')}；非空 ROI 切片={entry.get('nonempty_roi_slices', '未知')}；错误={entry['error']}。")
    lines += ["", "语义输出文件存在或 status=ok 不证明定位正确，合法空 ROI 也算解析成功。recycle 的零基 iteration 对应完成步 global_step=iteration+1；快照 iter_006000 在下一次更新前捕获，对应已完成 6000 步。", "",
              "## 已有图像与 checkpoint", ""]
    for item in report["comparison_images"]:
        lines.append(f"- 请求 {item['requested_step']} 步，现有图像 {item['image_step']} 步：`{item['path']}`。")
    lines += ["", "图像用于定性比较；展示图可能各自调整对比度，不能替代固定尺度的体素误差。",
              "默认带 iter 的 slice PNG 保留历史；不带 iter 的三方向图和误差图会被覆盖，只能代表最后一次保存。",
              "默认 last_model.pth 被周期覆盖，不代表保留了每个 500 步 checkpoint；best_model.pth 保存最佳选择。", ""]
    lines.extend(f"- `{path}`" for path in report["checkpoints_present"])
    return "\n".join(lines) + "\n"


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    return value


def write_outputs(report, output_dir):
    root, output_dir = Path(report["run_dir"]), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = output_dir / "report_3d.json", output_dir / "report_3d.md"
    json_path.write_text(json.dumps(clean_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    relative_files = {"config.yaml", "train_log.jsonl", "best_metrics.json", "train_summary.json",
                      "med_guidance/guidance.jsonl", "images/reconstruction_xyz_gt_pred.png",
                      "images/reconstruction_xyz_abs_error.png"}
    relative_files.update(item["path"] for item in report["comparison_images"])
    for path in (root / "med_guidance").glob("iter_*/*.json"):
        if path.name in {"snapshot.json", "parsed_roi.json", "semantic_error.json"}:
            relative_files.add(path.relative_to(root).as_posix())
    archive_path = output_dir / "diagnostics_3d.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, json_path.name)
        archive.write(md_path, md_path.name)
        for relative in sorted(relative_files):
            path = root / relative
            if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                archive.write(path, "run/" + relative)
    return md_path, archive_path


def prepare_density_branches(report, output_dir, stop_step=5000):
    import yaml  # Already used by the training entry point; reports themselves need only stdlib.

    config = report["config"]
    best_path = Path(report["run_dir"]) / "checkpoints" / "best_model.pth"
    saved_step = report["saved_best_step"]
    if not config or not best_path.is_file() or saved_step is None:
        raise ValueError("Branches need run_start config, best_metrics.json and checkpoints/best_model.pth")
    if not 0 <= saved_step < stop_step <= config.get("low_reso_stage", 0):
        raise ValueError("The saved best must precede the stop step, which must not enter the resolution transition")
    if config.get("med_guidance", {}).get("enabled", False):
        guidance = config["med_guidance"]
        # Keep the short experiment before any semantic/gate/recycle intervention.
        if (any(i < stop_step for i in guidance.get("semantic_update_iters", []))
                or guidance.get("gate_start_iter", 6000) < stop_step
                or guidance.get("recycle_start_iter", 6500) < stop_step):
            raise ValueError("This run enables guidance before the branch stop; inspect its schedule first")
    if not config.get("do_density_control", False):
        raise ValueError("Original run did not enable density control; this is not the proposed comparison")
    output_dir = Path(output_dir).resolve()
    paths = [output_dir / "density_on.yaml", output_dir / "density_off.yaml"]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite branch config: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    shared = dict(config, max_iter=stop_step, early_stop_patience=0,
                  non_xyz_lr_decay_end=config.get("non_xyz_lr_decay_end", config["max_iter"]))
    commands = []
    for enabled, path in zip((True, False), paths):
        branch = dict(shared, do_density_control=enabled)
        path.write_text(yaml.safe_dump(branch, sort_keys=False, allow_unicode=True), encoding="utf-8")
        commands.append(shlex.join(["python", "train_ct_recon.py", "--config", str(path),
                                   "--resume", str(best_path), "--output_path", str(output_dir / "branch_runs")]))
    instructions = ("Run from /home/chn/3dgr_medgemma_reallocation using the existing training environment.\n"
                    "Run these two commands sequentially (they share the GPU).\n\n" + "\n\n".join(commands) + "\n")
    command_path = output_dir / "branch_commands.txt"
    command_path.write_text(instructions, encoding="utf-8")
    return command_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing train_log.jsonl")
    parser.add_argument("--output-dir", type=Path, help="Default: RUN_DIR/diagnostics_3d")
    parser.add_argument("--prepare-density-branches", action="store_true", help="Also prepare two resume configs to 5000 steps; does not launch training")
    args = parser.parse_args()
    report = analyze_run(args.run_dir)
    output_dir = args.output_dir or args.run_dir / "diagnostics_3d"
    md_path, archive_path = write_outputs(report, output_dir)
    print(f"Report: {md_path}\nBundle: {archive_path}")
    if args.prepare_density_branches:
        print(f"Branch commands: {prepare_density_branches(report, output_dir)}")


if __name__ == "__main__":
    main()
