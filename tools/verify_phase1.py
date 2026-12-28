"""Phase 1 integrity/config checks and optional unmodified baseline training smoke test.

Run from the copied project: python tools/verify_phase1.py --smoke
The smoke config only shortens training/log intervals; model, loss, data and geometry stay unchanged.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--source", type=Path, help="Optional original project for preservation check")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report_dir = root / "docs" / "phase1"
    manifest = json.loads((report_dir / "baseline_manifest.json").read_text(encoding="utf-8"))
    errors = []
    source = args.source.resolve() if args.source else Path(manifest["source"])
    check_source = source.is_dir()
    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file() or digest(path) != entry["sha256"]:
            errors.append(f"Copy mismatch: {entry['path']}")
        if check_source:
            original = source / entry["path"]
            if not original.is_file() or digest(original) != entry["sha256"]:
                errors.append(f"Source mismatch: {entry['path']}")
    parsed_files = 0
    for path in root.rglob("*.py"):
        if "__pycache__" not in path.parts:
            try:
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
                parsed_files += 1
            except (SyntaxError, UnicodeError) as exc:
                errors.append(str(exc))
    modules = ("torch", "numpy", "yaml", "PIL", "cv2", "skimage", "odl", "astra", "wandb", "plyfile", "simple_knn", "transformers")
    installed = {name: importlib.util.find_spec(name) is not None for name in modules}
    matrix = []
    if installed["numpy"] and installed["yaml"]:
        import numpy as np
        import yaml
        for anatomy in ("abdomen", "chest", "foot", "head", "jaw"):
            for views in (6, 8, 10):
                config_path = root / "configs" / f"{anatomy}_{views}.yaml"
                config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                data_path = root / config["img_path"]
                with np.load(data_path, allow_pickle=False) as data:
                    shape = list(data["data"].shape)
                ok = config["num_proj"] == views and config["img_size"] == [128, 128, 128] and shape == [128, 128, 128]
                matrix.append({"config": str(config_path.relative_to(root)), "data_shape": shape, "ok": ok})
                if not ok:
                    errors.append(f"Configuration/data mismatch: {config_path.name}")
    else:
        errors.append("Config/data checks need numpy and PyYAML")
    result = {
        "python": sys.executable, "python_version": sys.version,
        "files_checked": len(manifest["files"]), "python_files_parsed": parsed_files,
        "source_checked": check_source, "errors": errors,
        "modules_found": installed, "nvcc": shutil.which("nvcc"), "config_matrix": matrix,
        "static_status": "PASS" if not errors else "FAIL", "training_status": "NOT_RUN",
    }
    if args.smoke and not errors:
        import yaml
        config = yaml.safe_load((root / "configs" / "abdomen_6.yaml").read_text(encoding="utf-8"))
        config.update(max_iter=2, log_iter=1, val_iter=1, image_save_iter=1)
        smoke_path = report_dir / "baseline_smoke.yaml"
        smoke_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        command = [sys.executable, "train_ct_recon.py", "--config", str(smoke_path),
                   "--output_path", str(report_dir / "smoke_run")]
        environment = dict(os.environ, WANDB_MODE="disabled", WANDB_SILENT="true", PYTHONIOENCODING="utf-8")
        result["training_command"] = command
        log_path = report_dir / "baseline_smoke.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
        result["training_exit_code"] = process.returncode
        summaries = sorted((report_dir / "smoke_run").glob("outputs/*/train_summary.json"))
        summary_ok = False
        if summaries:
            summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
            summary_ok = summary.get("status") == "completed"
        result["training_status"] = "PASS" if process.returncode == 0 and summary_ok else "FAIL"
        result["training_log"] = str(log_path.relative_to(root))
    (report_dir / "validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("files_checked", "python_files_parsed", "source_checked", "static_status", "training_status", "errors")}, indent=2))
    return int(bool(errors) or (args.smoke and result["training_status"] != "PASS"))


if __name__ == "__main__":
    sys.exit(main())
