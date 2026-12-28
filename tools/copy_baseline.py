"""Create a byte-identical standalone 3DGR runtime snapshot, without changing source files."""
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    destination = Path(__file__).resolve().parents[1]
    source = destination.parent
    if not (source / "train_ct_recon.py").is_file():
        raise SystemExit("Run this initial copy from the nested project in the original workspace.")
    files = []
    root_suffixes = {".py", ".md", ".yml", ".yaml", ".sh"}
    for path in source.iterdir():
        if path.is_file() and not path.name.startswith("__tmp_"):
            if path.suffix in root_suffixes or path.name in {
                "pip_requirements.txt", "conda_only_requirements.txt"
            }:
                files.append(path)
    for name in ("configs", "models", "gs_utils", "data", "doc"):
        folder = source / name
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                if path.is_symlink():
                    raise RuntimeError(f"Unexpected symlink: {path}")
                files.append(path)
    entries = []
    for path in sorted(files):
        relative = path.relative_to(source)
        target = destination / relative
        before = sha256(path)
        if target.exists():
            raise RuntimeError(f"Refusing to overwrite existing destination: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if sha256(target) != before or sha256(path) != before:
            raise RuntimeError(f"Copy/source integrity failure: {relative}")
        entries.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": before})
    report = {
        "source": str(source), "destination": str(destination),
        "scope": "3DGR runtime, configs, all data, utility scripts and documentation; byte-identical copies",
        "excluded": [".git", ".agents", ".codex", ".vscode", "__pycache__", "__tmp_*",
                     "SAGA-CT", "SAX-NeRF", "results", "archives", "root PDFs/images", "metric spreadsheets",
                     "empty medgemma directory; model weights are absent"],
        "files": entries,
        "source_hashes_unchanged": True,
        "copy_hashes_match": True,
    }
    output = destination / "docs" / "phase1"
    output.mkdir(parents=True, exist_ok=True)
    (output / "baseline_manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"files_copied": len(entries), "bytes_copied": sum(x["bytes"] for x in entries),
                      "hashes_match": True, "source_unchanged": True}))


if __name__ == "__main__":
    main()
