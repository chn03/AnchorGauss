"""Build a small update for an existing standalone copy; never package data or model weights."""
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    files = [root/'train_ct_recon.py', root/'models/gaussian_model.py', root/'README_MED_GUIDANCE.md', root/'.gitignore']
    for name in ('med_guidance','tests','tools','configs/med_guidance','docs'):
        files.extend(path for path in (root/name).rglob('*')
                     if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc')
    destination = root/'release'
    destination.mkdir(exist_ok=True)
    manifest = []
    archive_path = destination/'3dgr_medgemma_reallocation_update.zip'
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            relative = path.relative_to(root).as_posix()
            archive.write(path, relative)
            manifest.append(dict(path=relative, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size))
        archive.writestr('UPDATE_MANIFEST.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Update ZIP integrity check failed')
        assert not any(name.startswith(('data/', '.test_deps/', 'models/medgemma-')) for name in archive.namelist())
    print(json.dumps(dict(archive=str(archive_path), files=len(manifest), bytes=archive_path.stat().st_size)))


if __name__ == '__main__':
    main()
