"""Run CPU module tests and record source-preservation evidence. Does not run CT training."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, help='Original project path, read only')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root/'docs'/'validation'
    output.mkdir(parents=True, exist_ok=True)
    source = args.source
    if source is None and (root.parent/'train_ct_recon.py').exists():
        source = root.parent
    manifest = json.loads((root/'docs/phase1/baseline_manifest.json').read_text(encoding='utf-8'))
    changed, missing = [], []
    if source is not None:
        for entry in manifest['files']:
            path = source/entry['path']
            if not path.is_file():
                missing.append(entry['path'])
            elif digest(path) != entry['sha256']:
                changed.append(entry['path'])
    python_files = [root/'train_ct_recon.py', root/'models/gaussian_model.py']
    for directory in ('med_guidance','tests','tools'):
        python_files.extend((root/directory).rglob('*.py'))
    for path in python_files:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    command = [sys.executable, '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider',
               '--junitxml', str(output/'pytest.xml')]
    with (output/'pytest.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    report = dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'), test_exit_code=result.returncode,
                  python_files_parsed=len(python_files), source_checked=str(source) if source else None,
                  original_files_changed=changed, original_files_missing=missing,
                  real_cuda_training='not_executed_by_agent', real_medgemma_inference='not_executed_by_agent')
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print((output/'pytest.log').read_text(encoding='utf-8'))
    print(json.dumps(report, indent=2))
    return int(result.returncode != 0 or bool(changed) or bool(missing))


if __name__ == '__main__':
    sys.exit(main())
