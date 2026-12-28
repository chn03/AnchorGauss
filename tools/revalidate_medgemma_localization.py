"""Re-run MedGemma only on saved reconstruction snapshots; no CT retraining."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.ablate_architecture import latest_receipt, parallel_map_by_gpu, read_manifest


def summarize(output):
    records = json.loads((output/'medgemma_raw.json').read_text(encoding='utf-8'))
    raw_rois = [roi for row in records if row.get('status') == 'ok'
                for roi in row.get('raw_rois', row.get('rois', []))]
    accepted = [roi for row in records if row.get('status') == 'ok' for roi in row.get('rois', [])]
    rejected = [item for row in records if row.get('status') == 'ok'
                for item in row.get('rejected_rois', [])]
    reasons = Counter(reason for item in rejected for reason in item.get('reasons', []))
    labels = Counter(roi['structure_name'] for roi in accepted)
    semantic = np.load(output/'semantic_volume.npy', allow_pickle=False)
    importance = np.load(output/'importance_volume.npy', allow_pickle=False)
    return dict(total_slices=len(records), valid_slices=sum(row.get('status') == 'ok' for row in records),
                skipped_slices=sum(row.get('status') != 'ok' for row in records),
                raw_roi_count=len(raw_rois), accepted_roi_count=len(accepted), rejected_roi_count=len(rejected),
                full_frame_raw_rois=sum(roi.get('bbox_2d') == [0,0,1000,1000] for roi in raw_rois),
                rejection_reasons=dict(reasons), accepted_labels=dict(labels),
                semantic_nonzero_fraction=float((semantic > 0).mean()),
                semantic_max=float(semantic.max()), importance_max=float(importance.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--id', default='M2_med_observe_q0')
    parser.add_argument('--iterations', type=int, nargs='+', default=[6000, 9000, 12000])
    parser.add_argument('--gpus', nargs='+', default=['0', '1'])
    parser.add_argument('--workers-per-gpu', type=int, default=2)
    args = parser.parse_args()
    suite, destination = args.suite.resolve(), args.output.resolve()
    if destination.exists():
        raise FileExistsError(f'Use a new output directory: {destination}')
    if args.workers_per_gpu < 1:
        raise ValueError('--workers-per-gpu must be positive')
    destination.mkdir(parents=True)
    manifest = read_manifest(suite)
    experiments = [item for item in manifest['experiments'] if item['id'] == args.id]
    if not experiments:
        raise ValueError(f'Experiment ID not present in suite: {args.id}')
    plans = []
    for exp in experiments:
        receipt = latest_receipt(suite, exp)
        if not receipt or receipt.get('status') != 'complete' or not receipt.get('run_directory'):
            raise RuntimeError(f'Complete source run required: {exp["id"]} seed {exp["seed"]}')
        run = suite / receipt['run_directory']
        for iteration in args.iterations:
            snapshot = run/'med_guidance'/f'iter_{iteration:06d}'
            if not (snapshot/'snapshot.json').is_file() or not (snapshot/'intermediate_volume.npy').is_file():
                raise FileNotFoundError(snapshot)
            output = destination/f'{exp["id"]}_s{exp["seed"]}'/f'iter_{iteration:06d}'
            plans.append(dict(id=exp['id'], seed=exp['seed'], iteration=iteration,
                              snapshot=snapshot, config=suite/exp['config'], output=output))

    slots = [gpu for _ in range(args.workers_per_gpu) for gpu in args.gpus]
    def execute(plan, gpu):
        plan['output'].mkdir(parents=True)
        command = [sys.executable, str(ROOT/'tools/offline_localize.py'),
                   '--snapshot-dir', str(plan['snapshot']), '--config', str(plan['config']),
                   '--output', str(plan['output'])]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='1')
        with (plan['output']/'console.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Offline localization failed: {plan["output"]}/console.log')

    failures = parallel_map_by_gpu(plans, slots, execute)
    rows = []
    for plan in plans:
        row = {key: plan[key] for key in ('id','seed','iteration')}
        if (plan['output']/'medgemma_raw.json').is_file():
            row.update(status='complete', **summarize(plan['output']))
        else:
            row['status'] = 'failed'
        rows.append(row)
    (destination/'localization_report.json').write_text(
        json.dumps(dict(source_suite=str(suite), rows=rows), ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# MedGemma localization revalidation', '',
             'Saved reconstruction snapshots only; CT training was not rerun.', '',
             '| Seed | Iteration | Status | Valid slices | Raw ROIs | Accepted ROIs | Full-frame raw | Semantic nonzero |',
             '|---:|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['status'] == 'complete':
            lines.append(f'| {row["seed"]} | {row["iteration"]} | complete | {row["valid_slices"]}/{row["total_slices"]} | '
                         f'{row["raw_roi_count"]} | {row["accepted_roi_count"]} | {row["full_frame_raw_rois"]} | '
                         f'{row["semantic_nonzero_fraction"]:.6f} |')
        else:
            lines.append(f'| {row["seed"]} | {row["iteration"]} | failed | - | - | - | - | - |')
    lines += ['', 'Inspect the accepted ROI overlays before enabling semantic feedback. Full-frame raw boxes should be rejected, '
              'but a low full-frame rate alone does not establish anatomical correctness.', '']
    (destination/'localization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Report: {destination / "localization_report.md"}')
    if failures:
        raise RuntimeError(f'{len(failures)} localization job(s) failed')


if __name__ == '__main__':
    main()
