#!/usr/bin/env bash
# 18 jobs on two GPUs. Training stays 9-way concurrent; MedGemma is bounded by
# inference_slots_per_gpu (default 2) through cross-process GPU slot locks.
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:-results/ablation_medgemma_stage1_s2026_2028}"
if [ "$#" -gt 0 ]; then
    shift
fi
if [ "$#" -gt 0 ]; then
    gpus=("$@")
else
    gpus=(0 1)
fi
workers_per_gpu="${WORKERS_PER_GPU:-9}"
cpu_threads_per_worker="${CPU_THREADS_PER_WORKER:-1}"

if [ ! -f "$suite/manifest.json" ]; then
    python tools/ablate_architecture.py prepare \
      --suite "$suite" --steps 15000 --seeds 2026 2027 2028
fi

python tools/ablate_architecture.py run \
  --suite "$suite" --group medgemma_stage1 --gpus "${gpus[@]}" \
  --workers-per-gpu "$workers_per_gpu" \
  --cpu-threads-per-worker "$cpu_threads_per_worker" \
  --wandb-mode online

