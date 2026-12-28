#!/usr/bin/env bash
# Seed-2027 diagnosis of the 6000-step boundary: 20 jobs, ten per GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:-results/ablation_boundary_s2027}"
if [ "$#" -gt 0 ]; then
    shift
fi
if [ "$#" -gt 0 ]; then
    gpus=("$@")
else
    gpus=(0 1)
fi
workers_per_gpu="${WORKERS_PER_GPU:-10}"
cpu_threads_per_worker="${CPU_THREADS_PER_WORKER:-1}"

if [ ! -f "$suite/manifest.json" ]; then
    python tools/ablate_architecture.py prepare \
      --suite "$suite" --steps 15000 --seeds 2027
fi

python tools/ablate_architecture.py run \
  --suite "$suite" --group boundary_2027 --gpus "${gpus[@]}" \
  --workers-per-gpu "$workers_per_gpu" \
  --cpu-threads-per-worker "$cpu_threads_per_worker" \
  --wandb-mode online
