#!/usr/bin/env bash
# 18 early-stage jobs: two 4090 GPUs x nine concurrent workers, one full wave.
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:-results/ablation_split_quota_s2026_2028}"
if [ "$#" -gt 0 ]; then
    shift
fi
if [ "$#" -gt 0 ]; then
    gpus=("$@")
else
    gpus=(0 1)
fi

# The user's measured setup reaches 100% GPU utilization at nine workers/GPU
# while using only about 8.3 GiB of 48 GiB. Override if throughput measurements
# later show a better setting.
workers_per_gpu="${WORKERS_PER_GPU:-9}"
cpu_threads_per_worker="${CPU_THREADS_PER_WORKER:-1}"

if [ ! -f "$suite/manifest.json" ]; then
    python tools/ablate_architecture.py prepare \
      --suite "$suite" --steps 5000 --seeds 2026 2027 2028
fi

python tools/ablate_architecture.py run \
  --suite "$suite" --group split_quota --gpus "${gpus[@]}" \
  --workers-per-gpu "$workers_per_gpu" \
  --cpu-threads-per-worker "$cpu_threads_per_worker" \
  --wandb-mode online

