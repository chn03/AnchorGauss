#!/usr/bin/env bash
# Three-seed pre-MedGemma confirmation of clone/split budget and ranking.
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:-results/ablation_split_priority_s2026_2028}"
if [ "$#" -gt 0 ]; then
    shift
fi
if [ "$#" -gt 0 ]; then
    gpus=("$@")
else
    gpus=(0 1)
fi
workers_per_gpu="${WORKERS_PER_GPU:-1}"

if [ ! -f "$suite/manifest.json" ]; then
    python tools/ablate_architecture.py prepare \
      --suite "$suite" --steps 5000 --seeds 2026 2027 2028
fi

python tools/ablate_architecture.py run \
  --suite "$suite" --group split_priority --gpus "${gpus[@]}" \
  --workers-per-gpu "$workers_per_gpu" --wandb-mode online

