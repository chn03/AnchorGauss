#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
DEFAULT_TRAIN_SCRIPT="$REPO_ROOT/train_ct_recon.py"

TRAIN_SCRIPT="$DEFAULT_TRAIN_SCRIPT"
PYTHON_BIN="${PYTHON_BIN:-python}"

CONFIG_LIST=""
CONFIG_FILE=""
declare -a CONFIG_GLOBS=()

GPU_GROUPS="0"
PARALLEL=0
PARALLEL_EXPLICIT=0
GROUP_COUNT=0

OUTPUT_PATH="."
WANDB_PROJECT="3dgr"
WANDB_ENTITY="3dgr"
WANDB_RUN_PREFIX=""

DRY_RUN=0
FAIL_FAST=0
DISABLE_EARLY_STOP=1
declare -a EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash run_3dgr_multi_group_parallel.sh [options] [-- extra_train_args]

Required (at least one):
  --config-list CSV              Comma-separated config paths
  --config-file PATH             Text file: one config path per line (# for comments)
  --config-glob GLOB             Glob pattern for configs (can be passed multiple times)

Main options:
  --gpu-groups SPEC              GPU groups separated by ';' (default: 0)
                                 examples: "0;1;2;3" or "0,1;2,3"
  --group-count N                Expand single --gpu-groups into N logical groups
                                 (single-card multi-group helper, e.g. --gpu-groups 0 --group-count 4)
  --parallel N                   Max concurrent logical groups
                                 (default: number of unique gpu groups)
  --output-path PATH             Passed to train script --output_path (default: .)
  --train-script PATH            Train entry (default: train_ct_recon.py)
  --python BIN                   Python executable (default: python)

W&B options:
  --wandb-project NAME           Passed to --wandb_project (default: 3dgr)
  --wandb-entity NAME            Passed to --wandb_entity (default: 3dgr)
  --wandb-run-prefix PREFIX      Prefix for auto-generated --wandb_run_name

Control:
  --dry-run                      Print commands without execution
  --fail-fast                    Stop a worker when one assigned job fails
  --disable-early-stop           Disable metric early-stop in per-job config (default: enabled)
  --keep-early-stop              Keep original early-stop behavior from config
  -h, --help                     Show this help

Examples:
  bash run_3dgr_multi_group_parallel.sh \
    --config-list "configs/jaw_6.yaml,configs/chest_6.yaml,configs/foot_6.yaml,configs/head_6.yaml" \
    --gpu-groups "0;1" \
    --output-path . \
    --wandb-project 3dgr

  bash run_3dgr_multi_group_parallel.sh \
    --config-file configs/strict_comparison/config_list.txt \
    --gpu-groups "0,1;2,3" \
    --parallel 2 \
    --wandb-run-prefix paper_ \
    -- --output_path ./outputs

  bash run_3dgr_multi_group_parallel.sh \
    --config-list "configs/jaw_6.yaml,configs/chest_6.yaml,configs/foot_6.yaml,configs/head_6.yaml" \
    --gpu-groups "0" \
    --group-count 4

Notes:
  1) Each logical group runs sequentially; logical groups run in parallel.
  2) If multiple logical groups share the same gpu id and --parallel is not set,
     default parallel will be reduced to unique gpu group count.
  3) Extra args after '--' are appended to each train command.
EOF
}

trim() {
  local s="$1"
  s="${s#${s%%[![:space:]]*}}"
  s="${s%${s##*[![:space:]]}}"
  printf '%s' "$s"
}

resolve_existing_file() {
  local path_like="$1"
  local p="$(trim "$path_like")"
  if [[ -z "$p" ]]; then
    return 1
  fi

  if [[ -f "$p" ]]; then
    printf '%s\n' "$p"
    return 0
  fi

  if [[ -f "$REPO_ROOT/$p" ]]; then
    printf '%s\n' "$REPO_ROOT/$p"
    return 0
  fi

  return 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config-list)
      CONFIG_LIST="$2"
      shift 2
      ;;
    --config-file)
      CONFIG_FILE="$2"
      shift 2
      ;;
    --config-glob)
      CONFIG_GLOBS+=("$2")
      shift 2
      ;;
    --gpu-groups)
      GPU_GROUPS="$2"
      shift 2
      ;;
    --parallel)
      PARALLEL="$2"
      PARALLEL_EXPLICIT=1
      shift 2
      ;;
    --group-count)
      GROUP_COUNT="$2"
      shift 2
      ;;
    --output-path)
      OUTPUT_PATH="$2"
      shift 2
      ;;
    --train-script)
      TRAIN_SCRIPT="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --wandb-project)
      WANDB_PROJECT="$2"
      shift 2
      ;;
    --wandb-entity)
      WANDB_ENTITY="$2"
      shift 2
      ;;
    --wandb-run-prefix)
      WANDB_RUN_PREFIX="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --fail-fast)
      FAIL_FAST=1
      shift
      ;;
    --disable-early-stop)
      DISABLE_EARLY_STOP=1
      shift
      ;;
    --keep-early-stop)
      DISABLE_EARLY_STOP=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$CONFIG_LIST" && -z "$CONFIG_FILE" && ${#CONFIG_GLOBS[@]} -eq 0 ]]; then
  echo "Error: provide at least one of --config-list / --config-file / --config-glob" >&2
  exit 1
fi

if ! resolved_train_script="$(resolve_existing_file "$TRAIN_SCRIPT")"; then
  echo "Error: train script not found: $TRAIN_SCRIPT" >&2
  exit 1
fi
TRAIN_SCRIPT="$resolved_train_script"

declare -a CONFIGS_RAW=()

if [[ -n "$CONFIG_LIST" ]]; then
  IFS=',' read -r -a list_items <<< "$CONFIG_LIST"
  for item in "${list_items[@]}"; do
    item="$(trim "$item")"
    [[ -z "$item" ]] && continue
    CONFIGS_RAW+=("$item")
  done
fi

if [[ -n "$CONFIG_FILE" ]]; then
  if ! resolved_config_file="$(resolve_existing_file "$CONFIG_FILE")"; then
    echo "Error: config file not found: $CONFIG_FILE" >&2
    exit 1
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    line="$(trim "$line")"
    [[ -z "$line" ]] && continue
    CONFIGS_RAW+=("$line")
  done < "$resolved_config_file"
fi

if [[ ${#CONFIG_GLOBS[@]} -gt 0 ]]; then
  for pattern in "${CONFIG_GLOBS[@]}"; do
    pattern="$(trim "$pattern")"
    [[ -z "$pattern" ]] && continue

    shopt -s nullglob
    matches=( $pattern )
    if [[ ${#matches[@]} -eq 0 ]]; then
      matches=( "$REPO_ROOT"/$pattern )
    fi
    shopt -u nullglob

    for m in "${matches[@]}"; do
      if [[ -f "$m" ]]; then
        CONFIGS_RAW+=("$m")
      fi
    done
  done
fi

declare -a CONFIGS=()
declare -A SEEN_CONFIG=()
for c in "${CONFIGS_RAW[@]}"; do
  if ! resolved_cfg="$(resolve_existing_file "$c")"; then
    echo "Error: config not found: $c" >&2
    exit 1
  fi
  if [[ -z "${SEEN_CONFIG[$resolved_cfg]+x}" ]]; then
    SEEN_CONFIG["$resolved_cfg"]=1
    CONFIGS+=("$resolved_cfg")
  fi
done

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
  echo "Error: no valid config found." >&2
  exit 1
fi

IFS=';' read -r -a GPU_GROUP_ARRAY <<< "$GPU_GROUPS"
declare -a GPU_GROUPS_FINAL=()
for g in "${GPU_GROUP_ARRAY[@]}"; do
  g="$(trim "$g")"
  [[ -z "$g" ]] && continue
  GPU_GROUPS_FINAL+=("$g")
done

if [[ ${#GPU_GROUPS_FINAL[@]} -eq 0 ]]; then
  echo "Error: --gpu-groups cannot be empty." >&2
  exit 1
fi

if ! [[ "$GROUP_COUNT" =~ ^[0-9]+$ ]]; then
  echo "Error: --group-count must be a non-negative integer." >&2
  exit 1
fi

if [[ "$GROUP_COUNT" -gt 0 ]]; then
  if [[ ${#GPU_GROUPS_FINAL[@]} -ne 1 ]]; then
    echo "Error: --group-count requires exactly one gpu group in --gpu-groups (e.g. --gpu-groups 0)." >&2
    exit 1
  fi

  single_group="${GPU_GROUPS_FINAL[0]}"
  GPU_GROUPS_FINAL=()
  for ((i=0; i<GROUP_COUNT; i++)); do
    GPU_GROUPS_FINAL+=("$single_group")
  done
fi

LOGICAL_GROUPS="${#GPU_GROUPS_FINAL[@]}"

declare -A UNIQUE_GPU_GROUPS=()
for g in "${GPU_GROUPS_FINAL[@]}"; do
  UNIQUE_GPU_GROUPS["$g"]=1
done
UNIQUE_GPU_GROUP_COUNT="${#UNIQUE_GPU_GROUPS[@]}"

if [[ "$PARALLEL" -eq 0 ]]; then
  PARALLEL="$UNIQUE_GPU_GROUP_COUNT"
fi

if ! [[ "$PARALLEL" =~ ^[0-9]+$ ]] || [[ "$PARALLEL" -lt 1 ]]; then
  echo "Error: --parallel must be a positive integer." >&2
  exit 1
fi

if [[ "$PARALLEL" -gt "$LOGICAL_GROUPS" ]]; then
  PARALLEL="$LOGICAL_GROUPS"
fi

if [[ "$PARALLEL_EXPLICIT" -eq 0 && "$UNIQUE_GPU_GROUP_COUNT" -lt "$LOGICAL_GROUPS" ]]; then
  echo "[3DGR-Parallel] Detected shared GPU across logical groups; default parallel=$PARALLEL (unique gpu groups)."
fi

if [[ "$PARALLEL_EXPLICIT" -eq 1 && "$UNIQUE_GPU_GROUP_COUNT" -lt "$PARALLEL" ]]; then
  echo "[3DGR-Parallel][Warn] parallel=$PARALLEL exceeds unique gpu groups=$UNIQUE_GPU_GROUP_COUNT; this may oversubscribe GPUs." >&2
fi

RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="$REPO_ROOT/outputs/parallel_runs/3dgr_${RUN_TS}"
mkdir -p "$LOG_ROOT"
PATCHED_CFG_DIR="$LOG_ROOT/patched_configs"
mkdir -p "$PATCHED_CFG_DIR"

FAILED_JOBS_FILE="$LOG_ROOT/failed_jobs.tsv"
: > "$FAILED_JOBS_FILE"

echo "[3DGR-Parallel] train_script=$TRAIN_SCRIPT"
echo "[3DGR-Parallel] configs=${#CONFIGS[@]} logical_groups=$LOGICAL_GROUPS unique_gpu_groups=$UNIQUE_GPU_GROUP_COUNT parallel=$PARALLEL"
echo "[3DGR-Parallel] output_path=$OUTPUT_PATH log_root=$LOG_ROOT"
echo "[3DGR-Parallel] disable_early_stop=$DISABLE_EARLY_STOP"

cleanup_running_jobs() {
  local pids
  pids="$(jobs -pr || true)"
  if [[ -z "$pids" ]]; then
    return 0
  fi

  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    kill "$pid" 2>/dev/null || true
  done <<< "$pids"

  wait || true
}

handle_interrupt() {
  echo "[3DGR-Parallel] received interrupt, stopping all running experiments..." >&2
  cleanup_running_jobs
  exit 130
}

trap handle_interrupt INT TERM

run_one_job() {
  local cfg="$1"
  local gpu_group="$2"
  local cfg_idx="$3"
  local worker_idx="$4"
  local cfg_to_use="$cfg"

  local cfg_name
  cfg_name="$(basename "$cfg")"
  cfg_name="${cfg_name%.*}"
  local run_name
  run_name="${WANDB_RUN_PREFIX}${cfg_name}_g${worker_idx}_i${cfg_idx}_${RUN_TS}"

  local log_file="$LOG_ROOT/job_${cfg_idx}_${cfg_name}_g${worker_idx}.log"

  if [[ "$DISABLE_EARLY_STOP" -eq 1 ]]; then
    local patched_cfg="$PATCHED_CFG_DIR/${cfg_name}_idx${cfg_idx}_g${worker_idx}.yaml"
    "$PYTHON_BIN" - "$cfg" "$patched_cfg" <<'PY'
import sys
import yaml

src, dst = sys.argv[1], sys.argv[2]
with open(src, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

if not isinstance(cfg, dict):
    raise ValueError(f"Config root must be a mapping: {src}")

cfg["early_stop_patience"] = 0

cc = cfg.get("convergence_control")
if isinstance(cc, dict):
    cc["patience"] = 0

train_cfg = cfg.get("train")
if isinstance(train_cfg, dict):
    train_cfg["early_stop_patience"] = 0

with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)
PY
    cfg_to_use="$patched_cfg"
  fi

  local -a cmd=(
    "$PYTHON_BIN" "$TRAIN_SCRIPT"
    --config "$cfg_to_use"
    --output_path "$OUTPUT_PATH"
    --gpu_ids "$gpu_group"
    --wandb_project "$WANDB_PROJECT"
    --wandb_entity "$WANDB_ENTITY"
    --wandb_run_name "$run_name"
  )

  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    cmd+=("${EXTRA_ARGS[@]}")
  fi

  echo "[3DGR-Parallel][worker-$worker_idx] cfg_idx=$cfg_idx gpu_group=$gpu_group config=$cfg"
  if [[ "$DISABLE_EARLY_STOP" -eq 1 ]]; then
    echo "[3DGR-Parallel][worker-$worker_idx] early-stop disabled via patched config=$cfg_to_use"
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DryRun] ${cmd[*]}"
    return 0
  fi

  set +e
  "${cmd[@]}" 2>&1 | tee "$log_file"
  local rc=${PIPESTATUS[0]}
  set -e

  if [[ "$rc" -ne 0 ]]; then
    printf '%s\t%s\t%s\t%s\n' "$cfg_idx" "$gpu_group" "$cfg" "$log_file" >> "$FAILED_JOBS_FILE"
    echo "[3DGR-Parallel][worker-$worker_idx] FAILED rc=$rc cfg_idx=$cfg_idx"
    return "$rc"
  fi

  echo "[3DGR-Parallel][worker-$worker_idx] DONE cfg_idx=$cfg_idx"
  return 0
}

worker_loop() {
  local worker_idx="$1"
  local gpu_group="$2"
  local total_groups="$3"
  local worker_failed=0

  local idx
  for idx in "${!CONFIGS[@]}"; do
    if (( idx % total_groups != worker_idx )); then
      continue
    fi

    if ! run_one_job "${CONFIGS[$idx]}" "$gpu_group" "$idx" "$worker_idx"; then
      worker_failed=1
      if [[ "$FAIL_FAST" -eq 1 ]]; then
        break
      fi
    fi
  done

  return "$worker_failed"
}

running=0
overall_failed=0

for ((w=0; w<LOGICAL_GROUPS; w++)); do
  gpu_group="${GPU_GROUPS_FINAL[$w]}"
  (
    worker_loop "$w" "$gpu_group" "$LOGICAL_GROUPS"
  ) &
  pid="$!"
  echo "[3DGR-Parallel] worker-$w started on gpu_group=$gpu_group pid=$pid"

  running=$((running + 1))
  if [[ "$running" -ge "$PARALLEL" ]]; then
    if ! wait -n; then
      overall_failed=1
    fi
    running=$((running - 1))
  fi
done

while [[ "$running" -gt 0 ]]; do
  if ! wait -n; then
    overall_failed=1
  fi
  running=$((running - 1))
done

if [[ -s "$FAILED_JOBS_FILE" ]]; then
  overall_failed=1
fi

if [[ "$overall_failed" -ne 0 ]]; then
  echo "[3DGR-Parallel] completed with failures. failed_jobs=$FAILED_JOBS_FILE" >&2
  exit 1
fi

echo "[3DGR-Parallel] all jobs completed successfully. logs=$LOG_ROOT"
