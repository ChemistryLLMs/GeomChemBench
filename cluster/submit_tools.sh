#!/bin/bash
# Submit the tool-use runs (cluster/vllm_tools.slurm) of models of the fine-tune
# pairs, with the GPUs, node type, partition and time limit the registry gives
# each. The Qwen3.5 tool runs keep cluster/submit_tools_qwen35.sh.
#
#   cluster/submit_tools.sh qwen25_14b chemdfm_v2_14b   # 100 per task, three conditions
#   cluster/submit_tools.sh --all                        # every model with a tool_port
#   cluster/submit_tools.sh ether0 --chain 1 --dry       # print the sbatch lines only
#
# Every job of a model is named tools_<name_safe> and submitted with
# --dependency=singleton, so two never run at once (they would share the
# model's tool port and cache); --chain N queues N more, each resuming from the
# cache (default: the registry's chain). One that finds the runs complete exits
# before loading the weights. --mem only where TOOLS_MEM asks: cHARISMa does
# not schedule memory and rejects any --mem. MODEL_ROOT (default: ws_find
# chembench_models) and ALLOW_MISSING are passed on to the jobs.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/bench312/bin/python
[ -x "$PY" ] || PY=python3

LIMIT=100
RESUBMIT=
DRY=
ALL=
NAMES=()
while [ $# -gt 0 ]; do
  case $1 in
    --chain|--limit)
      [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "$1 needs a number, got '${2:-}'"; exit 1; }
      if [ "$1" = --chain ]; then RESUBMIT=$2; else LIMIT=$2; fi
      shift 2 ;;
    --dry) DRY=1; shift ;;
    --all) ALL=1; shift ;;
    -*) echo "Unknown option $1"; exit 1 ;;
    *) NAMES+=("$1"); shift ;;
  esac
done
if [ -n "$ALL" ]; then
  for name in $($PY cluster/trend_config.py list --run); do
    case $name in qwen35_*) continue ;; esac  # their own script
    $PY cluster/trend_config.py tools-env "$name" >/dev/null 2>&1 && NAMES+=("$name")
  done
fi
[ ${#NAMES[@]} -gt 0 ] || { echo "Name the models (with tool_port in cluster/trend_models.yaml) or pass --all"; exit 1; }
if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find chembench_models 2>/dev/null) || MODEL_ROOT=
  [ -n "$MODEL_ROOT" ] || { echo "No workspace: ws_allocate chembench_models 30 (or set MODEL_ROOT)"; exit 1; }
fi
export MODEL_ROOT
[ -n "${ALLOW_MISSING:-}" ] && export ALLOW_MISSING
mkdir -p logs

for name in "${NAMES[@]}"; do
  case $name in qwen35_*) echo "$name: Qwen3.5 runs go through cluster/submit_tools_qwen35.sh"; exit 1 ;; esac
  CONFIG=$($PY cluster/trend_config.py env "$name") || exit 1
  eval "$CONFIG"
  $PY cluster/trend_config.py tools-env "$name" >/dev/null || exit 1
  N=${RESUBMIT:-$CHAIN}
  ARGS=(--job-name="tools_${name}" --partition="$PARTITION"
        --gres="gpu:$GPUS" --constraint="$CONSTRAINT" --time="$TIME"
        --cpus-per-task=16 --export=ALL --output="logs/%x_%j.out" --error="logs/%x_%j.err")
  [ -n "${TOOLS_MEM:-}" ] && ARGS+=(--mem="$TOOLS_MEM")
  JOB=(cluster/vllm_tools.slurm "$name" "$LIMIT")
  if [ -n "$DRY" ]; then
    printf '%q ' MODEL_ROOT="$MODEL_ROOT" sbatch --dependency=singleton "${ARGS[@]}" "${JOB[@]}"
    echo "  # + $N resubmissions"
    continue
  fi
  J=$(sbatch --parsable --dependency=singleton "${ARGS[@]}" "${JOB[@]}")
  J=${J%%;*}
  IDS=$J
  for i in $(seq 1 "$N"); do
    J=$(sbatch --parsable --dependency="afterany:$J,singleton" "${ARGS[@]}" "${JOB[@]}")
    J=${J%%;*}
    IDS="$IDS $J"
  done
  echo "$name: jobs $IDS ($GPUS GPU, $CONSTRAINT, $TIME each)"
done
