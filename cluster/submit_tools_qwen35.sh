#!/bin/bash
# Submit the tool-use experiment (cluster/vllm_tools_qwen35.slurm) for Qwen3.5
# models, with the GPUs, node type and time limit cluster/trend_models.yaml
# gives each one. #SBATCH lines cannot read the registry, so they are passed here.
#
#   cluster/submit_tools_qwen35.sh qwen35_9b qwen35_27b   # 100 per task, three conditions
#   cluster/submit_tools_qwen35.sh --all                  # the seven Qwen3.5 models
#   cluster/submit_tools_qwen35.sh qwen35_122b_a10b --chain 1 --time 08:00:00
#   cluster/submit_tools_qwen35.sh --all --dry            # print the sbatch lines only
#
# Every job of a model is named tools_<name_safe> and submitted with
# --dependency=singleton, so two never run at once (they would share the
# model's fixed port and cache). --chain N queues N more of them; each starts
# when the one before has ended and resumes from the cache, and one that finds
# all three runs complete exits before loading the weights.
# ALLOW_MISSING (see cluster/setup_tool_envs.sh) and MODEL_ROOT (the weights'
# workspace, default `ws_find chembench_models`) are passed on to the jobs.
# Run cluster/setup_tool_envs.sh once beforehand.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/bench312/bin/python
[ -x "$PY" ] || PY=python3

LIMIT=100
RESUBMIT=0
TIME_OVERRIDE=
DRY=
NAMES=()
value() {  # $1 = option, $2 = its value (missing if it is the next option)
  if [ -z "$2" ] || [[ $2 == -* ]]; then
    echo "Option $1 needs a value"
    exit 1
  fi
}
while [ $# -gt 0 ]; do
  case $1 in
    --limit) value "$1" "$2"; LIMIT=$2; shift 2 ;;
    --chain) value "$1" "$2"; RESUBMIT=$2; shift 2 ;;
    --time) value "$1" "$2"; TIME_OVERRIDE=$2; shift 2 ;;
    --dry) DRY=1; shift ;;
    --all) mapfile -t NAMES < <($PY scripts/tool_harness.py port | cut -d' ' -f1); shift ;;
    -*) echo "Unknown option $1"; exit 1 ;;
    *) NAMES+=("$1"); shift ;;
  esac
done
[[ $LIMIT =~ ^[0-9]+$ ]] || { echo "--limit: needs a number, not '$LIMIT'"; exit 1; }
[[ $RESUBMIT =~ ^[0-9]+$ ]] || { echo "--chain: needs a number, not '$RESUBMIT'"; exit 1; }
[ ${#NAMES[@]} -gt 0 ] || { echo "Name the models (qwen35_*) or pass --all"; exit 1; }
mkdir -p logs
# Exported only when given: an empty value would override the job script's
# default list (libXext/libXrender, which the GPU nodes lack) and fail the probe.
[ -n "${ALLOW_MISSING:-}" ] && export ALLOW_MISSING
# The weights live in the hpc-workspace chembench_models (as for submit_trend.sh);
# the job reads MODEL_ROOT through cluster/trend_config.py.
if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find chembench_models 2>/dev/null) || MODEL_ROOT=
  [ -n "$MODEL_ROOT" ] || { echo "No workspace: ws_allocate chembench_models 30 (or set MODEL_ROOT)"; exit 1; }
fi
export MODEL_ROOT

for name in "${NAMES[@]}"; do
  $PY scripts/tool_harness.py port "$name" >/dev/null || exit 1
  CONFIG=$($PY cluster/trend_config.py env "$name") || exit 1
  eval "$CONFIG"
  # 16 CPUs whatever the registry says: the run_python jails run on them.
  ARGS=(--job-name="tools_${name}" --dependency=singleton --partition="$PARTITION"
        --gres="gpu:$GPUS" --constraint="$CONSTRAINT" --time="${TIME_OVERRIDE:-$TIME}"
        --cpus-per-task=16 --export=ALL --output="logs/%x_%j.out" --error="logs/%x_%j.err")
  # Host memory as the registry gives it (the jails' few hundred MB fit in it);
  # TOOLS_MEM overrides.
  # Only on request: cHARISMa does not schedule memory and rejects any --mem.
  MEMORY=${TOOLS_MEM:-}
  [ -n "$MEMORY" ] && ARGS+=(--mem="$MEMORY")
  JOB=(cluster/vllm_tools_qwen35.slurm "$name" "$LIMIT")
  if [ -n "$DRY" ]; then
    echo "sbatch ${ARGS[*]} ${JOB[*]}   # x$((RESUBMIT + 1))"
    continue
  fi
  IDS=
  for i in $(seq 0 "$RESUBMIT"); do
    J=$(sbatch --parsable "${ARGS[@]}" "${JOB[@]}")
    IDS="$IDS ${J%%;*}"
  done
  echo "$name: jobs$IDS ($GPUS GPU, $CONSTRAINT, ${TIME_OVERRIDE:-$TIME})"
done
