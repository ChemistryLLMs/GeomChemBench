#!/bin/bash
# Submit trend-series models (cluster/trend_models.yaml) with the resources each
# one needs. #SBATCH lines cannot read the registry, so the GPU count, node type,
# memory, time limit and job name are passed to sbatch here.
#
#   cluster/submit_trend.sh qwen35_9b qwen35_27b      # full benchmark, the registry's chain
#   cluster/submit_trend.sh yi_34b --chain 2          # two resubmissions instead
#   cluster/submit_trend.sh qwen35_0_8b --limit 100   # 100 questions per task
#   cluster/submit_trend.sh --all                     # every entry with run: true
#   cluster/submit_trend.sh --all --dry               # print the sbatch lines only
#
# Every job of a model is named trend_<name_safe> and carries
# --dependency=singleton, so two jobs of one model never run at once (they
# would also share its port). The time limits are long enough that one job
# normally finishes the run; the N resubmissions queued behind it
# (--dependency=afterany) are the fallback for a job that ends early -- time
# limit, node failure -- and each resumes from the cache the last one left. A
# job that finds the run complete, or whose setup fails, cancels the rest.
#
# The weights are read from the workspace in MODEL_ROOT (default: ws_find
# chembench_models), exported to the jobs.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/bench312/bin/python
[ -x "$PY" ] || PY=python3

LIMIT=5000
CHAIN_OVERRIDE=
DRY=
ALL=
NAMES=()
while [ $# -gt 0 ]; do
  case $1 in
    --chain|--limit)
      [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "$1 needs a number, got '${2:-}'"; exit 1; }
      if [ "$1" = --chain ]; then CHAIN_OVERRIDE=$2; else LIMIT=$2; fi
      shift 2 ;;
    --dry) DRY=1; shift ;;
    --all) ALL=1; shift ;;
    -*) echo "Unknown option $1"; exit 1 ;;
    *) NAMES+=("$1"); shift ;;
  esac
done
if [ -n "$ALL" ]; then
  LIST=$($PY cluster/trend_config.py list --run) || exit 1
  mapfile -t NAMES <<< "$LIST"
fi
[ ${#NAMES[@]} -gt 0 ] || { echo "Name the models (name_safe from cluster/trend_models.yaml) or pass --all"; exit 1; }
if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find chembench_models 2>/dev/null) || MODEL_ROOT=
  [ -n "$MODEL_ROOT" ] || { echo "No workspace: ws_allocate chembench_models 30 (or set MODEL_ROOT)"; exit 1; }
fi
export MODEL_ROOT
mkdir -p logs

for name in "${NAMES[@]}"; do
  CONFIG=$($PY cluster/trend_config.py env "$name") || exit 1
  eval "$CONFIG"
  if [ "$RUN" != "true" ]; then
    echo "$name: run: false — this model has its own script ($SCRIPT), skipping"
    continue
  fi
  if [ "$SINGLE_CALL" != "true" ]; then
    echo "$name: tool runs only (cluster/submit_tools.sh), skipping"
    continue
  fi
  N=${CHAIN_OVERRIDE:-$CHAIN}
  ARGS=(--job-name="$JOB_NAME" --partition="$PARTITION"
        --gres="gpu:$SINGLE_GPUS" --constraint="$CONSTRAINT" --time="$TIME"
        --cpus-per-task="$CPUS" --export=ALL
        --output="logs/%x_%j.out" --error="logs/%x_%j.err")
  # cHARISMa does not schedule memory (CR_CORE, nodes report RealMemory=1), so
  # any --mem is rejected as unsatisfiable; pass it only where TREND_MEM asks.
  [ -n "${TREND_MEM:-}" ] && ARGS+=(--mem="$TREND_MEM")
  JOB=(cluster/vllm_eval_trend.slurm "$name" "$LIMIT")
  if [ -n "$DRY" ]; then
    # Quoted, so the line can be pasted: the constraint holds '|'.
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
  echo "$name: jobs $IDS ($SINGLE_GPUS GPU, $CONSTRAINT, $TIME each)"
done
