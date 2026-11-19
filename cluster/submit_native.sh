#!/bin/bash
# Submit the native-answer-format run of ether0 or ChemDFM-R-14B
# (scripts/native_format.py, cluster/vllm_eval_native.slurm) with the resources
# of its cluster/trend_models.yaml entry: one GPU, rocky or gpu-ef-quick,
# type_e|type_f|type_h, 3-hour pieces.
#
#   cluster/submit_native.sh chemdfm_r_14b --limit 3         # smoke test
#   cluster/submit_native.sh ether0 --limit 100 --chain 1    # + 1 resubmission
#   cluster/submit_native.sh ether0 --dry                    # print the sbatch lines
#
# Jobs are named native_<model> with --dependency=singleton, so two pieces of
# one model never run at once; each resubmission (afterany) resumes from the
# cache. Nothing here cancels a job.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/bench312/bin/python
[ -x "$PY" ] || PY=python3

NAME=
LIMIT=100
RESUBMIT=0
DRY=
while [ $# -gt 0 ]; do
  case $1 in
    --limit|--chain)
      [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "$1 needs a number, got '${2:-}'"; exit 1; }
      if [ "$1" = --limit ]; then LIMIT=$2; else RESUBMIT=$2; fi
      shift 2 ;;
    --dry) DRY=1; shift ;;
    -*) echo "unknown option $1"; exit 1 ;;
    *) NAME=$1; shift ;;
  esac
done
[ -n "$NAME" ] || { echo "usage: cluster/submit_native.sh <ether0|chemdfm_r_14b> [--limit N] [--chain K] [--dry]"; exit 1; }
if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find chembench_models 2>/dev/null) || MODEL_ROOT=
  [ -n "$MODEL_ROOT" ] || { echo "no workspace chembench_models (or set MODEL_ROOT)"; exit 1; }
fi
export MODEL_ROOT
mkdir -p logs

# The registry's serving fields (its CHAIN is the trend run's, not used here).
CONFIG=$($PY cluster/trend_config.py env "$($PY scripts/native_format.py env "$NAME" | sed -n 's/^REGISTRY_NAME=//p')")
eval "$CONFIG"
ARGS=(--job-name="native_${NAME}" --partition="$PARTITION" --gres="gpu:1"
      --constraint="$CONSTRAINT" --time="$TIME" --cpus-per-task="$CPUS" --export=ALL
      --output="logs/%x_%j.out" --error="logs/%x_%j.err")
JOB=(cluster/vllm_eval_native.slurm "$NAME" "$LIMIT")
if [ -n "$DRY" ]; then
  printf '%q ' MODEL_ROOT="$MODEL_ROOT" sbatch --dependency=singleton "${ARGS[@]}" "${JOB[@]}"
  echo "  # + $RESUBMIT resubmissions"
  exit 0
fi
J=$(sbatch --parsable --dependency=singleton "${ARGS[@]}" "${JOB[@]}")
J=${J%%;*}
IDS=$J
for i in $(seq 1 "$RESUBMIT"); do
  J=$(sbatch --parsable --dependency="afterany:$J,singleton" "${ARGS[@]}" "${JOB[@]}")
  J=${J%%;*}
  IDS="$IDS $J"
done
echo "$NAME native ${LIMIT}ppt: jobs $IDS (1 GPU, $CONSTRAINT, $TIME each)"
