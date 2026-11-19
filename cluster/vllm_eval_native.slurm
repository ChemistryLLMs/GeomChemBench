#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#
# ether0 or ChemDFM-R-14B in its own answer format (scripts/native_format.py):
# served with the weights of its cluster/trend_models.yaml entry, no reasoning
# parser, no --generation-config vllm, a 16k context, and asked the first
# <limit> questions of every task without JSON mode. Separate from the trend
# jobs in every way: its own job name (native_<model>), its own port (19040 or
# 19041), its own result files (<model>_native_<limit>ppt.json/.jsonl), and it
# never cancels or changes any job.
#
# Submit with cluster/submit_native.sh, from the checkout it should run in:
#   cluster/submit_native.sh chemdfm_r_14b --limit 3      # smoke test, 3 per task
#   cluster/submit_native.sh ether0 --limit 100 --chain 1
# A job that finds every answer cached only writes the result files and exits,
# so a resubmission queued behind a finished run costs seconds.
#
# Stopping a queued run without touching the queue: create
# logs/native_<model>.hold (its text is the reason); every job of the model
# then exits at once until the file is removed. A full run (limit >= 20) first
# answers the 3-per-task smoke questions (cached if the smoke job ran) and goes
# on only if at least half of them are readable; otherwise it writes the hold
# file itself.
set -e
cd "${SLURM_SUBMIT_DIR:?run through sbatch}"
NAME=${1:?usage: vllm_eval_native.slurm <model> [limit]}
LIMIT=${2:-100}
PY=~/bench312/bin/python
mkdir -p logs

HOLD=logs/native_${NAME}.hold
if [ -f "$HOLD" ]; then
  echo "$NAME: on hold ($HOLD): $(cat "$HOLD")"
  exit 0
fi
eval "$($PY scripts/native_format.py env "$NAME")"
if $PY scripts/native_format.py done "$NAME" --limit "$LIMIT"; then
  echo "$NAME: every answer of the ${LIMIT}ppt native run is cached; writing the result files"
  $PY scripts/native_format.py rescore "$NAME" --limit "$LIMIT"
  exit 0
fi
$PY cluster/trend_config.py ready "$REGISTRY_NAME" \
    || { echo "no complete weights in $MODEL_DIR (cluster/download_trend_models.sh $REGISTRY_NAME)"; exit 1; }

export PATH=~/vllm_env/bin:$PATH
VLLM_LOG=logs/vllm_native_${NAME}_${SLURM_JOB_ID}.log
echo "$LABEL native: $MODEL_DIR on port $PORT, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
echo "vLLM: ${VLLM_ARGS[*]}"
~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port "$PORT" "${VLLM_ARGS[@]}" \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

READY=
for i in $(seq 1 "$LOAD_WAIT_STEPS"); do
  if curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    tail -n 30 "$VLLM_LOG"
    echo "vLLM exited during start-up, see $VLLM_LOG"
    exit 1
  fi
  sleep 10
done
[ -n "$READY" ] || { echo "vLLM did not come up, see $VLLM_LOG"; exit 1; }
echo "vLLM ready on port $PORT after $((i * 10)) s"

# One real question first: the raw text and how it parses go to the log.
$PY scripts/native_format.py smoke "$NAME" --port "$PORT" || { echo "smoke request failed"; exit 1; }

if [ "$LIMIT" -ge 20 ]; then
  $PY scripts/native_format.py run "$NAME" --limit 3 --port "$PORT" --concurrency "$CONCURRENCY" > "logs/native_${NAME}_gate_${SLURM_JOB_ID}.txt" 2>&1 || true
  if ! $PY scripts/native_format.py gate "$NAME" --limit 3; then
    echo "$(date '+%F %T') job $SLURM_JOB_ID: fewer than half of the smoke answers readable" > "$HOLD"
    echo "$NAME: smoke answers mostly unreadable, stopping; see $HOLD"
    exit 1
  fi
fi
$PY scripts/native_format.py run "$NAME" --limit "$LIMIT" --port "$PORT" --concurrency "$CONCURRENCY"
$PY scripts/native_format.py done "$NAME" --limit "$LIMIT" && echo "done" \
    || echo "some questions have no answer yet (API errors); a resubmission asks them again"
