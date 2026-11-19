#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#
# One model of the size and release-date trend series, served locally with
# vLLM and scored on the benchmark. What the model is and how to serve it --
# GPUs, node type, context, chat-template switches, port, where the weights
# are -- comes from cluster/trend_models.yaml through cluster/trend_config.py.
#
# Submit through cluster/submit_trend.sh (or cluster/trend_pipeline.sh, which
# calls it), not sbatch directly: the GPU count, node type, memory and time
# limit differ per model and #SBATCH lines cannot read the registry, and the
# job name trend_<name_safe> it sets is what this script cancels by.
#   cluster/submit_trend.sh qwen35_9b            # full benchmark, 5000 per task
#   cluster/submit_trend.sh yi_34b --limit 100   # 100 per task
#
# The same flow as vllm_eval_qwen38.slurm. A probe of 20 questions per task runs
# first and is checked by scripts/verify_run.py; only if every hard check
# passes does the full run start, so a broken setup costs minutes of GPU time
# rather than hours. The full run is checked the same way at the end.
#
# Decoding is plain greedy: temperature 0 from the runner, and vLLM started with
# --generation-config vllm (in VLLM_ARGS) so that no model's
# generation_config.json adds a repetition penalty of its own -- the decoding
# the already-run Qwen3.8-27B and Qwen3-235B had in effect.
#
# Each model has a fixed port, because the endpoint is part of the cache key: a
# job that hits the time limit is resubmitted (submit_trend.sh --chain) and the
# next one resumes from the cache only if it uses the same URL.
#
# Any failure of the setup -- no GPUs, no weights, a server that dies or never
# comes up, a smoke request or a probe that fails -- stops the job with its
# reason, records it in logs/trend_<name>.failed (the pipeline then leaves the
# model alone until the file is removed), and cancels the resubmissions queued
# behind it, which would only fail the same way. So does a finished run.
set -e
cd ~/chembench
MODEL_NAME=${1:?usage: vllm_eval_trend.slurm <name_safe> [limit]}
LIMIT=${2:-5000}
PROBE=20
mkdir -p logs

# Only ever this model's own queued resubmissions, by explicit job ID. The
# account is shared, so a job not named the way submit_trend.sh names it
# cancels nothing at all.
cancel_chain() {
  local expected="trend_${MODEL_NAME}" ids
  if [[ "${SLURM_JOB_NAME:-}" != trend_* || "${SLURM_JOB_NAME:-}" != "$expected" ]]; then
    echo "The job is named '${SLURM_JOB_NAME:-}', not $expected — leaving the queue alone"
    return 0
  fi
  ids=$(squeue -u "$USER" --name="$SLURM_JOB_NAME" --states=PENDING -h -o %i 2>/dev/null) || ids=
  if [ -n "$ids" ]; then
    echo "Cancelling the pending jobs of chain $SLURM_JOB_NAME: $(echo $ids)"
    # shellcheck disable=SC2086
    scancel $ids || true
  fi
}

fail() {  # $1 = the reason
  echo "STOPPED ($MODEL_NAME): $1"
  echo "$(date '+%F %T') job ${SLURM_JOB_ID:-?}: $1" >> "logs/trend_${MODEL_NAME}.failed"
  cancel_chain
  exit 1
}

# The workspace comes from MODEL_ROOT, which submit_trend.sh exports, or ws_find.
CONFIG=$(~/bench312/bin/python cluster/trend_config.py env "$MODEL_NAME") \
    || fail "could not read the registry or find the weights location (MODEL_ROOT) — the reason is in logs/${SLURM_JOB_NAME:-?}_${SLURM_JOB_ID:-?}.err"
eval "$CONFIG"
# Its own script used another port, so this one would not find its cache.
[ "$RUN" = "true" ] || fail "run: false in the registry — it runs with its own script $SCRIPT"
# A model kept for its tool runs only (fine-tune pairs) has no single-call run.
if [ "$SINGLE_CALL" != "true" ]; then
  echo "$MODEL_NAME: single_call: false — tool runs only (cluster/submit_tools.sh)"
  cancel_chain
  exit 0
fi

# A resubmission queued behind a job that finished the run has nothing to do;
# stopping here saves loading up to 250 GB of weights to answer from the cache.
if ~/bench312/bin/python cluster/trend_config.py done "$MODEL_NAME" "$LIMIT"; then
  echo "The $MODEL_NAME ${LIMIT}ppt run is already complete and verified — exiting"
  cancel_chain
  exit 0
fi

IFS=, read -ra VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-}"
[ "${#VISIBLE[@]}" -ge "$SINGLE_GPUS" ] \
    || fail "GPUs allocated: ${#VISIBLE[@]}, needed: $SINGLE_GPUS — submit through cluster/submit_trend.sh"
# The marker is written only after a download finished; config.json alone
# can sit beside half the weights. Weights that were on disk before the
# workspace (external_weights) are checked shard by shard instead.
~/bench312/bin/python cluster/trend_config.py ready "$MODEL_NAME" \
    || fail "no fully downloaded weights in $MODEL_DIR (cluster/download_trend_models.sh $MODEL_NAME)"

# ninja lives in the venv; vLLM's JIT kernels look it up on PATH.
export PATH=~/vllm_env/bin:$PATH
VLLM_LOG=logs/vllm_${MODEL_NAME}_${SLURM_JOB_ID}.log
echo "$LABEL ($HF_ID): port $PORT, GPUs $SINGLE_GPUS, concurrency $CONCURRENCY, timeout $TIMEOUT s"
echo "vLLM: ${VLLM_ARGS[*]}"

~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port $PORT "${VLLM_ARGS[@]}" \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# Up to 75 minutes for the largest weights (trend_config.load_wait_steps), but no
# longer than the server lives: one that died -- an architecture this vLLM does
# not know, a tensor-parallel size the heads do not divide -- never answers.
READY=
for i in $(seq 1 $LOAD_WAIT_STEPS); do
  if curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    tail -n 30 "$VLLM_LOG"
    fail "vLLM exited at startup — see $VLLM_LOG"
  fi
  sleep 10
done
[ -n "$READY" ] || fail "vLLM did not come up within $((LOAD_WAIT_STEPS / 6)) min — see $VLLM_LOG"
echo "vLLM ready on port $PORT"

# One real chat request before anything is scored. A server can come up and
# still fail every request -- gpt-oss did, when its tokenizer could not be
# fetched -- and the runner would then spend hours on timeouts and retries.
# The || keeps set -e from ending the job in silence when curl itself fails.
SMOKE=$(curl -sS --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 256,
         \"messages\": [{\"role\": \"user\", \"content\": \"Reply with JSON only: {\\\"answer\\\": \\\"A\\\"}\"}]}" 2>&1) \
    || fail "smoke request failed (curl, code $?): ${SMOKE:0:300}"
echo "Smoke request: ${SMOKE:0:300}"
echo "$SMOKE" | grep -q '"choices"' || fail "the model does not answer the request: ${SMOKE:0:300}"

# A reasoning model (fine-tune pairs) must come back with its thinking apart
# from the content, and the content valid JSON: otherwise the JSON format either
# forbids the thinking or swallows it, and every answer would be wrong for that.
if [ -n "$REASONING_PARSER" ]; then
  ~/bench312/bin/python cluster/trend_config.py reasoning-smoke "$MODEL_NAME" "$PORT" \
      || fail "reasoning parser $REASONING_PARSER does not separate the reasoning from the answer — see above"
fi

# A context-capped model (conf/model max_context) needs the server to count
# every prompt; the runner has no estimate to fall back on, so check it now.
if [ -n "$MAX_CONTEXT" ]; then
  TOKENS=$(curl -sS --max-time 60 "http://127.0.0.1:$PORT/tokenize" \
      -H "Content-Type: application/json" \
      -d "{\"model\": \"$SERVED_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"ping\"}]}" 2>&1) \
      || fail "/tokenize did not answer (curl, code $?): ${TOKENS:0:300}"
  echo "$TOKENS" | grep -q '"count"' || fail "/tokenize does not count tokens: ${TOKENS:0:300}"
  echo "/tokenize works: ${TOKENS:0:120}"
fi

export OPENROUTER_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENROUTER_API_KEY=local
export CHEMBENCH_KEEP_PROXY=1

run_all() {  # $1 = questions per task
  for b in tautomers chirality charges; do
    cd ~/chembench/Branches/$b/benchmark
    # MAX_TOKENS: a reasoning model's answer budget (fine-tune pairs); empty,
    # and so absent from the command, for every other model.
    ~/bench312/bin/python run_benchmark.py model=$MODEL_NAME limit_per_task=$1 \
        concurrency=$CONCURRENCY timeout=$TIMEOUT ${MAX_TOKENS:+max_tokens=$MAX_TOKENS} \
        output=results/${MODEL_NAME}_$1ppt.json || echo "$b: exited with an error"
  done
  cd ~/chembench
}

verify() {  # $1 = questions per task
  ~/bench312/bin/python scripts/verify_run.py $MODEL_NAME $1ppt --reference 100ppt --show 2 \
      ${MAX_TOKENS:+--max-tokens $MAX_TOKENS} ${ROLE:+$( [ "$ROLE" = ft ] && echo --empty-warn-only )} \
      | tee logs/verify_${MODEL_NAME}_$1ppt_${SLURM_JOB_ID}.txt
  # The checker's verdict, not tee's: without this a failed probe let the
  # full run start anyway.
  return ${PIPESTATUS[0]}
}

echo "=== Probe: $PROBE questions per task ==="
run_all $PROBE
verify $PROBE || fail "the probe failed verification — see logs/verify_${MODEL_NAME}_${PROBE}ppt_${SLURM_JOB_ID}.txt"

echo "=== Full run: $LIMIT questions per task ==="
run_all $LIMIT
if verify $LIMIT; then
  echo "done"
  cancel_chain
else
  # Usually unanswered questions (API errors), which the next job in the chain
  # asks again from the cache; the chain is left in place for that.
  echo "The full run failed verification — see logs/verify_${MODEL_NAME}_${LIMIT}ppt_${SLURM_JOB_ID}.txt"
fi
