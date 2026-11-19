#!/bin/bash
#SBATCH --job-name=chembench_qwen235
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --constraint=type_e|type_h
#SBATCH --time=03:00:00
#SBATCH --partition=rocky,gpu-ef-quick
#
# Qwen3-235B-A22B-Instruct-2507 served locally with vLLM and scored on the benchmark.
# The same model version as the OpenRouter run (qwen/qwen3-235b-a22b-2507), in
# FP8 (~235 GB): four GPUs of one node, A100 (type_e) or H200 (type_h); the H100
# nodes have only two. The Instruct-2507 model has no thinking mode, so the
# conditions are the API run's: default answer budget, no reasoning setting.
# The served name is the OpenRouter id, so conf/model/qwen3_235b.yaml serves both.
#
#   J=$(sbatch --parsable vllm_eval_qwen3_235b.slurm)
#   for i in 1 2; do J=$(sbatch --parsable --dependency=afterany:$J vllm_eval_qwen3_235b.slurm); done
#
# Two stages. A probe of 20 questions per task runs first and is checked by
# scripts/verify_run.py; only if every hard check passes does the full run
# start, so a broken setup costs minutes of GPU time rather than hours. The
# full run is checked the same way at the end, with the report in logs/.
set -e
cd ~/chembench
MODEL_DIR=~/models/qwen3_235b_fp8
MODEL_NAME=qwen3_235b                 # name_safe: result files and conf/model
SERVED_NAME=qwen/qwen3-235b-a22b-2507  # conf/model/qwen3_235b.yaml name
LIMIT=${1:-5000}
PROBE=20
# A fixed port, because the endpoint is part of the cache key: a run that hits
# the time limit resumes from its cache only if the next job uses the same URL.
PORT=18767
# Requests in flight; four GPUs leave a large KV cache.
CONCURRENCY=64
# Seconds per request. A 4096-token enumeration answer takes over a minute.
TIMEOUT=900
# ninja lives in the venv; vLLM's JIT kernels look it up on PATH.
export PATH=~/vllm_env/bin:$PATH

~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.90 \
    --tensor-parallel-size 4 \
    > logs/vllm_${MODEL_NAME}_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# Up to an hour: 221 GB of weights read from the network file system took
# 37 minutes on a cold node, and a 20-minute wait failed two jobs in a row.
for i in $(seq 1 360); do
  curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  sleep 10
done
curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "vLLM did not come up"; exit 1; }
echo "vLLM ready on port $PORT"

# One real chat request before anything is scored. A server can come up and
# still fail every request -- gpt-oss did, when its tokenizer could not be
# fetched -- and the runner would then spend hours on timeouts and retries.
SMOKE=$(curl -s --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"${SERVED_NAME:-$MODEL_NAME}\", \"max_tokens\": 256,
         \"messages\": [{\"role\": \"user\", \"content\": \"Reply with JSON only: {\\\"answer\\\": \\\"A\\\"}\"}]}")
echo "Smoke request: ${SMOKE:0:300}"
echo "$SMOKE" | grep -q '"choices"' || { echo "The model does not answer the request — stopping"; exit 1; }

export OPENROUTER_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENROUTER_API_KEY=local
export CHEMBENCH_KEEP_PROXY=1

run_all() {  # $1 = questions per task
  for b in tautomers chirality charges; do
    cd ~/chembench/Branches/$b/benchmark
    ~/bench312/bin/python run_benchmark.py model=$MODEL_NAME limit_per_task=$1 \
        concurrency=$CONCURRENCY timeout=$TIMEOUT \
        output=results/${MODEL_NAME}_$1ppt.json || echo "$b: exited with an error"
  done
  cd ~/chembench
}

verify() {  # $1 = questions per task
  ~/bench312/bin/python scripts/verify_run.py $MODEL_NAME $1ppt --reference 100ppt --show 2 \
      | tee logs/verify_${MODEL_NAME}_$1ppt_${SLURM_JOB_ID}.txt
  # The checker's verdict, not tee's: without this a failed probe let the
  # full run start anyway.
  return ${PIPESTATUS[0]}
}

echo "=== Probe: $PROBE questions per task ==="
run_all $PROBE
if ! verify $PROBE; then
  echo "The probe failed verification — not starting the full run"
  exit 1
fi

echo "=== Full run: $LIMIT questions per task ==="
run_all $LIMIT
verify $LIMIT || echo "The full run failed verification — see logs/verify_${MODEL_NAME}_${LIMIT}ppt_${SLURM_JOB_ID}.txt"
echo "done"
