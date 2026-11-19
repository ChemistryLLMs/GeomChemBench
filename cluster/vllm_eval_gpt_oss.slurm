#!/bin/bash
#SBATCH --job-name=chembench_gptoss
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=type_e|type_f|type_h
#SBATCH --time=03:00:00
#SBATCH --partition=rocky,gpu-ef-quick
#
# gpt-oss-120b served locally with vLLM and scored on the benchmark.
# MXFP4 weights (~65 GB) need an 80 GB card: A100 (type_e), H100 (type_f) or H200 (type_h).
# The model cannot switch reasoning off; it runs at its default effort, as
# Grok-4.6 and Gemini-3.8-Flash ran at their providers' default. The reasoning
# parser keeps the analysis channel out of the answer, so JSON mode constrains
# only the final answer.
#
# Answer budget: 6144 tokens on every task. Locally, vLLM counts the reasoning
# against max_tokens, and at the 512 the other models had, the reasoning used
# the whole budget: a 20-per-task probe returned 116 empty answers out of 220,
# while tautomer enumeration, which already had 4096, was answered normally.
# Through OpenRouter, Grok-4.6 and Gemini-3.8-Flash answered within 512, so the
# reasoning evidently did not count there. The served name is the OpenRouter id in
# conf/model/gpt_oss_120b.yaml, so the same config serves both routes.
#
#   sbatch vllm_eval_gpt_oss.slurm          # full benchmark, 5000 per task
#   sbatch vllm_eval_gpt_oss.slurm 100      # 100 per task
#
# The full run takes longer than one 3-hour job, so submit a chain; each job
# resumes from the cache the previous one left (the port is fixed for this):
#   J=$(sbatch --parsable vllm_eval_gpt_oss.slurm)
#   for i in 1 2 3; do J=$(sbatch --parsable --dependency=afterany:$J vllm_eval_gpt_oss.slurm); done
# Short jobs fit gaps in the queue that a long one cannot.
#
# Two stages. A probe of 20 questions per task runs first and is checked by
# scripts/verify_run.py; only if every hard check passes does the full run
# start, so a broken setup costs minutes of GPU time rather than hours. The
# full run is checked the same way at the end, with the report in logs/.
set -e
cd ~/chembench
MODEL_DIR=~/models/gpt_oss_120b
MODEL_NAME=gpt_oss_120b          # name_safe: result files and conf/model
SERVED_NAME=openai/gpt-oss-120b   # conf/model/gpt_oss_120b.yaml name
LIMIT=${1:-5000}
PROBE=20
# A fixed port, because the endpoint is part of the cache key: a run that hits
# the time limit resumes from its cache only if the next job uses the same URL.
PORT=18766
# Requests in flight. vLLM batches them, so a run takes hours instead of days.
# 96 rather than Qwen's 32: gpt-oss reasons at length, and at 32 requests an
# H200 used under 5% of its KV cache. On an A100 the cache is smaller and some
# requests wait inside vLLM, which counts against TIMEOUT -- hence not more.
CONCURRENCY=96
# Seconds per request. A 4096-token enumeration answer takes over a minute.
TIMEOUT=900
MAX_TOKENS=6144
# ninja lives in the venv; vLLM's JIT kernels look it up on PATH.
export PATH=~/vllm_env/bin:$PATH
# The harmony chat format loads its tokenizer vocabulary from the internet on
# first use, and compute nodes have none: every request then failed. The two
# .tiktoken files are fetched once on the login node into this directory.
export TIKTOKEN_ENCODINGS_BASE=~/models/tiktoken_encodings

~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port $PORT --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --reasoning-parser openai_gptoss \
    > logs/vllm_${MODEL_NAME}_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

for i in $(seq 1 120); do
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
        concurrency=$CONCURRENCY timeout=$TIMEOUT max_tokens=$MAX_TOKENS \
        output=results/${MODEL_NAME}_$1ppt.json || echo "$b: exited with an error"
  done
  cd ~/chembench
}

verify() {  # $1 = questions per task
  ~/bench312/bin/python scripts/verify_run.py $MODEL_NAME $1ppt --reference 100ppt --show 2 --max-tokens $MAX_TOKENS \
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
