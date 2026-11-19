#!/bin/bash
#SBATCH --job-name=chembench_local
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#
# float16 rather than bfloat16: the V100 nodes are compute capability 7.0 and
# refuse bf16 outright, and one dtype across every run keeps the numbers
# comparable no matter which GPU the scheduler hands out.
#
# Serve one open-weight chemistry model with vLLM and score it on the benchmark.
# The runner already reads its endpoint from OPENROUTER_BASE_URL, so nothing about
# it changes: the OpenAI-compatible server stands in for OpenRouter and the key is
# a placeholder the local server ignores.
set -e
MODEL_DIR=$1         # weights directory
CHAT_TEMPLATE=$4   # optional jinja template, if tokenizer_config has none
MODEL_NAME=$2         # name_safe, also the name in conf/model
LIMIT=${3:-20}
PORT=$((18000 + RANDOM % 1000))

~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$MODEL_NAME" \
    --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.90 \
    --dtype float16 ${CHAT_TEMPLATE:+--chat-template $CHAT_TEMPLATE} \
    > logs/vllm_${MODEL_NAME}_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

for i in $(seq 1 120); do
  curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  sleep 10
done
curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "vLLM did not come up"; exit 1; }
echo "vLLM ready on port $PORT"

export OPENROUTER_BASE_URL="http://127.0.0.1:$PORT/v1"
export CHEMBENCH_KEEP_PROXY=1
for b in tautomers chirality charges; do
  cd ~/chembench/Branches/$b/benchmark
  ~/bench312/bin/python run_benchmark.py model=$MODEL_NAME limit_per_task=$LIMIT \
      output=results/${MODEL_NAME}_${LIMIT}ppt.json || echo "$b: exited with an error"
done
