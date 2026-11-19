#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#
# The CIP rewrite experiment (scripts/cip_rewrite.py): one model of
# cluster/trend_models.yaml, served as for its single-call runs -- the same vLLM
# arguments and the same port, so the benchmark's own writing of a molecule is
# answered from that run's cache -- and scored on
# Branches/chirality/benchmark/benchmark_cip_rewrite.json (1,000 questions:
# 200 molecules x 5 writings). A few minutes of GPU time, so the test partition:
#
#   MODEL_ROOT=$(ws_find chembench_models) sbatch --job-name=cipr_qwen35_27b \
#       --partition=test --time=30:00 --gres=gpu:1 --cpus-per-task=10 \
#       --constraint='type_e|type_f|type_h' --export=ALL \
#       cluster/vllm_eval_cip_rewrite.slurm qwen35_27b
set -e
cd ~/chembench
MODEL_NAME=${1:?usage: vllm_eval_cip_rewrite.slurm <name_safe>}
mkdir -p logs

CONFIG=$(~/bench312/bin/python cluster/trend_config.py env "$MODEL_NAME")
eval "$CONFIG"
~/bench312/bin/python cluster/trend_config.py ready "$MODEL_NAME" \
    || { echo "no fully downloaded weights in $MODEL_DIR"; exit 1; }

export PATH=~/vllm_env/bin:$PATH
VLLM_LOG=logs/vllm_cipr_${MODEL_NAME}_${SLURM_JOB_ID}.log
echo "$LABEL: port $PORT, vLLM: ${VLLM_ARGS[*]}"
~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port $PORT "${VLLM_ARGS[@]}" \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

READY=
for i in $(seq 1 $LOAD_WAIT_STEPS); do
  if curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    tail -n 30 "$VLLM_LOG"
    echo "vLLM exited at startup — see $VLLM_LOG"
    exit 1
  fi
  sleep 10
done
[ -n "$READY" ] || { echo "vLLM did not come up — see $VLLM_LOG"; exit 1; }
echo "vLLM ready on port $PORT"

export OPENROUTER_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENROUTER_API_KEY=local
export CHEMBENCH_KEEP_PROXY=1
cd ~/chembench/Branches/chirality/benchmark
~/bench312/bin/python run_benchmark.py model=$MODEL_NAME input=benchmark_cip_rewrite.json \
    concurrency=$CONCURRENCY timeout=$TIMEOUT ${MAX_TOKENS:+max_tokens=$MAX_TOKENS} \
    output=results/${MODEL_NAME}_cip_rewrite.json
echo "done"
