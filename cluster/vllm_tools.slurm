#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#
# The tool-use runs of one model of the fine-tune pairs (series ft_pair in
# cluster/trend_models.yaml): served locally with vLLM, the first 100 questions
# of every task answered by scripts/tool_harness.py in three conditions --
# none (no tool), bare (run_python, standard library) and rdkit (run_python
# with RDKit 2026.03.5) -- each checked by scripts/verify_run.py at the end.
# The Qwen3.5 tool runs keep cluster/vllm_tools_qwen35.slurm.
#
# Submit through cluster/submit_tools.sh (or cluster/trend_pipeline.sh, which
# calls it): it names the job tools_<name_safe> and makes it a singleton.
#
# Everything model-specific comes from the registry through
# cluster/trend_config.py (env, tools-env): the tool port (19010-19029), the
# tool-call parser, the chat-template switches, the context (32768), the
# reasoning parser and answer budget of a reasoning model, and the tool job's
# own serving arguments (a tokenizer mode, a tool chat template). The harness
# reads the same fields for its cache key (tool_harness.model_defaults), so this
# script passes only the server, the environments and the allowed missing
# libraries.
#
# Tool support. A model whose registry entry says tools_unsupported (no tool
# format in its chat template) runs its none condition only. A fine-tune that
# does have one must still call the tool by itself in the smoke test (two
# prompts, tool_choice auto): if the server reads no call, bare and rdkit are
# recorded as unsupported (results/<name>_tools_unsupported.json, which counts
# as done for the pipeline) and only none runs -- exit 0, no .failed marker. A
# base model that cannot do this is a setup failure.
#
# Any setup failure stops the job, records it in logs/tools_<name>.failed (the
# pipeline then leaves the model alone until the file is removed), and cancels
# the queued jobs of this chain, by their IDs.
set -e
cd ~/chembench
# The GPU nodes have no system bwrap; a copy of the login node's runs there.
if [ -z "${TOOL_HARNESS_BWRAP:-}" ] && ! command -v bwrap >/dev/null && [ -x ~/tool_envs/bin/bwrap ]; then
  export TOOL_HARNESS_BWRAP=~/tool_envs/bin/bwrap
fi
MODEL_NAME=${1:?usage: vllm_tools.slurm <name_safe> [limit]}
LIMIT=${2:-100}
PY=~/bench312/bin/python
ENVS=${TOOL_ENVS:-$HOME/tool_envs}
# As in vllm_tools_qwen35.slurm, and part of the cache key: RDKit's drawing
# libraries, which no task needs and the GPU nodes lack.
ALLOW_MISSING=${ALLOW_MISSING:-libXext.so.6,libXrender.so.1}
TOOLS_CONCURRENCY=${TOOLS_CONCURRENCY:-16}
mkdir -p logs

cancel_chain() {  # only this chain's pending jobs, by ID, from a job named for it
  [[ ${SLURM_JOB_NAME:-} == "tools_${MODEL_NAME}" ]] || return 0
  local ids
  ids=$(squeue --me --name="$SLURM_JOB_NAME" --states=PENDING -h -o %i 2>/dev/null || true)
  # shellcheck disable=SC2086
  [ -n "$ids" ] && scancel $ids
  return 0
}
fail() {  # $1 = the reason
  echo "STOPPED ($MODEL_NAME, tool): $1"
  echo "$(date '+%F %T') job ${SLURM_JOB_ID:-?} on $(hostname): $1" >> "logs/tools_${MODEL_NAME}.failed"
  cancel_chain
  exit 1
}

CONFIG=$($PY cluster/trend_config.py env "$MODEL_NAME") \
    || fail "could not read the registry or find the weights location (MODEL_ROOT)"
eval "$CONFIG"
TOOLS=$($PY cluster/trend_config.py tools-env "$MODEL_NAME") \
    || fail "the model has no tool runs (tool_port in the registry)"
eval "$TOOLS"
SERVER="http://127.0.0.1:$TOOL_PORT/v1"
KEY_OPTS=(--server "$SERVER" --envs "$ENVS" --allow-missing "$ALLOW_MISSING")
TOOLS_OK=
[ -z "$TOOLS_UNSUPPORTED" ] && TOOLS_OK=1

if [ -n "$TOOLS_OK" ]; then
  for condition in bare rdkit; do
    if ! $PY scripts/tool_harness.py probe --python-env "$ENVS/$condition" --expect "$condition" \
        --allow-missing "$ALLOW_MISSING" \
        > "logs/tools_probe_${MODEL_NAME}_${condition}_${SLURM_JOB_ID}.txt" 2>&1; then
      tail -n 20 "logs/tools_probe_${MODEL_NAME}_${condition}_${SLURM_JOB_ID}.txt"
      fail "sandbox $condition failed its check"
    fi
  done
  echo "Sandboxes bare and rdkit checked on $(hostname)"
else
  echo "$MODEL_NAME: tool not supported ($TOOLS_UNSUPPORTED) — condition none only"
fi

if $PY scripts/tool_harness.py done "$MODEL_NAME" "$LIMIT" "${KEY_OPTS[@]}"; then
  echo "The $MODEL_NAME tool runs (${LIMIT}ppt) are already complete — exiting"
  cancel_chain
  exit 0
fi

IFS=, read -ra VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-}"
[ "${#VISIBLE[@]}" -ge "$TP" ] || fail "GPUs allocated: ${#VISIBLE[@]}, needed: $TP — submit through cluster/submit_tools.sh"
$PY cluster/trend_config.py ready "$MODEL_NAME" || fail "no fully downloaded weights in $MODEL_DIR"

export PATH=~/vllm_env/bin:$PATH
VLLM_LOG=logs/vllm_tools_${MODEL_NAME}_${SLURM_JOB_ID}.log
echo "$LABEL ($HF_ID): port $TOOL_PORT, GPUs $TP, parser ${TOOL_PARSER:-none}, concurrent questions $TOOLS_CONCURRENCY"
echo "vLLM: ${TOOL_VLLM_ARGS[*]}"
~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port "$TOOL_PORT" "${TOOL_VLLM_ARGS[@]}" \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# Only our own server counts: alive, and serving our model's name on the port.
READY=
for i in $(seq 1 "$LOAD_WAIT_STEPS"); do
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    tail -n 30 "$VLLM_LOG"
    fail "vLLM exited at startup — see $VLLM_LOG"
  fi
  if curl -s --noproxy '*' "$SERVER/models" 2>/dev/null | grep -q "\"id\": *\"$SERVED_NAME\""; then
    READY=1
    break
  fi
  sleep 10
done
[ -n "$READY" ] && kill -0 $VLLM_PID 2>/dev/null || fail "vLLM did not come up on port $TOOL_PORT"
echo "vLLM ready on port $TOOL_PORT"

if [ -n "$REASONING_PARSER" ]; then
  $PY cluster/trend_config.py reasoning-smoke "$MODEL_NAME" "$TOOL_PORT" \
      || fail "reasoning parser $REASONING_PARSER does not separate the reasoning from the answer"
fi

if [ -n "$TOOLS_OK" ]; then
  SMOKE_OPTS=(--model "$SERVED_NAME" --python-env "$ENVS/rdkit" --server "$SERVER"
              --allow-missing "$ALLOW_MISSING" --chat-template-kwargs "$CHAT_KWARGS")
  [ -n "$MAX_TOKENS" ] && SMOKE_OPTS+=(--max-tokens "$MAX_TOKENS")
  [ "$ROLE" = ft ] && SMOKE_OPTS+=(--auto-only)
  set +e
  $PY scripts/tool_harness.py smoke "${SMOKE_OPTS[@]}"
  SMOKE=$?
  set -e
  if [ "$SMOKE" -eq 3 ]; then
    $PY scripts/tool_harness.py mark-unsupported "$MODEL_NAME" --source smoke \
        --reason "no tool call the $TOOL_PARSER parser could read under tool_choice=auto (smoke test, job ${SLURM_JOB_ID:-?})"
    TOOLS_OK=
  elif [ "$SMOKE" -ne 0 ]; then
    fail "the smoke tool call failed"
  fi
else
  $PY scripts/tool_harness.py mark-unsupported "$MODEL_NAME" --source registry --reason "$TOOLS_UNSUPPORTED"
fi

export OPENROUTER_API_KEY=local
export CHEMBENCH_KEEP_PROXY=1
CONDITIONS=(none)
[ -n "$TOOLS_OK" ] && CONDITIONS+=(bare rdkit)
STATUS=0
for condition in "${CONDITIONS[@]}"; do
  echo "=== $condition: $LIMIT questions per task ==="
  $PY scripts/tool_harness.py run --model "$MODEL_NAME" --served-name "$SERVED_NAME" \
      --condition "$condition" --per-task "$LIMIT" --concurrency "$TOOLS_CONCURRENCY" \
      --timeout "$TIMEOUT" "${KEY_OPTS[@]}" \
      | tee "logs/tools_${MODEL_NAME}_${condition}_${LIMIT}ppt_${SLURM_JOB_ID}.txt"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "$condition: the run did not finish or failed verification — see the log"
    STATUS=1
  fi
done
[ "$STATUS" -eq 0 ] && cancel_chain
echo "done"
exit $STATUS
