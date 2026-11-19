#!/bin/bash
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#
# The tool-use experiment for one Qwen3.5 model: served locally with vLLM, the
# first 100 questions of every task answered by scripts/tool_harness.py in
# three conditions -- none (no tool), bare (run_python, standard library) and
# rdkit (run_python with RDKit 2026.03.5) -- each checked by
# scripts/verify_run.py at the end.
#
# Submit through cluster/submit_tools_qwen35.sh, which passes the GPU count,
# node type and time limit the registry gives for the model, names the job
# tools_<name_safe> and makes it a singleton, so two jobs of one model never
# serve on the same port at once:
#   cluster/submit_tools_qwen35.sh qwen35_9b          # 100 per task, all three conditions
#   cluster/submit_tools_qwen35.sh --all
#
# Serving settings come from cluster/trend_models.yaml through
# cluster/trend_config.py env <name_safe>, the same entries the single-call
# runs use. The keys read: name_safe, hf_id, tensor_parallel, gpus, constraint,
# max_model_len, chat_template_kwargs, extra_vllm_args (the vision input is
# disabled there for the multimodal Qwen3_5ForConditionalGeneration), plus
# served_name, model_dir (under MODEL_ROOT, which the submit script exports),
# time and partition. Three things differ here:
#   * the port: a fixed one per model from 19000 up (tool_harness.py port),
#     because the endpoint is part of the cache key and must not be a
#     single-call run's;
#   * --max-model-len: TOOLS_MAX_MODEL_LEN (32768), because a conversation of
#     eight tool calls and their outputs does not fit the 8192 of the
#     single-call runs; the harness keeps every conversation inside it;
#   * tool calling: --enable-auto-tool-choice --tool-call-parser $TOOL_PARSER.
#     qwen3_coder is the parser the Qwen3.5 model cards on Hugging Face give for
#     vLLM; the chat template writes calls as <tool_call><function=...>
#     <parameter=...> XML, which hermes (JSON inside <tool_call>) does not read.
#     The parser is part of the cache key. The smoke test fails the job if the
#     model writes tool-call markup that the parser does not turn into a call.
# Thinking stays off (chat_template_kwargs, sent by the server by default and
# by the harness with every request). ALLOW_MISSING, if set, lists libraries
# the environments may lack on the node (see cluster/setup_tool_envs.sh).
#
# Before the weights are loaded, both environments are checked through the
# jail on this node; after, one real tool round trip goes through the server.
set -e
cd ~/chembench
# The GPU nodes have no system bwrap (only the login node does). A copy of the
# login node's binary (cp /usr/bin/bwrap ~/tool_envs/bin/) runs there unprivileged:
# user namespaces are enabled and its libraries are present (checked on cn-049).
if [ -z "${TOOL_HARNESS_BWRAP:-}" ] && ! command -v bwrap >/dev/null && [ -x ~/tool_envs/bin/bwrap ]; then
  export TOOL_HARNESS_BWRAP=~/tool_envs/bin/bwrap
fi
MODEL_NAME=${1:?usage: vllm_tools_qwen35.slurm <name_safe> [limit]}
LIMIT=${2:-100}
PY=~/bench312/bin/python
ENVS=${TOOL_ENVS:-$HOME/tool_envs}
TOOL_PARSER=${TOOL_PARSER:-qwen3_coder}
MAX_LEN=${TOOLS_MAX_MODEL_LEN:-32768}
# The GPU nodes lack libXext/libXrender, which only RDKit's drawing code
# (MolDraw2D, cairo) links; Chem, charges, CIP and tautomers do not need them,
# and the probe still exercises those. Always the same list, since it is part of
# the cache key, whichever node a job lands on.
ALLOW_MISSING=${ALLOW_MISSING:-libXext.so.6,libXrender.so.1}
# Questions in flight. vLLM batches the chat turns; the run_python calls are
# CPU processes, one per question at a time, on the job's 16 CPUs.
TOOLS_CONCURRENCY=${TOOLS_CONCURRENCY:-16}

# Only the pending jobs of this chain, by their IDs, and only from a job that
# carries the chain's name: the account is shared with colleagues.
# Every setup failure also leaves logs/tools_<model>.failed, which keeps
# cluster/trend_pipeline.sh from resubmitting the model until it is removed.
cancel_chain() {
  echo "$(date '+%F %T') job ${SLURM_JOB_ID:-?}: setup failed on $(hostname)" >> "logs/tools_${MODEL_NAME}.failed"
  [[ ${SLURM_JOB_NAME:-} == tools_* ]] || return 0
  local ids
  ids=$(squeue --me --name="$SLURM_JOB_NAME" --states=PENDING -h -o %i 2>/dev/null || true)
  [ -n "$ids" ] && scancel $ids
  return 0
}

CONFIG=$($PY cluster/trend_config.py env "$MODEL_NAME") \
    || { echo "No model $MODEL_NAME in cluster/trend_models.yaml"; exit 1; }
eval "$CONFIG"
# The registry's PORT and CONCURRENCY are the single-call runs'; these replace them.
PORT=$($PY scripts/tool_harness.py port "$MODEL_NAME") \
    || { echo "No port for $MODEL_NAME in tool_harness.PORTS"; exit 1; }
CHAT_KWARGS=$($PY -c "import json, sys; sys.path.insert(0, 'cluster'); import trend_config; \
print(json.dumps(trend_config.load_registry()['$MODEL_NAME']['chat_template_kwargs']))")
SERVER="http://127.0.0.1:$PORT/v1"
# What decides the cache key, shared by `done` and `run`.
KEY_OPTS=(--server "$SERVER" --envs "$ENVS" --tool-parser "$TOOL_PARSER"
          --max-context "$MAX_LEN" --chat-template-kwargs "$CHAT_KWARGS"
          --allow-missing "$ALLOW_MISSING")

# Where the jails write. bwrap 0.6.3 has no --size, so /tmp and $HOME of every
# run_python call are a fresh directory on disk, removed after the call:
# under $TOOL_HARNESS_SCRATCH, else $SLURM_TMPDIR, $TMPDIR or /tmp. If that is
# itself a tmpfs it is RAM charged to this job; the harness caps each call at
# 512 MiB there, but node-local disk is the better place.
SCRATCH=${TOOL_HARNESS_SCRATCH:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}}
echo "Sandbox directory: $SCRATCH/tools_jail ($(stat -f -c %T "$SCRATCH" 2>/dev/null))"
[ "$(stat -f -c %T "$SCRATCH" 2>/dev/null)" = tmpfs ] \
    && echo "Warning: $SCRATCH is tmpfs (job memory); better set TOOL_HARNESS_SCRATCH to a local disk"

# The jail on this node, before minutes of weight loading: a compute node
# without bwrap or user namespaces, or missing a library, fails here.
for condition in bare rdkit; do
  if ! $PY scripts/tool_harness.py probe --python-env "$ENVS/$condition" --expect "$condition" \
      --allow-missing "$ALLOW_MISSING" \
      > "logs/tools_probe_${MODEL_NAME}_${condition}_${SLURM_JOB_ID}.txt" 2>&1; then
    echo "Sandbox $condition failed its check:"
    tail -n 20 "logs/tools_probe_${MODEL_NAME}_${condition}_${SLURM_JOB_ID}.txt"
    cancel_chain
    exit 1
  fi
done
echo "Sandboxes bare and rdkit checked on $(hostname)"

# A resubmission queued behind a job that finished all three runs -- under the
# key these settings give -- has nothing to do.
if $PY scripts/tool_harness.py done "$MODEL_NAME" "$LIMIT" "${KEY_OPTS[@]}"; then
  echo "All three $MODEL_NAME runs (${LIMIT}ppt) are already complete — exiting"
  exit 0
fi

IFS=, read -ra VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#VISIBLE[@]}" -lt "$TP" ]; then
  echo "GPUs allocated: ${#VISIBLE[@]}, needed: $TP — submit through cluster/submit_tools_qwen35.sh"
  cancel_chain
  exit 1
fi
# The marker cluster/download_trend_models.sh writes only after a complete
# download: config.json alone also exists in a download cut short.
[ -f "$MODEL_DIR/.download_complete" ] \
    || { echo "The weights in $MODEL_DIR are not fully downloaded — run cluster/download_trend_models.sh $MODEL_NAME first"; exit 1; }

# The registry's server arguments (with --generation-config vllm: uniform greedy
# decoding, not the checkpoint's sampling defaults), the context raised, plus
# tool calling.
ARGS=()
NEXT_IS_LEN=
for arg in "${VLLM_ARGS[@]}"; do
  if [ -n "$NEXT_IS_LEN" ]; then ARGS+=("$MAX_LEN"); NEXT_IS_LEN=; continue; fi
  ARGS+=("$arg")
  [ "$arg" = "--max-model-len" ] && NEXT_IS_LEN=1
done
ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")

# ninja lives in the venv; vLLM's JIT kernels look it up on PATH.
export PATH=~/vllm_env/bin:$PATH
VLLM_LOG=logs/vllm_tools_${MODEL_NAME}_${SLURM_JOB_ID}.log
echo "$LABEL ($HF_ID): port $PORT, GPUs $TP, concurrent questions $TOOLS_CONCURRENCY, timeout $TIMEOUT s"
echo "vLLM: ${ARGS[*]}"

~/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --port "$PORT" "${ARGS[@]}" \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# The port answers only once OUR server is up: anything else on it -- another
# job's server on a shared node -- is not trusted. Each round checks that our
# process is alive (a server that could not bind the port, or an unknown
# --tool-call-parser, ends it) and that the port serves our model name.
READY=
for i in $(seq 1 "$LOAD_WAIT_STEPS"); do
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "vLLM exited at startup — last lines of $VLLM_LOG:"
    tail -n 30 "$VLLM_LOG"
    cancel_chain
    exit 1
  fi
  if curl -s --noproxy '*' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null \
      | grep -q "\"id\": *\"$SERVED_NAME\""; then
    READY=1
    break
  fi
  sleep 10
done
if [ -z "$READY" ] || ! kill -0 $VLLM_PID 2>/dev/null; then
  echo "vLLM did not come up on port $PORT"
  cancel_chain
  exit 1
fi
echo "vLLM ready on port $PORT"

# One real tool round trip -- call parsed, run in the jail, result read back,
# a tool-free JSON turn accepted -- before anything is scored.
if ! $PY scripts/tool_harness.py smoke --model "$SERVED_NAME" --python-env "$ENVS/rdkit" \
    --server "$SERVER" --allow-missing "$ALLOW_MISSING"; then
  echo "The smoke tool call failed — stopping"
  cancel_chain
  exit 1
fi

export OPENROUTER_API_KEY=local
export CHEMBENCH_KEEP_PROXY=1
STATUS=0
for condition in none bare rdkit; do
  echo "=== $condition: $LIMIT questions per task ==="
  $PY scripts/tool_harness.py run --model "$MODEL_NAME" --served-name "$SERVED_NAME" \
      --condition "$condition" --per-task "$LIMIT" --concurrency "$TOOLS_CONCURRENCY" \
      --timeout "$TIMEOUT" "${KEY_OPTS[@]}" \
      | tee "logs/tools_${MODEL_NAME}_${condition}_${LIMIT}ppt_${SLURM_JOB_ID}.txt"
  # The harness's verdict (verify_run.py's for a full run), not tee's.
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "$condition: the run did not finish or failed verification — see the log"
    STATUS=1
  fi
done
echo "done"
exit $STATUS
