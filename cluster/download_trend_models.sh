#!/bin/bash
# Download the weights of the trend-series models (cluster/trend_models.yaml)
# into the workspace, <MODEL_ROOT>/<name_safe>. Run on the login node: compute
# nodes have no internet access.
#
#   cluster/download_trend_models.sh                      # every entry with run: true
#   cluster/download_trend_models.sh qwen35_9b yi_34b     # only these
#
# MODEL_ROOT defaults to the hpc-workspace chembench_models (ws_find); create it
# once with `ws_allocate chembench_models 30`. The shared home quota cannot
# hold ~1.5 TB of weights. cluster/trend_pipeline.sh calls this script one
# model at a time, within its storage budget.
#
# Only what vLLM reads is fetched: the Hugging Face-format safetensors (pytorch
# .bin shards only where a repo has nothing else), config, tokenizer and chat
# template. The original/ and consolidated.* copies of the same weights some
# repos carry would double the download (cluster/trend_config.py files).
#
# .download_complete is written into a model's directory only after hf download
# succeeded, and the job script refuses weights without it. A model that has it
# is skipped; an interrupted download resumes when the script is run again.
#
# Fine-tune pairs: a model with external_weights (weights already in ~/models)
# is never downloaded. A LoRA model (lora: in the registry) is its base model's
# files plus the adapter, merged by cluster/merge_lora.py (torch and safetensors
# from ~/vllm_env, ~16 GB of RAM for a 7B model) into <MODEL_ROOT>/<name_safe>;
# the base and adapter copies are removed once the merge has written its marker.
# A model with config_files (ChemLLM) gets those repository files copied over
# the downloaded ones before the marker, and again whenever this script runs
# for it, so an earlier download gets them too.
# The exit code is non-zero, and the models are named, if any was skipped or
# failed.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/vllm_env/bin/python
HF=~/vllm_env/bin/hf

if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find chembench_models 2>/dev/null) || MODEL_ROOT=
  [ -n "$MODEL_ROOT" ] || { echo "No workspace: ws_allocate chembench_models 30 (or set MODEL_ROOT)"; exit 1; }
fi
export MODEL_ROOT

NAMES=$($PY cluster/trend_config.py list --run "$@") || exit 1
SKIPPED=()
FAILED=()
config_files() {  # the registry's replacement files into the model directory
  [ -z "$CONFIG_FILES" ] || cp -- "$CONFIG_FILES"/* "$MODEL_DIR"/
}
for name in $NAMES; do
  CONFIG=$($PY cluster/trend_config.py env "$name") || { FAILED+=("$name"); continue; }
  eval "$CONFIG"
  if [ -f "$MODEL_DIR/.download_complete" ]; then
    echo "$name: already downloaded ($MODEL_DIR)"
    config_files || FAILED+=("$name")
    continue
  fi
  if [ "$EXTERNAL" = "true" ]; then
    if $PY cluster/trend_config.py ready "$name"; then
      echo "$name: weights already in place ($MODEL_DIR), not downloading"
    else
      echo "$name: no external weights in $MODEL_DIR, or they are incomplete — not downloading them"
      FAILED+=("$name")
    fi
    continue
  fi
  if [ "$GATED" = "true" ] && [ -z "${HF_TOKEN:-}" ]; then
    echo "$name: $HF_ID is gated — skipping; HF_TOKEN needed"
    SKIPPED+=("$name")
    continue
  fi
  echo "=== $name: $HF_ID -> $MODEL_DIR ==="
  if ! LIST=$($PY cluster/trend_config.py files "$name"); then
    echo "$name: could not list the files of $HF_ID"
    FAILED+=("$name")
    continue
  fi
  mapfile -t FILES <<< "$LIST"
  if LORA=$($PY cluster/trend_config.py lora "$name" 2>/dev/null); then
    eval "$LORA"
    BASE_DIR="${MODEL_DIR}.base"
    ADAPTER_DIR="${MODEL_DIR}.adapter"
    echo "$name: base $LORA_BASE and adapter $LORA_ADAPTER, then merge"
    if $HF download "$LORA_BASE" "${FILES[@]}" --local-dir "$BASE_DIR" \
        && $HF download "$LORA_ADAPTER" adapter_config.json adapter_model.bin --local-dir "$ADAPTER_DIR" \
        && ~/vllm_env/bin/python cluster/merge_lora.py --base "$BASE_DIR" --adapter "$ADAPTER_DIR" \
               --out "$MODEL_DIR" --chat-template "$LORA_TEMPLATE"; then
      rm -rf -- "${BASE_DIR:?}" "${ADAPTER_DIR:?}"
    else
      # Nothing half-made stays in the workspace: the next attempt starts clean.
      rm -rf -- "${BASE_DIR:?}" "${ADAPTER_DIR:?}" "${MODEL_DIR:?}"
      FAILED+=("$name")
    fi
    continue
  fi
  if $HF download "$HF_ID" "${FILES[@]}" --local-dir "$MODEL_DIR" && config_files; then
    touch "$MODEL_DIR/.download_complete"
  else
    FAILED+=("$name")
  fi
done

STATUS=0
if [ ${#SKIPPED[@]} -gt 0 ]; then
  echo "Skipped: ${SKIPPED[*]}"
  STATUS=1
fi
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Not downloaded: ${FAILED[*]} — run the script again to resume"
  STATUS=1
fi
[ $STATUS -eq 0 ] && echo "all done"
exit $STATUS
