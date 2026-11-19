#!/bin/bash
# One pass of the trend experiment's bookkeeping, on the login node:
#
#   cluster/trend_pipeline.sh step [--budget-gb 700] [--limit 5000] [--dry]
#
# Unattended, a pass every half hour:
#   nohup bash -c 'while true; do cluster/trend_pipeline.sh step; sleep 1800; done' \
#       >> logs/trend_pipeline.out 2>&1 &
#
# The weights (~1.5 TB in all) do not fit the shared home quota, so they live
# in the hpc-workspace chembench_models on /scratch (1 TB per user), allocated
# here on first use, and only a budget's worth at a time. Each pass:
#
#   1. frees space: deletes the weights of each model whose full run is
#      complete (trend_config done) and passes scripts/verify_run.py, that has
#      no job of any kind in the queue, and whose weights the tool-use harness
#      no longer needs (scripts/tool_harness.py done) -- unless a .keep file in
#      its directory says to keep them;
#   2. submits (cluster/submit_trend.sh) each model whose download is complete
#      and whose run is not, that has no job queued or running, and whose last
#      job did not stop on a setup failure (logs/trend_<name>.failed: read it,
#      fix the cause, delete the file);
#   3. downloads models in queue order (trend_config queue: the size series
#      smallest first, then the date series oldest first) while the
#      workspace's use plus the next model's remaining size stays within the
#      budget. It stops at the first that does not fit, so a large model is not
#      overtaken for ever by smaller ones. A download is complete only when
#      download_trend_models.sh has written .download_complete;
#   4. submits again, for what step 3 just finished.
#
# The fine-tune pairs (series ft_pair) go through the same steps, after every
# trend model in the queue. Only those pairs get tool runs, submitted by
# cluster/submit_tools.sh; the size/date trend series remain single-call only.
# A tool run recorded as unsupported counts as done. A model kept for its tool
# runs only (single_call: false) is downloaded for those. Weights that were on
# disk before the workspace (external_weights, in ~/models) are never
# downloaded and never deleted.
#
# Safe to repeat: every step reads the state on disk and in the queue, and a
# lock keeps two passes from overlapping. What it does goes to
# logs/trend_pipeline.log; --dry only reports what it would do.
#
# The workspace lasts 30 days; extend it (ws_extend chembench_models 30, five
# times at most) if the runs take longer. Losing it costs only downloads: the
# results are in ~/chembench.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=~/bench312/bin/python
HFPY=~/vllm_env/bin/python
WORKSPACE=chembench_models
BUDGET_GB=700
LIMIT=5000
DRY=

usage() { sed -n '2,4p' "$0"; exit 2; }
[ "${1:-}" = step ] || usage
shift
while [ $# -gt 0 ]; do
  case $1 in
    --budget-gb|--limit)
      [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "$1 needs a number, got '${2:-}'"; exit 2; }
      if [ "$1" = --limit ]; then LIMIT=$2; else BUDGET_GB=$2; fi
      shift 2 ;;
    --dry) DRY=1; shift ;;
    *) usage ;;
  esac
done

mkdir -p logs
LOG=logs/trend_pipeline.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
act() {  # run it, or under --dry only say it
  if [ -n "$DRY" ]; then log "  [dry] $*"; return 0; fi
  "$@"
}
gb() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1e9 }'; }

exec 9> logs/trend_pipeline.lock
flock -n 9 || { log "the previous pass is still running — skipping"; exit 0; }

# Without the queue nothing can be judged safely: no deletion, no submission.
squeue -u "$USER" -h >/dev/null 2>&1 || { log "squeue is unavailable — pass postponed"; exit 0; }

if [ -z "${MODEL_ROOT:-}" ]; then
  MODEL_ROOT=$(ws_find $WORKSPACE 2>/dev/null) || MODEL_ROOT=
  if [ -z "$MODEL_ROOT" ]; then
    if [ -n "$DRY" ]; then log "[dry] ws_allocate $WORKSPACE 30 — no workspace yet"; exit 0; fi
    log "creating the workspace: ws_allocate $WORKSPACE 30"
    ws_allocate $WORKSPACE 30 >> "$LOG" 2>&1
    MODEL_ROOT=$(ws_find $WORKSPACE 2>/dev/null) || MODEL_ROOT=
    [ -n "$MODEL_ROOT" ] || { log "the workspace was not created — see above"; exit 1; }
  fi
fi
export MODEL_ROOT
QUEUE=$($PY cluster/trend_config.py queue) || { log "could not read the registry"; exit 1; }
BUDGET=$(( BUDGET_GB * 1000000000 ))
used() { local bytes; bytes=$(du -sb "$MODEL_ROOT" 2>/dev/null | cut -f1); echo "${bytes:-0}"; }
log "pass: $MODEL_ROOT, $(gb "$(used)") of $BUDGET_GB GB used, ${LIMIT} questions per task${DRY:+ (--dry)}"

load() {  # the model's registry variables, MODEL_DIR among them
  local config
  config=$($PY cluster/trend_config.py env "$1") || { log "$1: could not read the registry"; return 1; }
  eval "$config"
}
declare -A DONE
for name in $QUEUE; do
  if $PY cluster/trend_config.py done "$name" "$LIMIT" >/dev/null 2>&1; then DONE[$name]=1; else DONE[$name]=0; fi
done
model_jobs() {  # this account's jobs that read the model's weights
  squeue -u "$USER" -h -o %j 2>/dev/null | awk -v a="trend_$1" -v b="tools_$1" '$0 == a || $0 == b'
}
TOOLS_LIMIT=${TOOLS_LIMIT:-100}  # the tool-use runs answer the first 100 per task
tools_need() {  # only a fine-tune pair entry with tool_port has a tool run
  [ -f scripts/tool_harness.py ] || return 1
  $PY cluster/trend_config.py tools-env "$1" >/dev/null 2>&1 || return 1
  $PY scripts/tool_harness.py port "$1" >/dev/null 2>&1 || return 1
  ! $PY scripts/tool_harness.py done "$1" "$TOOLS_LIMIT" >/dev/null 2>&1
}
ready() {  # the weights are complete: the download marker, or every shard of external weights
  $PY cluster/trend_config.py ready "$1" >/dev/null 2>&1
}
# A run that can never complete -- the same deterministic error on some
# question, every time -- would otherwise be resubmitted on every pass. Each
# submission records how many answers the run had cached; after MAX_STALLED
# submissions with no new answer the model gets its .failed marker instead.
MAX_STALLED=${MAX_STALLED:-3}
cached_rows() {  # $1 model, $2 file suffix: cached answers of that run, all branches
  cat Branches/*/benchmark/results/"$1"$2 2>/dev/null | wc -l
}
stalled() {  # $1 trend|tools, $2 model, $3 rows now; true once the cap is reached
  local file="logs/${1}_${2}.attempts" same=0
  [ -f "$file" ] && same=$(awk -v r="$3" '$1 == r' "$file" | wc -l)
  if (( same >= MAX_STALLED )); then
    log "$2: $MAX_STALLED submissions ($1) with no new answers ($3 so far) — stopping, see logs/${1}_${2}.failed"
    echo "$(date '+%F %T') pipeline: $MAX_STALLED submissions without a new answer ($3 cached)" >> "logs/${1}_${2}.failed"
    return 0
  fi
  [ -n "$DRY" ] || echo "$3 $(date '+%F %T')" >> "$file"
  return 1
}
# Once per pass, like DONE: asking means probing the jail and reading the results.
declare -A TOOLS
for name in $QUEUE; do
  if tools_need "$name"; then TOOLS[$name]=1; else TOOLS[$name]=0; fi
done

# --- 1. free the weights of finished models ----------------------------------
for name in $QUEUE; do
  [ "${DONE[$name]}" = 1 ] || continue
  load "$name" || continue
  [ -d "$MODEL_DIR" ] || continue
  if [ "$EXTERNAL" = "true" ]; then continue; fi  # never ours to delete
  if [ -n "$(model_jobs "$name")" ]; then log "$name: run complete, but the model still has jobs in the queue — keeping the weights"; continue; fi
  if [ -f "$MODEL_DIR/.keep" ]; then log "$name: .keep present — keeping the weights"; continue; fi
  if [ "${TOOLS[$name]}" = 1 ]; then log "$name: the weights are still needed by the tool run — keeping them"; continue; fi
  if [ "$SINGLE_CALL" = "true" ] \
      && ! $PY scripts/verify_run.py "$name" "${LIMIT}ppt" > "logs/verify_pipeline_${name}.txt" 2>&1; then
    log "$name: run complete, but verification failed (logs/verify_pipeline_${name}.txt) — keeping the weights"
    continue
  fi
  # Only the model's own directory inside the workspace, never a path the
  # registry spelled differently.
  if [ "$MODEL_DIR" != "$MODEL_ROOT/$name" ]; then log "$name: $MODEL_DIR is outside the workspace — not deleting"; continue; fi
  log "$name: run complete and verified — deleting weights ($(gb "$(du -sb "$MODEL_DIR" | cut -f1)") GB)"
  act rm -rf -- "$MODEL_DIR"
done

# --- 2 and 4. submit what is ready --------------------------------------------
submit_ready() {
  for name in $QUEUE; do
    [ "${DONE[$name]}" = 0 ] || continue
    load "$name" || continue
    ready "$name" || continue
    if [ -f "logs/trend_${name}.failed" ]; then
      log "$name: stopped by a failure — $(tail -n 1 "logs/trend_${name}.failed"); once fixed, delete logs/trend_${name}.failed"
      continue
    fi
    [ -z "$(squeue -u "$USER" -h --name="$JOB_NAME" -o %i 2>/dev/null)" ] || continue
    stalled trend "$name" "$(cached_rows "$name" "_${LIMIT}ppt.jsonl")" && continue
    if [ -n "$DRY" ]; then log "$name: [dry] cluster/submit_trend.sh $name --limit $LIMIT"; continue; fi
    log "$name: submitting"
    cluster/submit_trend.sh "$name" --limit "$LIMIT" 2>&1 | tee -a "$LOG"
  done
  # The tool-use runs read the same weights; they are submitted on their own,
  # whatever the state of the single-call run.
  for name in $QUEUE; do
    [ "${TOOLS[$name]}" = 1 ] || continue
    load "$name" || continue
    ready "$name" || continue
    if [ -f "logs/tools_${name}.failed" ]; then
      log "$name: tool run stopped by a failure; once fixed, delete logs/tools_${name}.failed"
      continue
    fi
    [ -z "$(squeue -u "$USER" -h --name="tools_${name}" -o %i 2>/dev/null)" ] || continue
    stalled tools "$name" "$(cached_rows "$name" "_tools_*_${TOOLS_LIMIT}ppt.jsonl")" && continue
    if [ -n "$DRY" ]; then log "$name: [dry] cluster/submit_tools.sh $name --limit $TOOLS_LIMIT"; continue; fi
    log "$name: submitting the tool run"
    cluster/submit_tools.sh "$name" --limit "$TOOLS_LIMIT" 2>&1 | tee -a "$LOG"
  done
}
submit_ready

# --- 3. download the next models within the budget ----------------------------
USED=$(used)
DOWNLOADED=
for name in $QUEUE; do
  # Needed by the single-call run or by the tool runs still to come.
  [ "${DONE[$name]}" = 0 ] || [ "${TOOLS[$name]}" = 1 ] || continue
  load "$name" || break
  [ -f "$MODEL_DIR/.download_complete" ] && continue
  if [ -f "logs/trend_${name}.failed" ]; then continue; fi
  if [ "$EXTERNAL" = "true" ]; then
    ready "$name" || log "$name: no external weights in $MODEL_DIR — not downloading (see trend_models.yaml)"
    continue
  fi
  if [ "$GATED" = "true" ] && [ -z "${HF_TOKEN:-}" ]; then log "$name: gated, no HF_TOKEN — skipping"; continue; fi
  NEED=$($HFPY cluster/trend_config.py size "$name" 2>/dev/null) || { log "$name: could not get the size from the Hub — downloads postponed"; break; }
  HAVE=$(du -sb "$MODEL_DIR" 2>/dev/null | cut -f1)
  REMAIN=$(( NEED > ${HAVE:-0} ? NEED - ${HAVE:-0} : 0 ))
  if (( USED + REMAIN > BUDGET )); then
    log "$name: needs $(gb $REMAIN) GB more, $(gb $USED) of $BUDGET_GB used — waiting for space to free up"
    break
  fi
  if [ -n "$DRY" ]; then
    log "$name: [dry] would download $(gb $NEED) GB to $MODEL_DIR"
    USED=$(( USED + REMAIN ))
    continue
  fi
  log "$name: downloading $(gb $NEED) GB to $MODEL_DIR"
  if cluster/download_trend_models.sh "$name" >> "logs/trend_download_${name}.log" 2>&1; then
    log "$name: downloaded"
    DOWNLOADED=1
  elif $PY cluster/trend_config.py lora "$name" >/dev/null 2>&1; then
    # A merge that fails will fail again: stop this model, not every download after it.
    log "$name: download or LoRA merge failed (logs/trend_download_${name}.log) — model stopped"
    echo "$(date '+%F %T') pipeline: LoRA download/merge failed, see logs/trend_download_${name}.log" >> "logs/trend_${name}.failed"
  else
    log "$name: download failed (logs/trend_download_${name}.log) — will resume in the next pass"
    break
  fi
  USED=$(used)
done

[ -z "$DOWNLOADED" ] || submit_ready
log "pass finished: $(gb "$(used)") of $BUDGET_GB GB used"
