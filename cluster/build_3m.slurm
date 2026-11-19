#!/bin/bash
#SBATCH --job-name=chembench_3m
#SBATCH --output=logs/build_%j.out
#SBATCH --error=logs/build_%j.err
#SBATCH --nodes=1
# 8 cores is what RDKit's own threaded routines and the fingerprint bulk
# operations use; the builders themselves are single-threaded, so the wall
# clock is set by the similarity searches rather than by the core count.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# No GPU needed — pure CPU/RDKit work.
#
# Submit from the repository root, which must already contain logs/:
#     mkdir -p logs && sbatch cluster/build_3m.slurm
# SLURM opens the --output/--error files before the script body runs, so a
# mkdir inside the script is too late to help.
#
# Dependencies are resolved from pyproject.toml/uv.lock (uv must be on PATH,
# e.g. via `module load uv` or an install in ~/.local/bin) so this job uses
# the exact same package versions as any local `uv run` invocation.

set -euo pipefail

# SLURM copies the batch script to the node's spool directory and runs the
# copy, so $BASH_SOURCE points at /var/spool/slurmd/job<id>/slurm_script and
# not at the repository. SLURM_SUBMIT_DIR is the submission directory, which
# is also what the relative --output/--error paths above are resolved against.
export REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
if [ ! -f "$REPO/pyproject.toml" ]; then
    echo "Error: $REPO is not the repository root (no pyproject.toml)." >&2
    echo "       Submit from the repository root: cd <repo> && sbatch cluster/build_3m.slurm" >&2
    exit 1
fi

# The fine-tuning shard must not contain the evaluation set. Builders are
# deterministic in the seed, and several of them produce strictly nested
# samples, so reusing seed=42 (the evaluation seed) would place the whole 55k
# eval set at the head of the 3M shard.
TRAIN_SEED="${TRAIN_SEED:-1337}"
# Set REGENERATE_POOL=1 to rebuild the ChEMBL-derived molecule pools. Off by
# default: overwriting them makes every artifact built from the old pool
# unreproducible.
REGENERATE_POOL="${REGENERATE_POOL:-0}"
# Questions per chirality task, and the cap on the achiral fingerprint index.
# Declared once and exported: the capacity check below derives the required
# pool sizes from these, so the check and the builder cannot drift apart.
export N_CHIRALITY_PER_TASK="${N_CHIRALITY_PER_TASK:-300000}"
export ACHIRAL_FP_LIMIT="${ACHIRAL_FP_LIMIT:-200000}"
# The released evaluation artifacts. Every structure they use is dropped from
# the training pools: a different seed only reshuffles the same pool, which put
# 34% of the evaluation prompts -- answer included -- into a 50k shard drawn
# with a different seed. All three are read by every builder because the
# sub-benchmarks share their molecule CSVs.
export HOLDOUT="${HOLDOUT:-$REPO/Branches}"
# Pools for the fine-tuning shard, deliberately not the ones the evaluation
# benchmark is built from. The two must be disjoint by structure anyway -- that
# is what HOLDOUT enforces -- so keeping them in separate files costs nothing
# and buys the thing the shared file cost: regenerating a bigger training pool
# no longer makes the committed 55k artifact unreproducible from its own input.
# The evaluation pools stay at chiral_molecules.csv / achiral_molecules.csv and
# are never written by this job.
export TRAIN_CHIRAL="${TRAIN_CHIRAL:-chiral_molecules_train.csv}"
export TRAIN_ACHIRAL="${TRAIN_ACHIRAL:-achiral_molecules_train.csv}"

uv sync --frozen
uv run python -c "import rdkit, numpy; print('rdkit', rdkit.__version__, 'numpy', numpy.__version__)"

echo "[$(date)] === Step 0: pgvector reachability (hard negatives) ==="
# build_benchmark.py aborts on its own if this fails; checking here keeps the
# failure at the top of the log instead of an hour into the job.
uv run --project "$REPO" python - <<'PY'
import os
import sys

repo = os.environ["REPO"]
sys.path.insert(0, os.path.join(repo, "Branches/tautomers/vector_db"))
import fp_db

# The same source the tautomer builder reads, so an index built over another
# revision of the merged CSV fails here rather than four steps later. Read from
# the environment rather than interpolated into the script: a repository path
# containing a quote would otherwise break the program itself.
fp_db.ping(source=os.path.join(repo, "Branches/tautomers/raw_data/tautomers_merged.csv"))
print("pgvector: ok,", fp_db.count_rows(), "rows, built over this input")
PY

if [ "$REGENERATE_POOL" = "1" ]; then
    echo "[$(date)] === Step 1: regenerate chiral/achiral pools from ChEMBL 36 ==="
    cd "$REPO/Branches/chirality/raw_data"
    uv run --project "$REPO" python generate_chiral_data.py \
        --input    chembl_36_chemreps.txt \
        --smiles_col 1 \
        --output         "$TRAIN_CHIRAL" \
        --achiral_output "$TRAIN_ACHIRAL" \
        --n_output  800000 \
        --n_achiral 500000 \
        --seed 42 \
        --force
else
    echo "[$(date)] === Step 1: skipped (REGENERATE_POOL=0, reusing committed pools) ==="
fi

# Step 1 runs from the raw_data directory when it runs at all; everything
# below resolves its paths against the repository root.
cd "$REPO"

# Catch an undersized committed pool before building large fingerprint indexes.
# The builders also enforce every per-task target and every answer class, but
# failing here saves hours. A plain row count is not the requirement: each task
# draws from a different slice of the pool, so the slices are counted directly.
uv run --project "$REPO" python - <<'PY'
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Branches")
from benchmark_holdout import holdout_skeletons, skeleton_key

per_task = int(os.environ["N_CHIRALITY_PER_TASK"])
fp_limit = int(os.environ["ACHIRAL_FP_LIMIT"])
third = per_task // 3

chiral_path = Path("Branches/chirality/raw_data") / os.environ["TRAIN_CHIRAL"]
achiral_path = Path("Branches/chirality/raw_data") / os.environ["TRAIN_ACHIRAL"]

# Capacity is what remains after the evaluation structures are withheld, which
# is what the builders will actually see. Counting the raw rows instead would
# wave through a pool that only fails once the fingerprint index is built --
# exactly the wait this check exists to avoid.
reserved, artifacts = holdout_skeletons(os.environ["HOLDOUT"])
print(f"holdout: {len(reserved):,} evaluation structures from {len(artifacts)} artifacts")

# n_centers is the value generate_chiral_data.py recorded; the builder
# re-derives it under the pinned legacy perception and additionally drops meso
# and inversion-unstable molecules, so these counts are an upper bound on what
# it will keep. They are here to catch an order-of-magnitude shortfall before
# the fingerprint index is built, not to predict the final total, which
# require_exact_sample_count and require_class_capacity enforce exactly.
chiral_rows = pd.read_csv(chiral_path)
kept = [skeleton_key(smiles) not in reserved for smiles in chiral_rows["smiles"]]
reserved_chiral = kept.count(False)
centers = chiral_rows["n_centers"][kept]
total = len(centers)
single = int((centers == 1).sum())
multi = total - single

achiral_rows = pd.read_csv(achiral_path)
achiral = sum(skeleton_key(smiles) not in reserved for smiles in achiral_rows["smiles"])
reserved_achiral = len(achiral_rows) - achiral
print(f"withheld from the pools: {reserved_chiral:,} chiral, {reserved_achiral:,} achiral")

# Only the achiral molecules that reach the capped fingerprint index can be
# selected as a "No" case, so the cap is part of the available capacity.
requirements = [
    ("chiral molecules", total, per_task, "chirality_convert, chirality_count"),
    ("single-centre chiral", single, 2 * third, "chirality_rs classes R and S"),
    ("multi-centre chiral", multi, third, "chirality_enantiomer classes A/B/C"),
    ("indexed achiral", min(achiral, fp_limit), per_task - 2 * third, "chirality_rs class No"),
]

print(f"pool capacity after the holdout, for {per_task:,} questions per chirality task:")
for name, available, needed, consumers in requirements:
    verdict = "ok" if available >= needed else "SHORT"
    print(f"  {name:<22} {available:>9,} / {needed:>9,} needed  [{verdict}]  {consumers}")

short = [
    f"{name}={available:,} < {needed:,}"
    for name, available, needed, _ in requirements
    if available < needed
]
if short:
    raise SystemExit(
        "Source pools are too small for the requested shard ("
        + ", ".join(short)
        + "). Re-submit with REGENERATE_POOL=1, or lower N_CHIRALITY_PER_TASK."
    )
PY

echo "[$(date)] === Step 2: build chirality benchmark (~1.2 M questions) ==="
cd "$REPO/Branches/chirality/benchmark"
# limit=null is required: conf/build.yaml pins limit=30000 so that the
# committed 55k prototype reproduces without a 150k-entry fingerprint index.
uv run --project "$REPO" python build_benchmark.py \
    limit=null \
    achiral_fp_limit="$ACHIRAL_FP_LIMIT" \
    seed="$TRAIN_SEED" \
    n_enantiomer="$N_CHIRALITY_PER_TASK" \
    n_rs="$N_CHIRALITY_PER_TASK" \
    n_convert="$N_CHIRALITY_PER_TASK" \
    n_count="$N_CHIRALITY_PER_TASK" \
    input="../raw_data/$TRAIN_CHIRAL" \
    achiral_input="../raw_data/$TRAIN_ACHIRAL" \
    holdout="$HOLDOUT" \
    output=benchmark_3m.json

echo "[$(date)] === Step 3: build charges benchmark (~1 M questions) ==="
cd "$REPO/Branches/charges/benchmark"
uv run --project "$REPO" python build_benchmark.py \
    limit=null \
    seed="$TRAIN_SEED" \
    n_sign=250000 \
    n_comparison=250000 \
    n_ranking=250000 \
    n_acidic=250000 \
    input="../../chirality/raw_data/$TRAIN_CHIRAL" \
    achiral_input="../../chirality/raw_data/$TRAIN_ACHIRAL" \
    holdout="$HOLDOUT" \
    output=benchmark_3m.json

echo "[$(date)] === Step 4: build tautomers benchmark (~815 k questions) ==="
cd "$REPO/Branches/tautomers/benchmark"
uv run --project "$REPO" python build_benchmark.py \
    limit=null \
    vector_db=true \
    seed="$TRAIN_SEED" \
    n_binary=272000 \
    n_mcq=272000 \
    n_enum=271000 \
    holdout="$HOLDOUT" \
    output=benchmark_3m.json

echo "[$(date)] === Step 5: validate every shard and prove the split ==="
cd "$REPO"
uv run --project "$REPO" python - <<'PY'
import json, os, sys
from pathlib import Path

sys.path.insert(0, "Branches")
from benchmark_holdout import find_holdout_leaks, holdout_skeletons
from benchmark_validation import (
    validate_charge_benchmark,
    validate_chirality_benchmark,
    validate_tautomer_benchmark,
)

# The chirality total follows the per-task target so that lowering it stays a
# one-variable change instead of a mismatch between Step 2 and this check.
chirality_expected = 4 * int(os.environ["N_CHIRALITY_PER_TASK"])
shards = [
    ("Branches/chirality/benchmark/benchmark_3m.json", validate_chirality_benchmark, chirality_expected),
    ("Branches/charges/benchmark/benchmark_3m.json", validate_charge_benchmark, 1_000_000),
    ("Branches/tautomers/benchmark/benchmark_3m.json", validate_tautomer_benchmark, 815_000),
]
# The builders drop reserved structures from their pools, so disjointness
# holds by construction; recomputing it here proves it end-to-end on the
# artifact that ships. It costs one skeleton canonicalisation per structure,
# minutes on a shard of this size, against a job measured in hours.
reserved, artifacts = holdout_skeletons(os.environ["HOLDOUT"])
print(f"Holdout: {len(reserved):,} evaluation structures from {len(artifacts)} artifacts")

total = 0
for path, validator, expected in shards:
    samples = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(samples) != expected:
        raise RuntimeError(f"{path}: expected {expected:,} samples, found {len(samples):,}")
    validator(samples)
    leaks = find_holdout_leaks(samples, reserved)
    if leaks:
        raise RuntimeError(
            f"{path}: {len(leaks)} or more samples reuse a structure reserved for "
            f"evaluation, e.g. {', '.join(leaks[:5])}"
        )
    total += len(samples)
    print(f"  {path}: {len(samples):,} samples valid, disjoint from the evaluation set")
expected_total = sum(expected for _, _, expected in shards)
if total != expected_total:
    raise RuntimeError(f"expected {expected_total:,} total samples, found {total:,}")
print(f"Total: {total:,} question-answer pairs")
PY

echo "[$(date)] === Step 6: shortcut check on the shards ==="
# tier0_baselines defaults to the committed 55k artifacts, so without this the
# training shards are never checked for labels recoverable without chemistry.
# Sampled: the rules are exact, but 20k items per task is enough to detect a
# shortcut and keeps the check to minutes.
uv run --project "$REPO" python Branches/tier0_baselines.py \
    --sample 20000 \
    --benchmark Branches/chirality/benchmark/benchmark_3m.json \
    --benchmark Branches/charges/benchmark/benchmark_3m.json \
    --benchmark Branches/tautomers/benchmark/benchmark_3m.json

echo "[$(date)] === Build complete ==="
echo "Output files:"
echo "  $REPO/Branches/chirality/benchmark/benchmark_3m.json"
echo "  $REPO/Branches/charges/benchmark/benchmark_3m.json"
echo "  $REPO/Branches/tautomers/benchmark/benchmark_3m.json"
