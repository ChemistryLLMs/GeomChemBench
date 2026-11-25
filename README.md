# ChemBench-Struct — a benchmark of structural chemical reasoning for LLMs

Benchmarks that test how language models reason about chemical structure given as SMILES.
Each benchmark covers one area: tautomerism, stereochemistry (chirality) and partial charges.

Every benchmark follows the same pipeline: `build_benchmark.py` → `benchmark.json` →
`run_benchmark.py` → `results/*.json`.

## Data

- **Evaluation set (ChemBench-Struct-Eval)**: 55,000 questions, 11 tasks with 5,000 each.
  It is in this repository: `Branches/tautomers/benchmark/benchmark.json` (3 tasks),
  `Branches/chirality/benchmark/benchmark.json` (4 tasks),
  `Branches/charges/benchmark/benchmark.json` (4 tasks). The model answers behind the
  paper's tables are in `Branches/*/benchmark/results/`.
- **Fine-tuning set (ChemBench-Struct-FT)**: 2,379,999 questions on the same 11 tasks,
  about 3.5 GB. It contains no structure of the evaluation set. It is too large for the
  repository and is archived on Zenodo together with a copy of the evaluation set:
  [ChemBench-Struct](https://doi.org/10.5281/zenodo.24167695). How to rebuild it is
  described in "Building the 3M shard".
- Data licences: see "Licence".

Current artifact schemas: `tautomer-v4` / `charge-v5` / `chirality-v4`. The runners reject
artifacts of older versions during validation.

## Reproducible environment (uv)

The project is pinned to Python 3.12.13. Dependency ranges are in `pyproject.toml`; exact
versions, including transitive dependencies, are in `uv.lock`.

```bash
# Install exactly the versions from the lock file
uv sync --frozen

# Check that the lock file matches pyproject.toml
uv lock --check

# Run every command below through this environment:
uv run python scripts/run_sweep.py --dry
```

For a clean repeat of the demonstration run:

```bash
uv run python scripts/run_sweep.py --limit 100 --force
```

`--force` deletes the JSONL cache and the final JSON of the selected models and limit.
Without it the runner reuses only those raw answers whose model, endpoint, system and user
prompts, temperature, max tokens, JSON mode and correction policy all match. Parsing and
scoring are always redone by the current evaluator. API errors are retried, duplicates are
collapsed, and answers that fail to parse count as wrong. Incomplete API coverage gives a
non-zero exit code and is kept out of the overall summary. Coverage is stored in
`summary.coverage`.

`--bench` limits not only what runs but also the summary table: columns of benchmarks that
were not requested are neither printed nor saved, since otherwise results of an earlier run
lying on disk would look like part of the current one. A full summary is written to
`results/results_summary_{limit}ppt.json`, a partial one to a separate file,
`results/results_summary_{limit}ppt_{benchmarks}.json`, so that it does not overwrite
columns this run did not measure. If no result could be read, the file is not rewritten at
all, and the reason is printed for each file.

The provenance of results is checked: the `model` field in the JSON must match the slug in
`conf/model/<key>.yaml` for the key in the file name. A renamed or wrongly copied result is
not attributed to another model, even with `--summary_only`.

---

## Project layout

```
ChemBench_3D_2D/
├── README.md
├── pyproject.toml, uv.lock, .python-version   ← pinned environment
├── Branches/                                  ← the three benchmarks and shared code
│   ├── benchmark_*.py                         ← runner, client, parsing, cache, holdout, validation
│   ├── tier0_baselines.py                     ← Level-0 shortcut solutions
│   ├── tautomers/                             # Benchmark: tautomerism
│   │   ├── raw_data/
│   │   │   ├── dataset_NCI_tautomers.csv
│   │   │   ├── dataset_DrugBank_tautomers.csv
│   │   │   ├── dataset_AMES_tautomers(1).csv
│   │   │   ├── tautomers_merged.csv           ← the merged source dataset
│   │   │   └── merge_datasets.py
│   │   ├── benchmark/
│   │   │   ├── build_benchmark.py             ← generates benchmark.json
│   │   │   ├── run_benchmark.py               ← runs it through the OpenRouter API
│   │   │   ├── benchmark.json                 ← 15,000 samples (5k × 3 tasks)
│   │   │   ├── conf/                          ← Hydra configs (build.yaml, run.yaml, model/*.yaml)
│   │   │   └── results/
│   │   └── vector_db/                         ← pgvector for hard negatives
│   ├── chirality/                             # Benchmark: stereochemistry
│   │   ├── raw_data/
│   │   │   ├── generate_chiral_data.py        ← builds chiral/achiral pools from any SMILES dataset
│   │   │   ├── chiral_molecules.csv           ← 150k chiral molecules (ChEMBL)
│   │   │   └── achiral_molecules.csv          ← 446,721 achiral molecules (ChEMBL)
│   │   └── benchmark/
│   │       ├── build_benchmark.py, run_benchmark.py
│   │       ├── benchmark.json                 ← 20,000 samples (5k × 4 tasks)
│   │       ├── conf/
│   │       └── results/
│   └── charges/                               # Benchmark: partial charges
│       └── benchmark/
│           ├── build_benchmark.py, run_benchmark.py
│           ├── benchmark.json                 ← 20,000 samples (5k × 4 tasks)
│           ├── conf/
│           └── results/
├── scripts/                                   ← sweep, analyses, figures, tool harness
│   ├── run_sweep.py                           ← runs all benchmarks, writes the summary table
│   └── estimate_tokens.py                     ← token and cost estimate
├── cluster/                                   ← SLURM jobs, vLLM plugins, model configs
│   └── build_3m.slurm                         ← builds the fine-tuning shard
├── ml_baseline/                               ← Level-2 fingerprint classifiers
├── results/                                   ← summary tables, token budget
├── logs/                                      ← verification logs of cluster runs
└── tests/
```

---

## Benchmark 1: Tautomerism

**Data sources:** NCI, DrugBank, AMES. After structural canonicalisation, merging of
overlapping groups and removal of singletons, the current `tautomer-v4` pool holds about
148k groups. For enumeration the source groups are used only to pick the query: the full
ground truth is recomputed by the `RDKit TautomerEnumerator` of the version in `uv.lock`.
Incomplete enumerations and sets outside the range of 2–100 forms are discarded.

### Tasks

| Task | Type | N | Description |
|------|------|---|-------------|
| `tautomer_detection` | Yes/No | 5000 | Are two molecules tautomers? |
| `tautomer_multi_detection` | MCQ A–D | 5000 | Which of 4 options is a tautomer of the given molecule? |
| `tautomer_enumeration` | Generative | 5000 | List the full RDKit set of tautomers of a molecule |

#### Negative examples (`tautomer-v4`)

Tautomers are constitutional isomers, so the two molecules of a true pair always share the
molecular formula. While negatives were picked by ECFP4 similarity alone, the rule "same
formula → Yes" scored **88.9%** on detection and **76.2%** on MCQ with no chemistry at all.
Negatives and distractors now come from groups **with the same molecular formula**
(ranked by ECFP4 within the formula bucket). 93% of groups have such a "formula neighbour";
for the rest pgvector is used, and the way each one was picked is recorded in the
`pair_kind` / `distractor_kind` fields.

#### pgvector: the index for hard negatives

For the 7% of groups with no neighbour of the same molecular formula, the nearest molecules
are searched in pgvector. The index holds 1,403,515 ECFP4 fingerprints, one per row of
`tautomers_merged.csv`.

```bash
cd Branches/tautomers/vector_db
docker compose up -d                # first time
docker start vector_db-pgvector-1   # if the container already exists
uv run python populate.py           # ~1.4M fingerprints, once
```

The builder calls `fp_db.ping(source=cfg.input)` **before** generation: a database that is
unreachable, incomplete or built over a different source stops the build instead of quietly
downgrading every hard negative to a random molecule.

A non-empty table is not enough for that. `populate.py` inserts in batches, so an
interrupted run leaves a partial index that answers queries, passes a row-count check and
makes `populate.py` itself report "table already has N rows" on the next attempt. A
completed run therefore writes a record to `molecule_fps_build` **after the last batch**,
and `ping()` requires that record and a matching row count.

If the index was filled before this record existed, it does not need rebuilding:

```bash
uv run python populate.py --verify
```

The flag inserts nothing: it recomputes the fingerprints of the source CSV, compares the
count with the index and writes the completion record only if they match. `--clear`
together with `--verify` is rejected: `--clear` would truncate the index, leaving nothing
to verify, and recovering costs a full refill.

The row count falls short for another reason too: it says the run finished, not that the
index covers the pool the builder is about to query. So the SHA-256 of the source CSV is
written with the record, the builder passes its `input`, and `ping()` compares contents,
not paths: `populate.py` and the builder resolve paths relative to different directories.

#### Two definitions of "tautomer"

The three tautomer tasks are labelled by **two different RDKit procedures**, and they
disagree often enough to matter when reading results:

| Task | Source of the ground truth |
|------|----------------------------|
| `tautomer_detection` (Yes/No) | tautomer groups: Ambit-Tautomer structures grouped by their RDKit canonical form (`Canonicalize`, `raw_data/find_taut.py`); groups sharing a structure are merged (`merge_datasets.py`) |
| `tautomer_multi_detection` (pick 1 of 4) | the same tautomer groups |
| `tautomer_enumeration` (list them all) | the set `rdMolStandardize.TautomerEnumerator` builds from the query |

Measured on the released artifact: the enumerator links the molecules of a positive
detection pair for **92.8%** of pairs and reaches the key option for **92.3%** of MCQ
questions. Both directions count: the relation is not symmetric, and the order of molecules
within a pair is random. Of the remainder, for 96 detection pairs and 181 MCQ questions the
enumeration is cut off on at least one side, and the question cannot be resolved at all.
In the remaining 84 and 206, neither enumeration contains the other molecule. For 80 and
192 of them both enumerations reach a common form that RDKit picks as canonical for both,
but some RDKit transforms are irreversible, so the molecules do not convert into each other
directly. The groups were computed in March 2026 with an earlier RDKit version, and for the
last 4 and 14 pairs the canonical forms already differ in the current version (2026.03.5).

The practical consequence: a model that has learned the enumerator's rules (which the
enumeration task asks for explicitly) will disagree with 84 keys of the 2404 resolvable
detection pairs and with 206 of the 4819 resolvable MCQ questions — one in twenty-nine and
one in twenty-three — not from a lack of chemistry but because the definitions differ.
Counting the unresolvable cases as disagreements too, the bounds are 7.2% and 7.7%. The
groups were kept as the key for the recognition tasks: tautomerism is an equivalence
relation, and if two molecules convert into a common form, they are tautomers of each other.
Grouping accounts for that; enumeration from a single molecule does not.

In the other direction, a negative is rejected if the enumerator links the molecules
**in either direction** — the relation is not symmetric, so both sides are checked. The
committed artifact has zero such pairs out of 2500; for another 73 the enumeration is cut
off on both sides, and they rest on the grouping alone.

"Another group" does not yet mean "not a tautomer": groups and enumeration from the query
disagree at the boundary, and roughly one negative in four hundred turned out to be a pair
that the `tautomer_enumeration` task in the same artifact counts as tautomers. So the query
is enumerated once (`enumerate_rdkit_tautomers`, ~3.6 ms per sample), and candidates from
that set are rejected in both selection branches. A truncated enumeration returns `None`,
and the pair is left to the grouping.

Pairs are stored structurally in `pair_smiles` and shown in separate `<SMILES_1>` /
`<SMILES_2>` tags, so the dot inside a salt cannot be taken for the boundary between
molecules. Multi-fragment structures are also excluded from the pool.

### Answer format
```json
{"answer": "Yes"}          // binary
{"answer": "A"}            // mcq
{"smiles": ["s1", "s2"]}   // enumeration
```

### Running
```bash
# Step 1: merge the datasets (once)
uv run python raw_data/merge_datasets.py --output raw_data/tautomers_merged.csv

# Step 2: generate the benchmark
uv run python benchmark/build_benchmark.py \
  input=raw_data/tautomers_merged.csv \
  n_binary=5000 n_mcq=5000 n_enum=5000

# Step 3: run it
cd benchmark/
uv run python run_benchmark.py model=gpt4o output=results/gpt4o.json
```

---

## Benchmark 2: Stereochemistry

**Data source:** ChEMBL 36 (`chembl_36_chemreps.txt`)
**Data:** 150,000 chiral + 446,721 achiral molecules. For a reproducible prototype build,
the ECFP index of chiral candidates is limited to the first 30,000 rows (29,972 remain after
the filters); the achiral index holds a deterministic sample of 50,000 rows.

Pairs are stored structurally in `pair_smiles: [smiles_1, smiles_2]` and shown in separate
`<SMILES_1>` / `<SMILES_2>` tags, so the dot inside a salt cannot be mistaken for the
boundary between molecules.

### Tasks

| Task | Type | N (default) | Description |
|------|------|-------------|-------------|
| `chirality_enantiomer` | MCQ A/B/C | 5000 | Relationship of two molecules: enantiomers / diastereomers / different |
| `chirality_rs` | MCQ A/B/C | 5000 | Configuration of the stereocentre: R / S / none |
| `chirality_convert` | Generative | 5000 | Give the SMILES of the full enantiomer |
| `chirality_count` | Numeric | 5000 | How many stereocentres does the molecule have? SMILES **without** stereo tokens |

#### `chirality_enantiomer` — details
- **A)** Enantiomers — all centres inverted (R→S and S→R)
- **B)** Diastereomers — exactly one centre differs (≥2 centres)
- **C)** Structurally different — a structurally similar but different molecule
- Hard negatives: B — the same scaffold (Tanimoto = 1.0), C — ECFP4 similarity search
- **The reference molecule of all three classes is drawn from molecules with ≥2
  stereocentres.** For class C the partner is searched in the whole chiral pool, so 13.5%
  of those pairs contain a single-centre molecule; all of them also differ in the flat
  skeleton, which Level-0 already resolves, so this does not move the topology ceiling.
  A diastereomer needs at least two centres, so while class A was drawn from the whole
  pool, a model that sees only the 2D topology could rule out B for any molecule with one
  centre. That raised the "topology ceiling" to 82.9% against a true 66.7%

#### `chirality_rs` — details
- **A) R** / **B) S** / **C) No** — evenly split, ~⅓ each
- For C: real achiral molecules (no stereocentres), picked by ECFP4 similarity search

#### `chirality_count` — details
- **The SMILES is shown without stereochemistry**: every `@`/`@@` is removed. While they
  were present, counting `@` tokens scored 99.2% with no chemistry, i.e. the task measured
  counting characters in a string. The question is now about the molecular graph: which
  atoms carry four different substituents
- The ground truth is the number of centres RDKit considers stereogenic **in the same
  stereo-free structure** (`FindMolChiralCenters(includeUnassigned=True)`). For 0.2% of
  the pool this is fewer than the number of assigned centres — such centres become
  stereogenic only once their neighbours are configured — but all of them are removed by
  the perception-agreement filter below, so the artifact has none
- Molecules on which the legacy and the current RDKit implementations disagree about the
  number of potential centres (1.8% of the pool) are **excluded**. The legacy mode is
  documented as wrong for centres whose stereogenicity depends on their neighbours; the
  question asks "which atoms carry four different substituents", so a disputed molecule has
  no defensible key — a chemically correct model would be marked wrong. The validator checks
  the same agreement: recomputing the key the way the builder does would only prove that the
  two agree with each other
- Another 1.7% are excluded because RDKit sees a **non-tetrahedral** centre: stereogenic
  sulfoxide sulfur, phosphorus and bridgehead nitrogen carry three substituents and a lone
  pair, so counting them would contradict the question as asked
- Sampling is stratified by the same number of centres
- Answer: an exact integer

#### How many molecules each benchmark reads

`limit` in `conf/build.yaml` differs between the three benchmarks, and not by accident:

| Benchmark | `limit` | Why |
|-----------|---------|-----|
| stereochemistry | `30000` | The FP index for hard-negative search is built over the whole pool and is quadratic in it; at 150k the prototype would take hours to build. The 3M job passes `limit=null` explicitly |
| charges | `null` | Gasteiger charges are computed lazily and no index is built, so the full pool is cheap |
| tautomers | `null` | Its own molecule sample, read from `tautomers_merged.csv` |

The practical consequence: the 55k stereochemistry set is built from the first 30,000 rows
of `chiral_molecules.csv`, and the charge set from all 596,721 rows of both CSVs. The holdout
reserves structures across the whole pool, so the training shard overlaps with neither part.

#### Stereo perception mode

`FindMolChiralCenters` is called with an explicit `useLegacyImplementation=True`, and the
mode is recorded in every sample (`stereo_perception: rdkit.legacy`). RDKit's new CIP
labeller gives a different number of centres for some molecules and fails on large ring
systems, so the global default must not be inherited: it would change the whole ground
truth on the day RDKit switches it.

### Answer format
```json
{"answer": "A"}    // enantiomer, rs
{"smiles": "..."}  // convert
{"count": 3}       // count
```

### Running (Hydra)
```bash
cd Branches/chirality/

# Step 1: generate the data from ChEMBL
uv run python raw_data/generate_chiral_data.py \
  --input raw_data/chembl_36_chemreps.txt \
  --smiles_col canonical_smiles \
  --n_output 150000 --n_achiral 500000

# Step 2: generate the benchmark (deterministic sample of the first 30k rows)
cd benchmark/
uv run python build_benchmark.py

# Test with a row limit
uv run python build_benchmark.py limit=1000

# Step 3: run it (default model from conf/run.yaml)
uv run python run_benchmark.py

# Another model
uv run python run_benchmark.py model=gpt4o

# Test run (15 samples per task)
uv run python run_benchmark.py limit_per_task=15 output=results/test.json

# Sweep over several models
uv run python run_benchmark.py -m model=qwen3_235b,gpt4o
```

---

## Benchmark 3: Partial charges

**Data source:** ChEMBL 36 (the same `chiral_molecules.csv` + `achiral_molecules.csv` as the stereochemistry benchmark)
**Method:** Gasteiger–Marsili charges — RDKit `AllChem.ComputeGasteigerCharges` (deterministic, no quantum chemistry needed)

### Tasks

| Task | Type | N | Description |
|------|------|---|-------------|
| `charge_sign` | MCQ A/B | 5000 | Sign of the charge on the marked atom: Positive / Negative |
| `charge_comparison` | MCQ A–D | 5000 | Which of 4 atoms has the most negative charge? |
| `charge_ranking` | Ranking | 5000 | Order 4 atoms from most to least negative |
| `charge_acidic` | MCQ A–D (4 options) | 5000 | Which hydrogen is the most acidic (highest charge on H)? |

#### Task details
- **charge_sign**: the atom is drawn from a narrow band, `0.02 ≤ |q| ≤ 0.15`, and the signs
  are balanced **within each element**. The earlier version took the most positive and the
  most negative atom of the molecule, so the element symbol determined the answer in 99.9%
  of cases (O and N always negative, C almost always positive). The element now carries no
  information
- A molecule is dropped entirely if RDKit returns NaN or Inf for even one Gasteiger charge
- **charge_comparison**: 4 atoms **of the same element** with a charge spread > 0.15 and a
  gap of ≥ 0.05 to the second atom. With mixed elements, the rule "the most electronegative
  one" recovered the answer 72.3% of the time (chance 25%)
- **charge_ranking**: the same conditions, plus a gap of ≥ 0.02 between every adjacent pair
  of the full ranking; atoms are marked `[X:1]...[X:4]`
- **charge_acidic**: a molecule with at least 4 distinct H-donor atoms; the question uses the
  4 most acidic of them, so **every option is a real, marked atom**, and chance is a true
  25%. Earlier versions asked about as many donors as the molecule had: 90% of questions
  had two or three options, chance was 43.3%, and the runner parsed answers against a fixed
  `ABCD`, so a model naming a non-existent letter got an ordinary wrong answer instead of an
  unparsed one. The more acidic H is the one with the higher Gasteiger charge; the system
  prompt does not give a pKa ordering, because that order disagrees with the textbook one in
  about 37% of cases
- Balancing: A:B = 1:1 for binary tasks; positions of the correct answer are drawn from a
  shuffled, balanced multiset. The earlier round-robin `index % k` gave an exact balance but
  made the answer letter a function of the sample number — the published JSON effectively
  contained the key. All MCQ tasks now have four options, so chance is 25% everywhere, and
  `charge_acidic` is balanced exactly: A=B=C=D=1250

### Answer format
```json
{"answer": "A"}                  // sign, comparison, acidic
{"ranking": ["3","1","4","2"]}   // ranking (from most to least negative)
```

### Scoring
- `charge_sign`, `charge_comparison`, `charge_acidic`: exact match (accuracy)
- `charge_ranking`: exact match + **Kendall τ** (rank correlation, from -1 to 1)

### Running (Hydra)
```bash
cd Branches/charges/benchmark/

# Generate the benchmark (needs chirality/raw_data/*.csv)
uv run python build_benchmark.py

# Test with a limit
uv run python build_benchmark.py limit=500

# Run it on a model
uv run python run_benchmark.py

# Another model
uv run python run_benchmark.py model=gpt4o

# Test run (10 samples per task)
uv run python run_benchmark.py limit_per_task=10 output=results/test.json
```

---

## Data for the stereochemistry benchmark

Download ChEMBL 36:
```bash
# ~274 MB, tab-separated, column canonical_smiles
wget https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/chembl_36_chemreps.txt.gz
gunzip chembl_36_chemreps.txt.gz
```

Generate the dataset:
```bash
python generate_chiral_data.py \
  --input chembl_36_chemreps.txt \
  --smiles_col canonical_smiles \
  --n_output 150000 \
  --n_achiral 500000 \
  --output chiral_molecules.csv \
  --achiral_output achiral_molecules.csv
```

These `--n_output 150000` match the committed pool and cover the 55k set with a wide
margin. The 3M shard needs a considerably larger pool — see the table of requirements in
"Building the 3M shard".

---

## Building the 3M shard (SLURM)

```bash
mkdir -p logs          # SLURM opens --output before the script starts
sbatch cluster/build_3m.slurm
```

Submit from the repository root: the job takes it from `SLURM_SUBMIT_DIR`.

Environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `TRAIN_SEED` | `1337` | Seed of the training shard. **Not 42**: the builders are deterministic in the seed, and for five of the eleven tasks a small sample is a strict prefix of a large one, so reusing the evaluation seed would put the whole 55k eval set at the head of the 3M shard |
| `REGENERATE_POOL` | `0` | Rebuild the molecule pools from ChEMBL. Off by default: overwriting a pool makes everything built from it unreproducible. `generate_chiral_data.py` itself also refuses to overwrite existing CSVs without `--force` |
| `HOLDOUT` | `$REPO/Branches` | Path to the released eval artifacts whose structures are forbidden in the training shard. The directory is read as every `*/benchmark/benchmark.json` inside it |
| `N_CHIRALITY_PER_TASK` | `300000` | Questions for each of the four stereochemistry tasks. One value drives the pool capacity check, the build and the expected shard size in Step 5, so they cannot drift apart |
| `ACHIRAL_FP_LIMIT` | `200000` | Cap on the achiral FP index. It also limits the number of available "No" cases, so the capacity check accounts for it |

The job passes `limit=null` explicitly in the stereochemistry step (`conf/build.yaml` sets
`limit: 30000` so that the prototype reproduces without a 150k FP index), checks that
pgvector is reachable before starting and validates all three shards as its last step.

### Train / eval split

A different seed is not a split: the generators keep drawing from the same pools. Measured
on `chirality_convert` (eval seed 42, train seed 1337, one pool): 13.4% of eval prompts
landed in a 20k shard and 34.1% in a 50k one, verbatim and with the answer; the share grows
linearly with shard size. Leakage also happens without a repeated prompt: two members of
one tautomer group give an identical set of RDKit tautomers in 70% of cases, so a shard
covering all groups learns an eval answer under a different question.

So the unit of the split is the structure a question is about, not the sample.
`Branches/benchmark_holdout.py` collects from the released artifacts every SMILES the eval
shows the model or accepts as an answer (distractors included) and reduces it to a
stereo-free canonical skeleton without atom maps. The builders drop everything that matches
on this key from their pools:

* stereochemistry and charges — molecules (the pool is already deduplicated on the same key);
* tautomers — **whole groups**, not individual members.

The holdout is shared by all three benchmarks: stereochemistry and charges read the same
CSVs, so a structure hidden from one is reachable from the other. If a configured holdout
removed nothing, the build fails — that means the artifacts and the pool describe different
molecules (a wrong path, or a pool rebuilt after the eval set).

This is checked in two places: the capacity check counts capacity **after** subtracting the
holdout, and Step 5 recomputes the keys over the finished shard and fails if a single sample
reuses an eval structure. On a small control run (2400 stereochemistry samples), 44.8% of
samples use an eval structure without the split, and 0% with it.

The value `holdout: null` in `conf/build.yaml` reproduces the eval set itself and leaves the
committed 55k byte-identical.

### Molecule pool requirements

The capacity check counts not CSV rows but the slices of the pool each task actually draws
from, and fails **before** the FP indexes are built, naming the specific bottleneck. For `N`
questions per stereochemistry task you need:

| Pool slice | Needed | Consumed by |
|------------|-------:|-------------|
| chiral molecules in total | `N` | `chirality_convert`, `chirality_count` |
| single-centre | `2N/3` | classes R and S in `chirality_rs` |
| with ≥2 centres | `N/3` | classes A/B/C in `chirality_enantiomer` |
| achiral **in the FP index** (`min(pool, ACHIRAL_FP_LIMIT)`) | `N/3` | class No in `chirality_rs` |

About 46% of the ChEMBL sample are single-centre molecules, so they are the binding
constraint in practice: the total pool must be about `1.45 × N`.

**The committed pool (150,000 molecules, 69,355 of them single-centre) supports at most
~100,000 questions per task**, i.e. a ~400k stereochemistry shard instead of 1.2M. For the
default `N_CHIRALITY_PER_TASK=300000` the pool must be rebuilt from ChEMBL with
`REGENERATE_POOL=1` (the job will ask for `--n_output 800000`); the file
`chembl_36_chemreps.txt` (~760 MB unpacked) is not committed to the repository — download
it as described above. Or lower `N_CHIRALITY_PER_TASK` to fit the pool you have.

---

## API and configuration

All three benchmarks use the OpenRouter API (or any OpenAI-compatible endpoint).

```bash
# .env in the benchmark/ folder
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1  # optional, this is the default
```

### Model configs (Hydra)

The main parameters are in `conf/run.yaml` and `conf/build.yaml`.
Models are in `conf/model/*.yaml`. To add a new model:

```yaml
# conf/model/my_model.yaml
name: provider/model-name   # the model id at the endpoint
name_safe: my_model         # used in result file names
```

Run: `python run_benchmark.py model=my_model`

### run_benchmark parameters (all three benchmarks use Hydra)

The runners use Hydra, not argparse: parameters are passed as `key=value`.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Config name from `conf/model/*.yaml` | `qwen3_235b` |
| `temperature` | Temperature | `0.0` |
| `limit_per_task` | Samples per task | all |
| `limit` | Total sample limit | all |
| `task` | Task filter | all |
| `delay` | Pause between requests, s | `0.3` |
| `no_correction` | Disable the second request on a parse failure | `false` |

```bash
uv run python run_benchmark.py model=gpt4o limit_per_task=50 task=charge_sign
```

### Cache and resume
A crashed job loses no results:
- Every answer is written to `results/*.jsonl` immediately (flushed after each one)
- A rerun with the same `output` skips the samples already computed
- On completion the `.jsonl` is converted into the final `.json`

---

## Baselines

Every task has three levels of baselines.

### Level 0 — shortcut solution (a rule with no chemistry)

`Branches/tier0_baselines.py` holds one rule per task — three to ten lines, no training and
no API calls. Each rule tries to get the answer from a surface feature: the molecular
formula, the element symbol, the number of `@` tokens in the string.

```bash
uv run python Branches/tier0_baselines.py            # table
uv run python Branches/tier0_baselines.py --json t.json
```

The point is that schema validation would not catch such a failure: the artifact stays
valid, while the task stops measuring what it claims to. The script returns a non-zero code
if a rule exceeds its threshold, and the same threshold is checked by the test
`test_no_task_is_solvable_by_a_rule_that_does_no_chemistry`.

What this layer found and fixed:

| Task | Rule | Before | After | Chance |
|------|------|-------:|------:|-------:|
| `charge_sign` | element symbol | 99.9% | 50.0% | 50% |
| `charge_comparison` | the most electronegative element | 72.3% | 25.0% | 25% |
| `charge_ranking` | sort by electronegativity | τ 0.725 | τ -0.006 | τ 0 |
| `tautomer_detection` | same molecular formula | 88.9% | 53.4% | 50% |
| `tautomer_multi_detection` | same molecular formula | 76.2% | 30.0% | 25% |
| `chirality_count` | count `@` tokens → majority answer | 99.2% | 21.6% | — |

`chirality_rs` is left out of this table on purpose: its Level-0 is high but below its
threshold, and the layer never flagged it. `tier0_baselines.py` prints the current value.

Four tasks are solvable by a surface rule **by their nature**; this is not a defect of the
data but a property of the task. Their Level-0 is still measured and should be quoted next
to a model's result:

| Task | Rule | Level-0 |
|------|------|-------:|
| `chirality_convert` | swap `@` ↔ `@@` in the string | 100.0% |
| `tautomer_enumeration` | answer with the input itself | Jaccard 0.29 / F1 0.42 |
| `chirality_enantiomer` | invert every tag of the first string: matches the second → A, matches it without tags → B, otherwise C | 95.6% |
| `charge_acidic` | donor element, O > N > S, first option on a tie | 76.3% |

In `chirality_enantiomer` the partner is built by inverting the tags of the canonical
string, so comparing the two strings almost always gives the class; the earlier rule based
on 2D topology gave 82.9% → 66.7%. In `charge_acidic` Gasteiger gives the hydrogen of O–H a
larger charge than N–H and S–H, so the donor element answers about three questions in four;
the earlier rule based on the pKa order (0.710 → 0.632) used chemistry and was replaced.
Neither task is under the `MAX_SHORTCUT_ACCURACY` limits, and `chirality_enantiomer` is
excluded from the skill aggregate in `scripts/trend_analysis.py`, like `chirality_convert`.

`scripts/run_sweep.py` prints a `tier-0 (no chemistry)` row under the model table, so that
a model's result cannot be read without this reference (switch it off with `--no_tier0`).

### Provenance of the numbers in the results table

Model runs are in `Branches/*/benchmark/results/*ppt.json` and **tracked by git**: they are
the evidence behind the tables in the paper. Raw answer caches (`*.jsonl`) are not
committed — they can be rebuilt and are large.

`scripts/run_sweep.py` accepts a result file only if it carries the `summary.coverage`
block and every record's `sample_fingerprint` — a hash of the `sample_id`, the task and the
question text — matches the current artifact. `sample_id` values are positional and get
reused when an artifact is rebuilt, so `charge_sign.test.7` can name a different question in
a different artifact version; the fingerprint keeps an answer to another version of a
question from being accepted silently. A few early files predate `summary.coverage` (for
example `deepseek_r1_100ppt.json` and `gemini_15_pro_100ppt.json`); `run_sweep.py` rejects
them and prints the reason.

### Level 1 — a random classifier (lower bound)

All MCQ tasks are class-balanced, so the expected accuracy of a random answer is $1/k$:

| Task type | Classes (*k*) | Random | Majority | Minority |
|-----------|:---:|:---:|:---:|:---:|
| Binary (A, D, G, H) | 2 | 0.50 | 0.50 | 0.50 |
| Three-option (E, F) | 3 | 0.33 | 0.33 | 0.33 |
| Four-option (B, C) | 4 | 0.25 | 0.25 | 0.25 |

A model that does not exceed Level 1 cannot be told apart from random guessing.

### Level 2 — fingerprint classifier: Morgan fingerprints + LightGBM / XGBoost (topology ceiling)

The classifiers are trained on 2048-bit Morgan fingerprints (radius = 2). A Morgan
fingerprint encodes **only the 2D topology** of the molecular graph — it does not see the
stereo tokens `@`, `@@`, `/`, `\` in a SMILES.

Bold marks the better of the two classifiers in each row.

| ID | Task | *k* | Random | Majority | LGB | XGB |
|----|------|:---:|:------:|:--------:|:---:|:---:|
| A | charge\_sign | 2 | 0.495 | 0.500 | 0.968 | **0.970** |
| B | charge\_comparison | 4 | 0.250 | 0.250 | 0.917 | **0.925** |
| C | charge\_ranking (top atom) | 4 | 0.254 | 0.254 | 0.915 | **0.919** |
| D | has\_stereocenter | 2 | 0.509 | 0.500 | **0.977** | 0.976 |
| E | chirality\_rs | 3 | 0.338 | 0.334 | 0.664 | **0.677** |
| F | chirality\_enantiomer | 3 | 0.344 | 0.334 | 0.644 | **0.650** |
| G | tautomer\_detection | 2 | 0.489 | 0.500 | 0.733 | **0.743** |
| H | tautomer\_count (≤3/>3) | 2 | 0.493 | 0.500 | 0.722 | **0.733** |

### What the baseline shows

**Charge tasks (A–C) and the presence of a stereocentre (D):** the fingerprint classifier
reaches 92–98%. A Gasteiger charge is almost fixed by the atoms within two bonds, which an
atom-centred fingerprint encodes, so these tasks are solvable from 2D topology alone. The
models evaluated in the paper stay below it on the charge tasks: the best reaches 93% on
`charge_sign` against 97%, and 77% on `charge_comparison` against 92.5%.

**Stereochemistry tasks (E, F):** the fingerprint classifier stops at 65–68% against a
chance level of 33%, because it does not see `@` or `@@`: it can tell whether a molecule has
a stereocentre and whether two molecules share a skeleton, but not whether a centre is R or
S, or whether two stereoisomers are enantiomers or diastereomers. Reading the stereo tag
does not get a model much further either:

- On `chirality_rs`, a model that is right on every molecule without a centre and on half
  of the others scores 66.7%, which is where both the shortcut solution and the fingerprint
  classifier stop. In the paper only Grok-4.6 (95%) and Claude Opus 5.5 (98%) are above it.
  GPT-5.6-Luna (59%) follows the configuration with the sign inverted by a wrong convention,
  and for the other seven models the answer does not depend on the true configuration.
- On `chirality_enantiomer`, no model is above the shortcut solution, which only compares
  the stereo tags of the two strings (95.6% on all questions, 92% on the first 100). The
  answers of the locally served models follow that rule even where it fails. Claude Opus 5.5
  is level with it (99 of its 100 questions) but is right on 7 of the 8 where the rule fails.

```bash
# Run the ML baseline (all 8 tasks, ~10 min on CPU)
uv run python ml_baseline/run_ml.py --limit 5000
# Results: ml_baseline/results/summary.json, tsne_*.png, errors_*.csv
```

---

## Technical details

- **RDKit** — SMILES canonicalisation, stereochemistry, ECFP4 fingerprints
- **ECFP4 / Tanimoto** — hard-negative mining: for tautomers through pgvector
  (`vector_db: true` by default; the builder fails if the database is unreachable),
  for stereochemistry in memory
- **temperature=0.0** — deterministic answers
- **JSON mode** — `response_format: json_object` for every request
- **Correction request** — on a parse failure, a second request with a format hint
- **parse_source** — every answer is marked with how it was extracted (`json` / `tag` /
  `fallback`). The free fallback "last letter A–D" now looks only at the tail of the answer
  and ignores lines like `A) ...`, so restating the options no longer counts as an answer.
  The number of such extractions is shown in `summary.coverage.low_confidence_parses`
- **Hydra** — configuration through YAML + CLI overrides
- Few-shot examples are built into every prompt

## Licence

The MIT licence (file `LICENSE`) covers the code only. The data have their own licences,
which follow the terms of their sources:

- **Stereochemistry and charges** (`Branches/chirality/benchmark/`, `Branches/charges/benchmark/`,
  evaluation and fine-tuning sets) — CC BY-SA 4.0. The molecules come from ChEMBL 36, which
  is distributed under CC BY-SA 3.0 and requires the same licence for derived data.
- **Tautomers** (`Branches/tautomers/benchmark/`, evaluation and fine-tuning sets) —
  CC BY-NC-SA 4.0. Part of the groups comes from DrugBank (through the datasets of
  Kochev et al. 2013), and DrugBank is distributed under CC BY-NC 4.0, i.e. for
  non-commercial use only.
