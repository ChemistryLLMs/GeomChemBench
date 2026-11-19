"""
Build tautomer benchmark JSON for LLM evaluation.

Reads the pre-merged dataset (tautomers_merged.csv) produced by merge_datasets.py.

Tasks:
  - tautomer_detection      : Are these two molecules tautomers? (Yes/No)
  - tautomer_multi_detection         : Which of 4 choices is a tautomer? (A/B/C/D)
  - tautomer_enumeration : List all tautomers of this molecule

Negatives and distractors carry the *same molecular formula* as the query
whenever the pool allows it. Tautomers are constitutional isomers, so without
that constraint "same formula -> Yes" alone answered 88.9% of the detection
task and 76.2% of the MCQ task, and neither number required any chemistry.

Output format mirrors ChemBench style with <SMILES> / <ANSWER> tags.

Usage:
  # Step 1 — merge source datasets (run once):
  python ../raw_data/merge_datasets.py --output ../raw_data/tautomers_merged.csv

  # Step 2 — build benchmark:
  python build_benchmark.py
  python build_benchmark.py n_binary=2000 n_mcq=2000 n_enum=1000
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from rdkit import Chem, rdBase
from rdkit.Chem import DataStructs, rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_holdout import (  # noqa: E402
    drop_reserved_groups,
    load_reserved_skeletons,
    require_effective_holdout,
    skeleton_key,
)
from benchmark_sampling import balanced_positions, place_answer  # noqa: E402
from benchmark_validation import (  # noqa: E402
    TAUTOMER_ENUMERATOR_MAX_TAUTOMERS,
    TAUTOMER_ENUMERATOR_MAX_TRANSFORMS,
    TAUTOMER_ENUMERATOR_NAME,
    TAUTOMER_SCHEMA_VERSION,
    canonical_smiles,
    enumerate_rdkit_tautomers,
    molecular_formula,
    require_exact_sample_count,
    validate_tautomer_benchmark,
)

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

# Ranking every group that shares a formula would be unbounded work for common
# formulas; a deterministic sample of this many keeps builds linear.
MAX_FORMULA_CANDIDATE_GROUPS = 200

# optional pgvector similarity search
_fp_db = None


def _load_fp_db():
    global _fp_db
    if _fp_db is None:
        sys.path.insert(0, str(Path(__file__).parent.parent / "vector_db"))
        import fp_db as _mod

        _fp_db = _mod
    return _fp_db


_FP_CACHE: dict[str, object] = {}


def _fingerprint(smiles: str):
    """Cached ECFP4 fingerprint, or None for unparseable SMILES."""
    if smiles not in _FP_CACHE:
        mol = Chem.MolFromSmiles(smiles)
        _FP_CACHE[smiles] = _FP_GEN.GetFingerprint(mol) if mol else None
    return _FP_CACHE[smiles]


def _rank_groups_by_similarity(
    query_smiles: str, candidate_groups: list[int], groups: dict
) -> list[int]:
    """Order candidate groups by ECFP4 Tanimoto between representative structures.

    Ranking uses each group's first structure rather than all of them, so the
    cache holds one fingerprint per group plus one per distinct query, not one
    per structure in the pool; the structure actually handed to the benchmark
    is drawn from the chosen group afterwards.
    """
    query_fp = _fingerprint(query_smiles)
    if query_fp is None:
        return candidate_groups
    scored = []
    for group_id in candidate_groups:
        candidate_fp = _fingerprint(groups[group_id]["smiles"][0])
        if candidate_fp is None:
            continue
        scored.append((DataStructs.TanimotoSimilarity(query_fp, candidate_fp), group_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [group_id for _, group_id in scored]


_ENUMERATION_CACHE: dict[str, list[str] | None] = {}


def _cached_enumeration(smiles: str) -> list[str] | None:
    """Memoised ``enumerate_rdkit_tautomers``; the builders revisit molecules."""
    if smiles not in _ENUMERATION_CACHE:
        _ENUMERATION_CACHE[smiles] = enumerate_rdkit_tautomers(smiles)
    return _ENUMERATION_CACHE[smiles]


def hard_negatives(
    query_smiles: str,
    own_group: int,
    groups: dict,
    formula_index: dict[str, list[int]],
    rng: random.Random,
    n: int,
    use_vector_db: bool,
    reserved: set[str] | None = None,
) -> tuple[list[str], str]:
    """Return up to n molecules that are *not* tautomers of the query.

    Preference order:
      1. same molecular formula, different tautomer group, ECFP4-closest first
      2. ECFP4-closest overall (pgvector), for the ~7% of groups whose formula
         no other group shares

    The second element records how the batch was filled, so the artifact can be
    audited for formula leakage instead of being trusted. It is deliberately
    conservative rather than exact: ``formula_matched`` means *every* molecule
    returned came from branch 1, while ``similarity_only`` means at least one
    came from branch 2 and the rest may still be formula-matched. A batch is
    therefore never labelled cleaner than it is, which is the direction that
    matters for an audit. For the binary task ``n`` is 1, so the label is exact.
    """
    excluded = set(groups[own_group]["smiles"])
    # "A different curated group" is not the same as "not a tautomer": the
    # curated groups and the RDKit enumerator disagree at the margin, and about
    # one negative in four hundred was a pair that this artifact's own
    # enumeration task treats as tautomers.
    #
    # The enumerator is not symmetric -- CC1=NC(=N)CC(c2cccnc2)=N1 enumerates to
    # one form, while its own tautomer C=C1NC(=N)C=C(c2cccnc2)N1 enumerates to
    # nine including the first -- so the query's set is only half the check.
    # The reverse direction is tested for every candidate that survives the
    # cheaper filters, so a sample costs n + 1 enumerations on the ordinary
    # path and more when candidates keep being rejected. Results are memoised
    # across calls, which matters for the multi-pass builders: they revisit the
    # same groups, and a query whose candidates all fail is retried once per
    # ordered pair of its group.
    # Neither direction covers a pair whose enumeration truncates (3.6% of
    # queries): those fall back to the curated grouping.
    query_canonical = canonical_smiles(query_smiles)
    enumerated = _cached_enumeration(query_smiles)
    if enumerated:
        excluded.update(enumerated)
    picked: list[str] = []

    def add(candidate: str) -> bool:
        canonical = canonical_smiles(candidate)
        if not canonical or canonical in excluded or canonical in picked:
            return False
        # Dropping the reserved groups from ``groups`` does not reach the
        # pgvector index: it is built once from the unfiltered source pool, so a
        # nearest-neighbour hit can still be a structure the evaluation set
        # uses. Every candidate passes through here, whichever branch found it.
        # Checked before the enumeration below, which costs a thousand times
        # more.
        if reserved and skeleton_key(canonical) in reserved:
            return False
        reverse = _cached_enumeration(canonical)
        if reverse and query_canonical in set(reverse):
            excluded.add(canonical)
            return False
        picked.append(canonical)
        return True

    formula = molecular_formula(query_smiles)
    candidate_groups = [
        group_id
        for group_id in formula_index.get(formula, ())
        if group_id != own_group and group_id in groups
    ]
    if len(candidate_groups) > MAX_FORMULA_CANDIDATE_GROUPS:
        candidate_groups = rng.sample(candidate_groups, MAX_FORMULA_CANDIDATE_GROUPS)

    for group_id in _rank_groups_by_similarity(query_smiles, candidate_groups, groups):
        if len(picked) >= n:
            break
        add(rng.choice(groups[group_id]["smiles"]))

    n_formula_matched = len(picked)
    if n_formula_matched >= n:
        return picked[:n], "formula_matched"

    if use_vector_db:
        db = _load_fp_db()
        try:
            hits = db.query_similar(query_smiles, own_group=own_group, n=n * 4)
        except Exception as error:  # a live DB that fails mid-build must be loud
            raise RuntimeError(f"pgvector query failed for {query_smiles!r}") from error
        for hit in hits:
            if len(picked) >= n:
                break
            add(hit["smiles"])

    kind = "formula_matched" if len(picked) == n_formula_matched else "similarity_only"
    return picked[:n], kind


def load_groups(input_path: Path) -> tuple[dict, dict[str, list[int]]]:
    """
    Read tautomers_merged.csv and return:
        groups:        { tautomer_group_id -> {"smiles": [...], "sources": str} }
        formula_index: { molecular_formula -> [tautomer_group_id, ...] }

    Only groups with >= 2 SMILES are included (guaranteed by merge_datasets.py,
    but we check anyway). Multi-fragment SMILES are dropped: the enumeration
    ground truth is stored dot-joined, so a salt inside one structure would be
    indistinguishable from the separator between two.
    """
    df = pd.read_csv(input_path)

    raw_groups = {}
    for grp_id, sub in df.groupby("tautomer_group"):
        smiles = []
        seen: set[str] = set()
        for raw_smiles in sub["smiles"].dropna():
            canonical = canonical_smiles(raw_smiles)
            if canonical and "." not in canonical and canonical not in seen:
                seen.add(canonical)
                smiles.append(canonical)
        sources = sub["sources"].iloc[0] if "sources" in sub.columns else "unknown"
        if smiles:
            raw_groups[int(grp_id)] = {
                "smiles": smiles,
                "sources": sources,
            }

    # Canonicalization can reveal that nominally different source groups share
    # a molecular structure. Merge those connected components; otherwise a
    # molecule from the overlapping group could become a false negative.
    parent = {group_id: group_id for group_id in raw_groups}

    def find(group_id: int) -> int:
        while parent[group_id] != group_id:
            parent[group_id] = parent[parent[group_id]]
            group_id = parent[group_id]
        return group_id

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        keep, merge = sorted((left_root, right_root))
        parent[merge] = keep

    structure_owner: dict[str, int] = {}
    for group_id, info in raw_groups.items():
        for smiles in info["smiles"]:
            owner = structure_owner.setdefault(smiles, group_id)
            union(group_id, owner)

    merged: dict[int, dict] = {}
    for group_id, info in raw_groups.items():
        root = find(group_id)
        target = merged.setdefault(root, {"smiles": [], "sources": set()})
        target["smiles"].extend(info["smiles"])
        target["sources"].update(str(info["sources"]).split(","))

    groups = {}
    for group_id, info in merged.items():
        smiles = list(dict.fromkeys(info["smiles"]))
        if len(smiles) >= 2:
            groups[group_id] = {
                "smiles": smiles,
                "sources": ",".join(sorted(source for source in info["sources"] if source)),
            }

    # Tautomers share a molecular formula by definition, so a group whose
    # members disagree is source noise rather than a tautomer set. Indexing it
    # under the formula of its first structure would let a "formula-matched"
    # negative silently carry a different formula, which is exactly the
    # shortcut the constraint exists to remove — so such groups are left out
    # of the index and simply never serve as negatives.
    formula_index: dict[str, list[int]] = defaultdict(list)
    inconsistent = 0
    for group_id, info in groups.items():
        formulas = {molecular_formula(smiles) for smiles in info["smiles"]}
        if len(formulas) != 1:
            inconsistent += 1
            continue
        formula = formulas.pop()
        if formula:
            formula_index[formula].append(group_id)
    if inconsistent:
        print(f"  Groups with inconsistent formulas (excluded from index): {inconsistent:,}")
    return groups, dict(formula_index)


def sample_record(
    sample_id,
    task,
    input_text,
    output_text,
    raw_input,
    raw_output,
    in_tag,
    out_tag,
    sources,
    group_id,
    **extra,
) -> dict:
    return {
        "schema_version": TAUTOMER_SCHEMA_VERSION,
        "sample_id": sample_id,
        "task": task,
        "split": "test",
        "input": input_text,
        "output": output_text,
        "raw_input": raw_input,
        "raw_output": raw_output,
        "input_core_tag_left": f"<{in_tag}>",
        "input_core_tag_right": f"</{in_tag}>",
        "output_core_tag_left": f"<{out_tag}>",
        "output_core_tag_right": f"</{out_tag}>",
        "target": None,
        "sources": sources,
        "tautomer_group": group_id,
        **extra,
    }


# Every molecule in these examples must be a distinct structure sharing the
# example's molecular formula, matching how the real items are constructed. A
# negative written as two spellings of one molecule (CCO / OCC) teaches
# "identical -> No" instead of "isomer but not a tautomer -> No", and a
# distractor that canonicalizes to the query (C=CO for OC=C) is the very thing
# validate_tautomer_benchmark rejects in a real sample.
FEW_SHOT_BINARY = (
    "Examples (for format reference only):\n"
    '  <SMILES_1> OC=C </SMILES_1> <SMILES_2> CC=O </SMILES_2> → {"answer": "Yes"}'
    "  (vinyl alcohol / acetaldehyde)\n"
    '  <SMILES_1> CCO </SMILES_1> <SMILES_2> COC </SMILES_2> → {"answer": "No"}'
    "  (ethanol / dimethyl ether: same formula, but no proton shift relates them)\n"
    "Now answer the question below.\n\n"
)

## All four choices are C3H6O; only A is reachable from the query by a proton
## shift (propanal, allyl alcohol and oxetane are isomers, not tautomers).
FEW_SHOT_MCQ = (
    "Example (for format reference only):\n"
    "  Which of the following is a tautomer of <SMILES> CC(=C)O </SMILES>?\n"
    "  A) CC(C)=O\n"
    "  B) CCC=O\n"
    "  C) C=CCO\n"
    "  D) C1COC1\n"
    '  → {"answer": "A"}\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_ENUM = (
    "Example (for format reference only):\n"
    "  List all tautomers generated by the standard RDKit TautomerEnumerator rules "
    "for <SMILES> OC=C </SMILES>. Include the input itself.\n"
    '  → {"smiles": ["OC=C", "CC=O"]}\n'
    "Now answer the question below.\n\n"
)


def build_binary(
    groups: dict,
    formula_index: dict[str, list[int]],
    n_samples: int,
    seed: int,
    use_vector_db: bool = False,
    reserved: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed)

    all_keys = list(groups.keys())

    n_pos = n_samples // 2
    n_neg = n_samples - n_pos

    ## positive pairs — two tautomers from the same group
    rng.shuffle(all_keys)
    pos_pairs = []
    attempted_pos: set[tuple[int, str, str]] = set()

    def add_positive(key: int, first: str, second: str) -> bool:
        """Take one unordered pair from a group, at most once."""
        pair = (key, *sorted((first, second)))
        if pair in attempted_pos:
            return False
        attempted_pos.add(pair)
        pos_pairs.append((first, second, key, "Yes", "same_group"))
        return True

    for key in all_keys:
        if len(pos_pairs) >= n_pos:
            break
        first, second = rng.sample(groups[key]["smiles"], 2)
        add_positive(key, first, second)

    # The first pass preserves the historical one-pair-per-group artifact. A
    # training shard asks for more pairs than there are groups -- and the
    # holdout removes a fifth of them -- so later passes take a different pair
    # from each group, as build_mcq and build_enumeration already do.
    while len(pos_pairs) < n_pos:
        before = len(pos_pairs)
        round_keys = list(all_keys)
        rng.shuffle(round_keys)
        for key in round_keys:
            if len(pos_pairs) >= n_pos:
                break
            smiles = groups[key]["smiles"]
            candidates = [
                (first, second)
                for index, first in enumerate(smiles)
                for second in smiles[index + 1 :]
                if (key, *sorted((first, second))) not in attempted_pos
            ]
            if candidates:
                add_positive(key, *rng.choice(candidates))
        if len(pos_pairs) == before:
            break

    ## negative pairs — same molecular formula, different tautomer group
    neg_pairs = []
    attempted_neg: set[tuple[int, str]] = set()
    seen_neg_pairs: set[tuple[str, str]] = set()

    def add_negative(key: int, mol1: str) -> bool:
        attempted_neg.add((key, mol1))
        similar, kind = hard_negatives(
            mol1,
            key,
            groups,
            formula_index,
            rng,
            n=1,
            use_vector_db=use_vector_db,
            reserved=reserved,
        )
        if not similar:
            return False
        # Two negatives can meet in the middle -- x paired with y from one
        # group, y paired with x from the other -- which is the same question
        # asked twice with the molecules swapped.
        pair = (mol1, similar[0]) if mol1 <= similar[0] else (similar[0], mol1)
        if pair in seen_neg_pairs:
            return False
        seen_neg_pairs.add(pair)
        neg_pairs.append((mol1, similar[0], key, "No", kind))
        return True

    rng.shuffle(all_keys)
    for key in all_keys:
        if len(neg_pairs) >= n_neg:
            break
        add_negative(key, rng.choice(groups[key]["smiles"]))

    while len(neg_pairs) < n_neg:
        before = len(neg_pairs)
        round_keys = list(all_keys)
        rng.shuffle(round_keys)
        for key in round_keys:
            if len(neg_pairs) >= n_neg:
                break
            candidates = [
                smiles for smiles in groups[key]["smiles"] if (key, smiles) not in attempted_neg
            ]
            rng.shuffle(candidates)
            for mol1 in candidates:
                if add_negative(key, mol1):
                    break
        if len(neg_pairs) == before:
            break

    all_pairs = pos_pairs + neg_pairs
    rng.shuffle(all_pairs)

    return [
        sample_record(
            sample_id=f"tautomer_detection.test.{i + 1}",
            task="tautomer_detection",
            input_text=(
                f"{FEW_SHOT_BINARY}"
                f"Are the following two molecules tautomers of each other? "
                f"<SMILES_1> {mol1} </SMILES_1> <SMILES_2> {mol2} </SMILES_2> "
                f'Respond with JSON only: {{"answer": "Yes"}} or {{"answer": "No"}}'
            ),
            output_text=f"The answer is <ANSWER> {label} </ANSWER>.",
            raw_input=json.dumps([mol1, mol2]),
            raw_output=label,
            in_tag="SMILES",
            out_tag="ANSWER",
            sources=groups[key]["sources"],
            group_id=key,
            pair_smiles=[mol1, mol2],
            pair_kind=kind,
        )
        for i, (mol1, mol2, key, label, kind) in enumerate(all_pairs)
    ]


def build_mcq(
    groups: dict,
    formula_index: dict[str, list[int]],
    n_samples: int,
    seed: int,
    use_vector_db: bool = False,
    reserved: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed)

    eligible = [k for k in groups if len(groups[k]["smiles"]) >= 2]
    rng.shuffle(eligible)
    ## Balanced but unpredictable answer letters: a plain index % 4 round-robin
    ## turns sample_id into the answer key.
    positions = balanced_positions(n_samples, 4, rng)
    results = []
    attempted_pairs: set[tuple[int, str, str]] = set()

    def add_sample(key: int, input_smi: str, correct_smi: str) -> bool:
        """Build one unique query/answer pair, returning whether it was usable."""
        attempted_pairs.add((key, input_smi, correct_smi))
        info = groups[key]

        distractors, kind = hard_negatives(
            input_smi,
            key,
            groups,
            formula_index,
            rng,
            n=3,
            use_vector_db=use_vector_db,
            reserved=reserved,
        )
        if len(distractors) < 3:
            return False

        target_pos = positions[len(results)]
        rng.shuffle(distractors)
        choices_list = place_answer(distractors[:3], correct_smi, target_pos)
        labels = ["A", "B", "C", "D"]
        choices = {labels[j]: choices_list[j] for j in range(4)}
        correct_lbl = labels[target_pos]
        choices_text = "\n".join(f"{label}) {value}" for label, value in choices.items())

        results.append(
            sample_record(
                sample_id=f"tautomer_multi_detection.test.{len(results) + 1}",
                task="tautomer_multi_detection",
                input_text=(
                    f"{FEW_SHOT_MCQ}"
                    f"Which of the following is a tautomer of "
                    f"<SMILES> {input_smi} </SMILES>?\n"
                    f"{choices_text}\n"
                    f'Respond with JSON only: {{"answer": "A"}}, {{"answer": "B"}}, '
                    f'{{"answer": "C"}} or {{"answer": "D"}}'
                ),
                output_text=f"The answer is <ANSWER> {correct_lbl} </ANSWER>.",
                raw_input=input_smi,
                raw_output=correct_lbl,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=info["sources"],
                group_id=key,
                choices=choices,
                distractor_kind=kind,
            )
        )
        return True

    # The first pass preserves the historical one-sample-per-group artifact.
    # Large training shards may request more questions than there are groups;
    # subsequent passes use different ordered query/answer pairs from each group.
    for key in eligible:
        if len(results) >= n_samples:
            break
        smiles = groups[key]["smiles"]
        input_smi, correct_smi = rng.sample(smiles, 2)
        add_sample(key, input_smi, correct_smi)

    while len(results) < n_samples:
        before = len(results)
        round_keys = list(eligible)
        rng.shuffle(round_keys)
        for key in round_keys:
            if len(results) >= n_samples:
                break
            smiles = groups[key]["smiles"]
            candidates = [
                (query, answer)
                for query in smiles
                for answer in smiles
                if query != answer and (key, query, answer) not in attempted_pairs
            ]
            rng.shuffle(candidates)
            for input_smi, correct_smi in candidates:
                if add_sample(key, input_smi, correct_smi):
                    break
        if len(results) == before:
            break

    return results


def build_enumeration(
    groups: dict,
    n_samples: int,
    min_taut: int,
    max_taut: int,
    seed: int,
    reserved: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed)

    # Source group size is a cheap pre-filter; the final inclusion criterion is
    # still the independently enumerated RDKit target size below.
    eligible = [k for k, info in groups.items() if min_taut <= len(info["smiles"]) <= max_taut]
    rng.shuffle(eligible)

    results = []
    attempted_inputs: set[tuple[int, str]] = set()

    def add_sample(key: int, input_smi: str) -> bool:
        attempted_inputs.add((key, input_smi))
        info = groups[key]
        gt_smiles = enumerate_rdkit_tautomers(input_smi)
        if gt_smiles is None or not min_taut <= len(gt_smiles) <= max_taut:
            return False
        # Dot-joined ground truth only round-trips for single-fragment structures.
        if any("." in tautomer for tautomer in gt_smiles):
            return False
        # The answer set is enumerated by RDKit rather than taken from the
        # group, so dropping reserved groups does not keep evaluation
        # structures out of it: a sibling of a reserved molecule can enumerate
        # straight onto it.
        if reserved and any(skeleton_key(tautomer) in reserved for tautomer in gt_smiles):
            return False

        results.append(
            sample_record(
                sample_id=f"tautomer_enum.test.{len(results) + 1}",
                task="tautomer_enumeration",
                input_text=(
                    f"{FEW_SHOT_ENUM}"
                    f"List all tautomers generated by the standard RDKit "
                    f"TautomerEnumerator rules for the following molecule. "
                    f"Include the input molecule itself. "
                    f"<SMILES> {input_smi} </SMILES> "
                    f'Respond with JSON only: {{"smiles": ["tautomer1", "tautomer2", ...]}}'
                ),
                output_text=(f"The tautomers are <SMILES> {chr(10).join(gt_smiles)} </SMILES>."),
                raw_input=input_smi,
                raw_output=".".join(gt_smiles),
                in_tag="SMILES",
                out_tag="SMILES",
                sources=info["sources"],
                group_id=key,
                n_tautomers=len(gt_smiles),
                ground_truth_smiles=gt_smiles,
                enumeration_engine=TAUTOMER_ENUMERATOR_NAME,
                enumeration_engine_version=rdBase.rdkitVersion,
                enumeration_max_tautomers=TAUTOMER_ENUMERATOR_MAX_TAUTOMERS,
                enumeration_max_transforms=TAUTOMER_ENUMERATOR_MAX_TRANSFORMS,
            )
        )
        return True

    for key in eligible:
        if len(results) >= n_samples:
            break
        smiles = groups[key]["smiles"]
        input_smi = rng.choice(smiles)
        add_sample(key, input_smi)

    while len(results) < n_samples:
        before = len(results)
        round_keys = list(eligible)
        rng.shuffle(round_keys)
        for key in round_keys:
            if len(results) >= n_samples:
                break
            candidates = [
                smiles for smiles in groups[key]["smiles"] if (key, smiles) not in attempted_inputs
            ]
            rng.shuffle(candidates)
            for input_smi in candidates:
                if add_sample(key, input_smi):
                    break
        if len(results) == before:
            break

    return results


@hydra.main(version_base=None, config_path="conf", config_name="build")
def main(cfg: DictConfig) -> None:
    if cfg.vector_db:
        # Fail before generating anything: a silent fallback to random
        # distractors changes neither sample counts nor schema, so nothing
        # downstream would notice the benchmark had been weakened.
        _load_fp_db().ping(source=Path(cfg.input))
        print("  pgvector: reachable, and built over this input")

    reserved = load_reserved_skeletons(cfg.holdout) if cfg.holdout else set()

    print(f"Loading {cfg.input}...")
    groups, formula_index = load_groups(Path(cfg.input))
    if reserved:
        before = len(groups)
        groups = drop_reserved_groups(groups, reserved)
        require_effective_holdout(before, len(groups), cfg.holdout)
        formula_index = {
            formula: [key for key in keys if key in groups]
            for formula, keys in formula_index.items()
        }
    print(f"  Groups: {len(groups):,}")
    print(f"  Total SMILES: {sum(len(v['smiles']) for v in groups.values()):,}")
    shared = sum(len(v) for v in formula_index.values() if len(v) >= 2)
    print(f"  Groups with a same-formula partner: {shared:,} / {len(groups):,}")

    all_samples = []

    print(f"\nBuilding binary tasks       (n={cfg.n_binary})...")
    binary = build_binary(
        groups,
        formula_index,
        cfg.n_binary,
        cfg.seed,
        use_vector_db=cfg.vector_db,
        reserved=reserved,
    )
    require_exact_sample_count(binary, cfg.n_binary, "tautomer_detection")
    print(f"  -> {len(binary)} samples")
    all_samples += binary

    print(f"Building MCQ tasks          (n={cfg.n_mcq})...")
    mcq = build_mcq(
        groups, formula_index, cfg.n_mcq, cfg.seed, use_vector_db=cfg.vector_db, reserved=reserved
    )
    require_exact_sample_count(mcq, cfg.n_mcq, "tautomer_multi_detection")
    print(f"  -> {len(mcq)} samples")
    all_samples += mcq

    print(
        f"Building enumeration tasks  (n={cfg.n_enum}, group size {cfg.min_taut}-{cfg.max_taut})..."
    )
    enum = build_enumeration(
        groups, cfg.n_enum, cfg.min_taut, cfg.max_taut, cfg.seed, reserved=reserved
    )
    require_exact_sample_count(enum, cfg.n_enum, "tautomer_enumeration")
    print(f"  -> {len(enum)} samples")
    all_samples += enum

    validate_tautomer_benchmark(all_samples)
    print("  Validation: passed")

    print(f"\nTotal samples: {len(all_samples):,}")
    for task, count in sorted(Counter(s["task"] for s in all_samples).items()):
        print(f"  {task:<30} {count:>5}")

    out_path = Path(cfg.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, indent=2, ensure_ascii=False)
    tmp_path.replace(out_path)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
