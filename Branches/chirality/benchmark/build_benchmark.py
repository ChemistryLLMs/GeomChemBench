"""
Build chirality benchmark JSON for LLM evaluation.

Reads chiral_molecules.csv with minimum a 'smiles' column.
RDKit is used to:
  - canonicalize SMILES
  - find and assign chiral centers (R/S via CIP rules)
  - invert stereocenters for enantiomers / diastereomers

Tasks:
  - chirality_enantiomer : Are these two molecules enantiomers? (Yes/No)
  - chirality_rs         : Configuration of the single chiral center? (MCQ A-C)
  - chirality_convert    : Give the SMILES of the full enantiomer (generative)
  - chirality_count      : How many stereocenters does this molecule have? (numeric)

Usage:
  python build_benchmark.py \\
    --input ../raw_data/chiral_molecules.csv \\
    --output benchmark.json \\
    --n_enantiomer 2000 --n_rs 2000 --n_convert 1000 --n_count 2000 \\
    --seed 42

  # Quick test with 100 input rows:
  python build_benchmark.py --input ../raw_data/chiral_molecules.csv --limit 100
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_holdout import (  # noqa: E402
    drop_reserved,
    load_reserved_skeletons,
    require_effective_holdout,
)
from benchmark_validation import (  # noqa: E402
    CHIRALITY_SCHEMA_VERSION,
    STEREO_PERCEPTION_MODE,
    enantiomer_relationship,
    require_class_capacity,
    require_exact_sample_count,
    validate_chirality_benchmark,
)

RDLogger.DisableLog("rdApp.*")

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


def invert_all_centers(smi: str) -> str | None:
    """Return canonical SMILES of the full enantiomer (invert every chiral center)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CW)
    inverted = Chem.MolToSmiles(mol)
    round_tripped = Chem.MolFromSmiles(inverted)
    if round_tripped is None or Chem.MolToSmiles(round_tripped) != inverted:
        return None
    return inverted


def invert_one_center(smi: str, atom_idx: int) -> str | None:
    """Return canonical SMILES after inverting a single chiral center."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    atom = mol.GetAtomWithIdx(atom_idx)
    tag = atom.GetChiralTag()
    if tag == Chem.CHI_TETRAHEDRAL_CW:
        atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CCW)
    elif tag == Chem.CHI_TETRAHEDRAL_CCW:
        atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CW)
    inverted = Chem.MolToSmiles(mol)
    round_tripped = Chem.MolFromSmiles(inverted)
    if round_tripped is None or Chem.MolToSmiles(round_tripped) != inverted:
        return None
    return inverted


def get_chiral_centers(mol) -> list[tuple[int, str]]:
    """Return list of (atom_idx, 'R'/'S') for all assigned stereocenters.

    ``useLegacyImplementation`` is pinned rather than inherited from the global
    RDKit default: the new CIP labeller assigns different counts for some
    molecules and raises outright on very large ring systems, so leaving the
    choice implicit would silently change every ground-truth label the day the
    default flips.
    """
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=True)


def flat_smiles(smi: str) -> str | None:
    """Canonical SMILES with every stereo token removed, or None if unparsable."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def count_potential_centers(smi: str, *, legacy: bool = True) -> int | None:
    """Number of tetrahedral centres RDKit considers stereogenic, assigned or not.

    Returns None when the molecule cannot be parsed, when the requested
    perception raises -- the current CIP implementation does so on some large
    ring systems, which is why the assigned-label helpers pin the legacy one --
    or when RDKit perceives a centre that is not tetrahedral. That last case is
    a stereogenic sulfoxide sulfur, phosphorus or bridgehead nitrogen: three
    substituents and a lone pair. They are genuine stereocentres, but the
    question asks for atoms carrying four different substituents, so counting
    them would score a model wrong for answering what was asked.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        centers = Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, force=True, useLegacyImplementation=legacy
        )
    except Exception:
        return None
    if any(mol.GetAtomWithIdx(atom_idx).GetTotalDegree() != 4 for atom_idx, _ in centers):
        return None
    return len(centers)


def build_fp_index(molecules: list[dict]) -> list:
    """
    Compute ECFP4 fingerprints for all molecules.
    Returns list aligned with molecules (None for unparseable SMILES).
    """
    fps = []
    for m in molecules:
        mol = Chem.MolFromSmiles(m["smiles"])
        fps.append(_FP_GEN.GetFingerprint(mol) if mol else None)
    print(f"  FP index built: {sum(f is not None for f in fps):,} / {len(fps):,} fingerprints")
    return fps


def build_achiral_fp_index(achiral_smiles: list[str]) -> list:
    """
    Compute ECFP4 fingerprints for all achiral molecules.
    Returns list aligned with achiral_smiles (None for unparseable SMILES).
    """
    fps = []
    for smi in achiral_smiles:
        mol = Chem.MolFromSmiles(smi)
        fps.append(_FP_GEN.GetFingerprint(mol) if mol else None)
    print(
        f"  Achiral FP index built: {sum(f is not None for f in fps):,} / {len(fps):,} fingerprints"
    )
    return fps


def find_similar_achiral(
    query_smi: str,
    achiral_smiles: list[str],
    achiral_fps: list,
    seen: set[str],
    rng: random.Random,
    top_k: int = 30,
) -> str | None:
    """
    Return the most similar (ECFP4 Tanimoto) achiral SMILES to query_smi that
    has not yet been used (not in `seen`), or None when every candidate has
    been used. The single closest is returned, not a draw from the top_k.
    """
    mol = Chem.MolFromSmiles(query_smi)
    if mol is None:
        return None
    qfp = _FP_GEN.GetFingerprint(mol)

    idxs, fp_list = [], []
    for i, fp in enumerate(achiral_fps):
        if fp is not None and achiral_smiles[i] not in seen:
            idxs.append(i)
            fp_list.append(fp)

    if not idxs:
        return None

    sims = DataStructs.BulkTanimotoSimilarity(qfp, fp_list)
    ranked = sorted(zip(sims, idxs), reverse=True)
    candidates = [achiral_smiles[idx] for _, idx in ranked[:top_k]]
    return candidates[0] if candidates else None


def find_similar_neg(
    query_smi: str,
    exclude_smis: set[str],
    molecules: list[dict],
    fps: list,
    rng: random.Random,
    top_k: int = 20,
) -> str | None:
    """
    Return the SMILES of one molecule drawn at random from the ``top_k`` most
    similar to query_smi (by ECFP4 Tanimoto) that are NOT in exclude_smis. When
    none of those qualifies -- every candidate is an exact duplicate of the
    query -- the draw falls back to the first ``top_k`` eligible molecules in
    dataset order, which is not a similarity ranking.

    exclude_smis should contain at minimum {query_smi, enantiomer_smi}.
    """
    mol = Chem.MolFromSmiles(query_smi)
    if mol is None:
        return None
    qfp = _FP_GEN.GetFingerprint(mol)

    ## The unparseable entries are dropped once per pool, not once per call: the
    ## rebuild was a Python pass over every fingerprint in the index to remove
    ## the two molecules in exclude_smis, and the caller makes one call per
    ## question.
    idxs, fp_list = _similarity_index(fps)
    if not len(idxs):
        return None

    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, fp_list))

    ## Rank by partial selection rather than by sorting the whole index: taking
    ## the twenty nearest of ~780,000 cost an O(n log n) sort per question and
    ## was 83% of this function's time. argpartition is O(n) and the ordering of
    ## the slice it returns is then fixed by the same key the full sort used --
    ## similarity descending, index descending -- so the candidate set is the
    ## one the sort produced, not merely a similar one.
    ##
    ## Excluded molecules are removed after ranking instead of before. That is
    ## the same result: dropping them from the pool cannot reorder what remains.
    ## The slice is widened to cover them, plus room for duplicate SMILES.
    want = min(top_k + len(exclude_smis) + 64, len(idxs))
    head = np.argpartition(-sims, want - 1)[:want] if want < len(idxs) else np.arange(len(idxs))
    head = head[np.lexsort((-idxs[head], -sims[head]))]

    ranked = [(sims[pos], int(idxs[pos])) for pos in head]
    kept = [(sim, idx) for sim, idx in ranked if molecules[idx]["smiles"] not in exclude_smis]
    if len(kept) < top_k and want < len(idxs):
        ## More of the head was excluded than the widening allowed for. Rare
        ## enough to be worth a full sort rather than a wider guess.
        order = np.lexsort((-idxs, -sims))
        kept = [
            (sims[pos], int(idxs[pos]))
            for pos in order
            if molecules[int(idxs[pos])]["smiles"] not in exclude_smis
        ][: top_k + 64]

    ## Skip sim == 1.0 duplicates, as the sorted implementation did.
    candidates = [molecules[idx]["smiles"] for sim, idx in kept[:top_k] if sim < 1.0 - 1e-9]
    if not candidates:
        ## fallback: any molecule not in exclude_smis
        candidates = [
            molecules[int(idx)]["smiles"]
            for idx in idxs
            if molecules[int(idx)]["smiles"] not in exclude_smis
        ]

    return rng.choice(candidates[:top_k])


_SIMILARITY_INDEX: tuple | None = None


def _similarity_index(fps: list):
    """The pool's parseable fingerprints and their positions, computed once.

    Keyed on the identity of the list the builder holds, and holding a reference
    to it, so the cache cannot be handed a different pool under a recycled id.
    """
    global _SIMILARITY_INDEX
    if _SIMILARITY_INDEX is not None and _SIMILARITY_INDEX[0] is fps:
        return _SIMILARITY_INDEX[1], _SIMILARITY_INDEX[2]
    positions = [index for index, fp in enumerate(fps) if fp is not None]
    _SIMILARITY_INDEX = (fps, np.asarray(positions, dtype=np.int64), [fps[i] for i in positions])
    return _SIMILARITY_INDEX[1], _SIMILARITY_INDEX[2]


def load_molecules(input_path: Path, limit: int | None = None) -> list[dict]:
    """
    Read CSV, canonicalize SMILES, find chiral centers.
    Returns list of dicts: smiles, enantiomer, n_centers, rs_config, sources.

    Only molecules with >= 1 assigned R/S center are kept.
    Meso compounds (invert_all == original canonical SMILES) are excluded.
    """
    df = pd.read_csv(input_path)
    if limit:
        df = df.iloc[:limit]

    result = []
    seen: set[str] = set()
    n_parsed = 0

    for _, row in df.iterrows():
        smi = str(row.get("smiles", "")).strip()
        if not smi or smi == "nan":
            continue

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        centers = get_chiral_centers(mol)
        if not centers:
            continue

        can_smi = Chem.MolToSmiles(mol)
        if can_smi in seen:
            continue
        seen.add(can_smi)
        n_parsed += 1

        enantiomer = invert_all_centers(can_smi)
        if enantiomer is None or enantiomer == can_smi:
            continue  ## meso compound or inversion failed

        ## Try multiple column name variants for source info
        sources = None
        for col in ("sources", "source", "Source", "dataset"):
            val = row.get(col)
            if val is not None and str(val).strip() not in ("", "nan"):
                sources = str(val).strip()
                break
        if sources is None:
            sources = "ChEMBL"

        result.append(
            {
                "smiles": can_smi,
                "enantiomer": enantiomer,
                "n_centers": len(centers),
                "rs_config": [{"atom_idx": idx, "config": cfg} for idx, cfg in centers],
                "sources": sources,
            }
        )

    print(f"  Rows read: {n_parsed:,}  |  Non-meso chiral retained: {len(result):,}")
    return result


def load_achiral(input_path: Path) -> list[str]:
    """
    Read CSV with 'smiles' column of genuinely achiral molecules.
    Generated by generate_chiral_data.py --achiral_output.
    Returns list of canonical SMILES (already achiral, no stereo).
    """
    df = pd.read_csv(input_path)
    result = []
    seen: set[str] = set()
    for smi in df["smiles"].dropna():
        smi = str(smi).strip()
        if smi and smi not in seen:
            seen.add(smi)
            result.append(smi)
    print(f"  Achiral molecules loaded: {len(result):,}")
    return result


def make_record(
    sample_id,
    task,
    input_text,
    output_text,
    raw_input,
    raw_output,
    in_tag,
    out_tag,
    sources,
    n_centers,
    rs_config,
    **extra,
) -> dict:
    return {
        "schema_version": CHIRALITY_SCHEMA_VERSION,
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
        "stereo_perception": STEREO_PERCEPTION_MODE,
        "n_centers": n_centers,
        "rs_config": rs_config,
        **extra,
    }


FEW_SHOT_ENANTIOMER = (
    "Examples (for format reference only):\n"
    "  <SMILES_1> [C@@H](N)(C(=O)O)C </SMILES_1>\n"
    "  <SMILES_2> [C@H](N)(C(=O)O)C </SMILES_2>\n"
    "  A) Enantiomers  B) Diastereomers  C) Structurally different\n"
    '  → {"answer": "A"}  (L-alanine / D-alanine: all centers inverted)\n'
    "  <SMILES_1> C[C@@H](O)[C@H](N)C(=O)O </SMILES_1>\n"
    "  <SMILES_2> C[C@H](O)[C@H](N)C(=O)O </SMILES_2>\n"
    "  A) Enantiomers  B) Diastereomers  C) Structurally different\n"
    '  → {"answer": "B"}  (L-threonine / L-allo-threonine: one center differs)\n'
    "  <SMILES_1> [C@@H](N)(C(=O)O)C </SMILES_1>\n"
    "  <SMILES_2> CCO </SMILES_2>\n"
    "  A) Enantiomers  B) Diastereomers  C) Structurally different\n"
    '  → {"answer": "C"}  (L-alanine / ethanol: different compounds)\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_RS = (
    "Examples (for format reference only):\n"
    "  What is the CIP configuration of the stereocenter in "
    "<SMILES> [C@@H](N)(C(=O)O)C </SMILES>? (Answer No if there is no defined stereocenter)\n"
    "  A) R\n  B) S\n  C) No\n"
    '  → {"answer": "B"}  (L-alanine has S configuration by CIP rules)\n'
    "  What is the CIP configuration of the stereocenter in "
    "<SMILES> NCC(=O)O </SMILES>? (Answer No if there is no defined stereocenter)\n"
    "  A) R\n  B) S\n  C) No\n"
    '  → {"answer": "C"}  (glycine has no chiral center)\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_CONVERT = (
    "Example (for format reference only):\n"
    "  Give the SMILES of the enantiomer of "
    "<SMILES> [C@@H](N)(C(=O)O)C </SMILES>\n"
    '  → {"smiles": "[C@H](N)(C(=O)O)C"}  (D-alanine: all centers inverted)\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_COUNT = (
    "Examples (for format reference only):\n"
    "  How many tetrahedral stereocenters does "
    "<SMILES> CC(N)C(=O)O </SMILES> have?\n"
    '  → {"count": 1}  (alanine: one carbon bearing CH3, NH2, COOH and H)\n'
    "  How many tetrahedral stereocenters does "
    "<SMILES> CC(O)C(N)C(=O)O </SMILES> have?\n"
    '  → {"count": 2}  (threonine: both backbone carbons)\n'
    "Now answer the question below.\n\n"
)


def build_enantiomer(
    molecules: list[dict], n_samples: int, seed: int, fps: list | None = None
) -> list[dict]:
    """
    3-choice MCQ on the stereochemical relationship between two molecules.
    A (~1/3): Enantiomers — full enantiomer (all centers inverted)
    B (~1/3): Diastereomers — one center inverted (requires ≥2 centers)
    C (~1/3): Structurally different — similar molecule via ECFP4 hard negative
    """
    rng = random.Random(seed)
    shuffled = list(molecules)
    rng.shuffle(shuffled)

    n_each = n_samples // 3
    n_a = n_each
    n_b = n_each
    n_c = n_samples - n_a - n_b

    multi_center = [m for m in shuffled if m["n_centers"] >= 2]
    smiles_pool = [m["smiles"] for m in shuffled]

    ## A: enantiomer pairs (all centers inverted).
    ## Drawn from the same >=2-centre pool as B: a diastereomer needs at least
    ## two centres, so sourcing A from the whole pool let a topology-only model
    ## rule out B whenever the molecule had exactly one centre — worth 11 points
    ## of "ceiling" that had nothing to do with stereochemistry.
    a_pairs = []
    for mol_info in multi_center:
        if len(a_pairs) >= n_a:
            break
        smi, ena = mol_info["smiles"], mol_info["enantiomer"]
        x, y = (smi, ena) if rng.random() < 0.5 else (ena, smi)
        a_pairs.append((x, y, mol_info, "A"))

    ## B: diastereomer pairs (one center inverted, ≥2 centers)
    b_pairs = []
    rng.shuffle(multi_center)
    for mol_info in multi_center:
        if len(b_pairs) >= n_b:
            break
        smi = mol_info["smiles"]
        mol = Chem.MolFromSmiles(smi)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        chiral_idxs = [
            a.GetIdx() for a in mol.GetAtoms() if a.GetChiralTag() != Chem.CHI_UNSPECIFIED
        ]
        rng.shuffle(chiral_idxs)
        diastr = None
        for idx in chiral_idxs:
            d = invert_one_center(smi, idx)
            if d and d != Chem.MolToSmiles(Chem.MolFromSmiles(smi)) and d != mol_info["enantiomer"]:
                diastr = d
                break
        if diastr is None:
            continue
        x, y = (smi, diastr) if rng.random() < 0.5 else (diastr, smi)
        b_pairs.append((x, y, mol_info, "B"))

    ## C: structurally similar but different compound (ECFP4 hard negative).
    ## The reference comes from the same >=2-centre pool as A and B; its partner
    ## is drawn at random from the twenty nearest in the whole chiral pool, so
    ## 13.5% of these
    ## pairs carry a single-centre molecule. Each differs in flat skeleton,
    ## which the Tier-0 rule already answers, so the count adds nothing a
    ## topology-only model does not already have.
    ##
    ## That last property is checked rather than assumed, and checked with the
    ## same function that decides the answer key. ECFP4 does not see
    ## stereochemistry, so a diastereomer of the reference is a perfect nearest
    ## neighbour; excluding only the molecule and its full enantiomer let one
    ## through, and the validator rejected a finished 1.2M-sample build over it.
    ## The first repair compared skeletons with RemoveStereochemistry, which
    ## keeps isotope labels where the validator's isomericSmiles=False drops
    ## them, so a pair differing only in an [18F] survived and the second build
    ## died on the same sample. Asking enantiomer_relationship removes the
    ## chance of a third variant.
    c_reference = list(multi_center)
    rng.shuffle(c_reference)
    c_pairs = []
    for mol_info in c_reference:
        if len(c_pairs) >= n_c:
            break
        smi = mol_info["smiles"]
        exclude = {smi, mol_info["enantiomer"]}
        if fps is not None:
            other = find_similar_neg(smi, exclude, molecules, fps, rng)
        else:
            other = None
            for _ in range(30):
                cand = rng.choice(smiles_pool)
                if cand not in exclude:
                    other = cand
                    break
        if other is None or enantiomer_relationship(smi, other) != "C":
            continue
        x, y = (smi, other) if rng.random() < 0.5 else (other, smi)
        c_pairs.append((x, y, mol_info, "C"))

    all_pairs = a_pairs + b_pairs + c_pairs
    rng.shuffle(all_pairs)

    choices_text = "A) Enantiomers\nB) Diastereomers\nC) Structurally different compounds"
    results = []
    for i, (mol1, mol2, mol_info, label) in enumerate(all_pairs):
        # Metadata must describe pair_smiles[0], not whichever molecule seeded
        # the pair: the display order is randomised, and for class C the second
        # molecule is a different compound entirely.
        first_mol = Chem.MolFromSmiles(mol1)
        first_centers = get_chiral_centers(first_mol) if first_mol else []
        results.append(
            make_record(
                sample_id=f"chirality_enantiomer.test.{i + 1}",
                task="chirality_enantiomer",
                input_text=(
                    f"{FEW_SHOT_ENANTIOMER}"
                    f"What is the stereochemical relationship between these two molecules? "
                    f"<SMILES_1> {mol1} </SMILES_1>\n"
                    f"<SMILES_2> {mol2} </SMILES_2>\n"
                    f"{choices_text}\n"
                    f'Respond with JSON only: {{"answer": "A"}}, {{"answer": "B"}} or {{"answer": "C"}}'
                ),
                output_text=f"The answer is <ANSWER> {label} </ANSWER>.",
                raw_input=json.dumps([mol1, mol2]),
                raw_output=label,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=mol_info["sources"],
                n_centers=len(first_centers),
                rs_config=[{"atom_idx": idx, "config": cfg} for idx, cfg in first_centers],
                pair_smiles=[mol1, mol2],
            )
        )
    return results


def build_rs(
    molecules: list[dict],
    n_samples: int,
    seed: int,
    achiral_smiles: list[str] | None = None,
    achiral_fps: list | None = None,
) -> list[dict]:
    """
    3-choice task on stereocenter configuration.
    A) R   B) S   C) No  — n/3 each, with the remainder going to "No"; a pool
    that cannot fill a class
    raises instead of shifting the shortfall onto another class.

    For C cases: use achiral_smiles (from generate_chiral_data.py) if provided.
    If achiral_fps is also provided, each "No" molecule is picked by ECFP4
    similarity to a random chiral reference — creating hard negatives that
    look structurally similar to real chiral molecules.
    Otherwise falls back to stripping stereo from pool molecules.
    """
    rng = random.Random(seed)

    eligible = [m for m in molecules if m["n_centers"] == 1]
    r_mols = [m for m in eligible if m["rs_config"][0]["config"] == "R"]
    s_mols = [m for m in eligible if m["rs_config"][0]["config"] == "S"]

    rng.shuffle(r_mols)
    rng.shuffle(s_mols)

    ## Every class gets a fixed third. Capping n_r/n_s at the pool size and
    ## letting "No" absorb the remainder kept the total on target while the
    ## label mix collapsed: 300k questions against 69k single-centre molecules
    ## came out 77% "No", which a constant answer beats.
    n_each = n_samples // 3
    n_r = n_each
    n_s = n_each
    n_c = n_samples - n_r - n_s
    require_class_capacity(len(r_mols), n_r, "chirality_rs", "R")
    require_class_capacity(len(s_mols), n_s, "chirality_rs", "S")

    ## "No" cases
    no_cases: list[tuple[dict, str]] = []  # (mol_info_placeholder, display_smiles)
    placeholder = {"sources": "generated", "n_centers": 0, "rs_config": []}

    if achiral_smiles and achiral_fps is not None:
        ## Hard negatives: pick achiral molecule most similar (ECFP4) to a
        ## random chiral single-center molecule as reference
        chiral_ref_pool = list(eligible)
        rng.shuffle(chiral_ref_pool)
        seen_ach: set[str] = set()
        ref_cycle = iter(chiral_ref_pool * ((n_c // len(chiral_ref_pool)) + 2))
        while len(no_cases) < n_c:
            ref = next(ref_cycle, None)
            if ref is None:
                break
            smi = find_similar_achiral(ref["smiles"], achiral_smiles, achiral_fps, seen_ach, rng)
            if smi is None:
                break
            seen_ach.add(smi)
            no_cases.append((placeholder, smi))
    elif achiral_smiles:
        # Random achiral molecules (no similarity search)
        pool_ach = list(achiral_smiles)
        rng.shuffle(pool_ach)
        for smi in pool_ach:
            if len(no_cases) >= n_c:
                break
            no_cases.append((placeholder, smi))
    else:
        ## Fallback: strip stereo from pool molecules
        pool = list(molecules)
        rng.shuffle(pool)
        seen_stripped: set[str] = set()
        for mol_info in pool:
            if len(no_cases) >= n_c:
                break
            mol = Chem.MolFromSmiles(mol_info["smiles"])
            Chem.RemoveStereochemistry(mol)
            stripped = Chem.MolToSmiles(mol)
            if stripped in seen_stripped:
                continue
            seen_stripped.add(stripped)
            no_cases.append((mol_info, stripped))

    require_class_capacity(len(no_cases), n_c, "chirality_rs", "No")

    ## (mol_info, config_label, answer_letter, display_smiles)
    selected = (
        [(m, "R", "A", m["smiles"]) for m in r_mols[:n_r]]
        + [(m, "S", "B", m["smiles"]) for m in s_mols[:n_s]]
        + [(mi, "No", "C", s) for mi, s in no_cases]
    )
    rng.shuffle(selected)

    choices_text = "A) R\nB) S\nC) No"
    results = []
    for i, (mol_info, config, correct_lbl, display_smi) in enumerate(selected):
        ## For "No" cases the displayed molecule has no defined stereocenters
        rec_n_centers = 0 if config == "No" else mol_info["n_centers"]
        rec_rs_config = [] if config == "No" else mol_info["rs_config"]

        results.append(
            make_record(
                sample_id=f"chirality_rs.test.{i + 1}",
                task="chirality_rs",
                input_text=(
                    f"{FEW_SHOT_RS}"
                    f"What is the CIP configuration of the stereocenter in "
                    f"<SMILES> {display_smi} </SMILES>? "
                    f"(Answer No if there is no defined stereocenter)\n"
                    f"{choices_text}\n"
                    f'Respond with JSON only: {{"answer": "A"}}, {{"answer": "B"}} '
                    f'or {{"answer": "C"}}'
                ),
                output_text=f"The answer is <ANSWER> {correct_lbl} </ANSWER>.",
                raw_input=display_smi,
                raw_output=correct_lbl,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=mol_info["sources"],
                n_centers=rec_n_centers,
                rs_config=rec_rs_config,
                rs_correct=config,
            )
        )
    return results


def build_convert(molecules: list[dict], n_samples: int, seed: int) -> list[dict]:
    """
    Generative: given SMILES, produce the SMILES of its full enantiomer.
    Ground truth: precomputed enantiomer (invert_all_centers).
    """
    rng = random.Random(seed)
    shuffled = list(molecules)
    rng.shuffle(shuffled)
    selected = shuffled[:n_samples]

    results = []
    for i, mol_info in enumerate(selected):
        smi = mol_info["smiles"]
        enantiomer = mol_info["enantiomer"]
        results.append(
            make_record(
                sample_id=f"chirality_convert.test.{i + 1}",
                task="chirality_convert",
                input_text=(
                    f"{FEW_SHOT_CONVERT}"
                    f"Give the SMILES of the enantiomer (invert all stereocenters) of "
                    f"<SMILES> {smi} </SMILES>. "
                    f'Respond with JSON only: {{"smiles": "..."}}'
                ),
                output_text=f"The enantiomer is <SMILES> {enantiomer} </SMILES>.",
                raw_input=smi,
                raw_output=enantiomer,
                in_tag="SMILES",
                out_tag="SMILES",
                sources=mol_info["sources"],
                n_centers=mol_info["n_centers"],
                rs_config=mol_info["rs_config"],
            )
        )
    return results


def build_count(molecules: list[dict], n_samples: int, seed: int) -> list[dict]:
    """
    Numeric: how many tetrahedral stereocenters the molecule has.
    Response: {"count": N}
    Scoring: exact integer match.

    The displayed SMILES carries no stereo tokens. While it did, counting
    '@' answered 99.2% of this task without any chemistry, so the question is
    now about the molecular graph: which atoms carry four different
    substituents. The key is therefore the number of centres RDKit perceives as
    stereogenic in that stereo-free structure, which for a few molecules is
    fewer than the pool's count of assigned centres -- their centres become
    stereogenic only once their neighbours are configured. Those molecules are
    excluded by the perception-agreement filter below, so the artifact contains
    none of them.
    """
    rng = random.Random(seed)

    ## Stratify on the answer being asked for, not on the pool's assigned count.
    entries: list[tuple[dict, str, int]] = []
    buckets: dict[int, list[tuple[dict, str, int]]] = {}
    for mol_info in molecules:
        display = flat_smiles(mol_info["smiles"])
        if display is None:
            continue
        count = count_potential_centers(display)
        if not count:
            continue  ## unparsable, or nothing left to count without configuration
        # RDKit documents the legacy perception as incorrect for centres whose
        # stereogenicity depends on their neighbours, and the two
        # implementations disagree on 1.8% of this pool. The question asks which
        # atoms carry four different substituents, so a molecule the two modes
        # answer differently has no defensible key: a chemically correct model
        # would be scored wrong, and a validator that re-derives the key the
        # same way could never notice.
        if count != count_potential_centers(display, legacy=False):
            continue
        entry = (mol_info, display, count)
        entries.append(entry)
        buckets.setdefault(count, []).append(entry)

    ## One uniform quota per bucket, so a rare centre count is not crowded out
    selected: list[tuple[dict, str, int]] = []
    seen: set[str] = set()
    n_buckets = len(buckets)
    if n_buckets == 0:
        # Every molecule was filtered out. Saying so beats the ZeroDivisionError
        # the quota below used to raise, which named neither the task nor the
        # pool.
        require_class_capacity(0, n_samples, "chirality_count", "any centre count")
    quota = max(1, n_samples // n_buckets)
    for count in sorted(buckets):
        pool = list(buckets[count])
        rng.shuffle(pool)
        taken = 0
        for entry in pool:
            if taken >= quota:
                break
            # Two stereoisomers of one skeleton are separate pool entries but
            # collapse to the same displayed molecule, which would be the same
            # question twice under two sample ids.
            if entry[1] in seen:
                continue
            seen.add(entry[1])
            selected.append(entry)
            taken += 1

    ## Trim / pad to exactly n_samples (by random sampling from full pool)
    rng.shuffle(selected)
    if len(selected) > n_samples:
        selected = selected[:n_samples]
    elif len(selected) < n_samples:
        all_shuffled = list(entries)
        rng.shuffle(all_shuffled)
        seen = {display for _, display, _ in selected}
        for entry in all_shuffled:
            if entry[1] not in seen:
                selected.append(entry)
                seen.add(entry[1])
            if len(selected) >= n_samples:
                break
        # The padding is drawn from the raw pool, so it carries the pool's own
        # skew towards one centre. Appended after the shuffle it formed an
        # unstratified tail, and every run with --limit_per_task scores the
        # head, which is then not the distribution the artifact advertises.
        rng.shuffle(selected)

    results = []
    for i, (mol_info, display, count) in enumerate(selected):
        results.append(
            make_record(
                sample_id=f"chirality_count.test.{i + 1}",
                task="chirality_count",
                input_text=(
                    f"{FEW_SHOT_COUNT}"
                    f"The SMILES below is written without stereochemistry. "
                    f"How many tetrahedral stereocenters does "
                    f"<SMILES> {display} </SMILES> have? "
                    f"Count the atoms that carry four different substituents. "
                    f'Respond with JSON only: {{"count": N}}'
                ),
                output_text=f"The answer is <COUNT> {count} </COUNT>.",
                raw_input=display,
                raw_output=str(count),
                in_tag="SMILES",
                out_tag="COUNT",
                sources=mol_info["sources"],
                ## The displayed structure carries no configuration at all.
                n_centers=0,
                rs_config=[],
                n_potential_centers=count,
            )
        )
    return results


@hydra.main(version_base=None, config_path="conf", config_name="build")
def main(cfg: DictConfig) -> None:
    reserved = load_reserved_skeletons(cfg.holdout) if cfg.holdout else set()

    print(f"Loading {cfg.input} ...")
    molecules = load_molecules(Path(cfg.input), limit=cfg.limit)
    if reserved:
        before = len(molecules)
        molecules = drop_reserved(molecules, reserved, lambda m: m["smiles"], "chiral")
        require_effective_holdout(before, len(molecules), cfg.holdout)
    print(
        f"  Available: {len(molecules):,} molecules  "
        f"({sum(1 for m in molecules if m['n_centers'] == 1):,} single-center)"
    )

    achiral_smiles = None
    achiral_fps = None
    if cfg.achiral_input:
        print(f"Loading achiral molecules from {cfg.achiral_input} ...")
        achiral_smiles = load_achiral(Path(cfg.achiral_input))
        if reserved:
            achiral_smiles = drop_reserved(achiral_smiles, reserved, label="achiral")
        if len(achiral_smiles) > cfg.achiral_fp_limit:
            achiral_smiles_fp = random.Random(cfg.seed).sample(achiral_smiles, cfg.achiral_fp_limit)
            print(
                f"  FP index capped to {cfg.achiral_fp_limit:,} (sampled from {len(achiral_smiles):,})"
            )
        else:
            achiral_smiles_fp = achiral_smiles
    else:
        achiral_smiles_fp = []

    ## Only the tasks that mine hard negatives pay for an index: enantiomer
    ## needs the chiral one, rs the achiral one, and convert and count neither.
    ## Building both unconditionally made a single-task run as expensive as the
    ## whole set, which is what splitting the build exists to avoid.
    fps = None
    if cfg.n_enantiomer:
        print("\nBuilding ECFP4 fingerprint index for hard-negative mining...")
        fps = build_fp_index(molecules)
    if cfg.n_rs and achiral_smiles_fp:
        print("Building achiral ECFP4 index...")
        achiral_fps = build_achiral_fp_index(achiral_smiles_fp)
        achiral_smiles = achiral_smiles_fp

    all_samples: list[dict] = []

    print(f"\nBuilding enantiomer tasks   (n_target={cfg.n_enantiomer}) ...")
    enant = build_enantiomer(molecules, cfg.n_enantiomer, cfg.seed, fps=fps)
    require_exact_sample_count(enant, cfg.n_enantiomer, "chirality_enantiomer")
    print(
        f"  -> {len(enant)} samples  "
        f"(A={sum(1 for s in enant if s['raw_output'] == 'A')}, "
        f"B={sum(1 for s in enant if s['raw_output'] == 'B')}, "
        f"C={sum(1 for s in enant if s['raw_output'] == 'C')})"
    )
    all_samples += enant

    print(f"Building RS tasks           (n_target={cfg.n_rs}) ...")
    rs = build_rs(
        molecules, cfg.n_rs, cfg.seed, achiral_smiles=achiral_smiles, achiral_fps=achiral_fps
    )
    require_exact_sample_count(rs, cfg.n_rs, "chirality_rs")
    print(
        f"  -> {len(rs)} samples  "
        f"(R={sum(1 for s in rs if s.get('rs_correct') == 'R')}, "
        f"S={sum(1 for s in rs if s.get('rs_correct') == 'S')}, "
        f"No={sum(1 for s in rs if s.get('rs_correct') == 'No')})"
    )
    all_samples += rs

    print(f"Building convert tasks      (n_target={cfg.n_convert}) ...")
    conv = build_convert(molecules, cfg.n_convert, cfg.seed)
    require_exact_sample_count(conv, cfg.n_convert, "chirality_convert")
    print(f"  -> {len(conv)} samples")
    all_samples += conv

    print(f"Building count tasks        (n_target={cfg.n_count}) ...")
    cnt = build_count(molecules, cfg.n_count, cfg.seed)
    require_exact_sample_count(cnt, cfg.n_count, "chirality_count")
    ## n_centers is 0 for every count sample by construction: the displayed
    ## molecule carries no configuration. The answer distribution is the one
    ## worth printing.
    cnt_dist = Counter(s["n_potential_centers"] for s in cnt)
    print(f"  -> {len(cnt)} samples  (centers: {dict(sorted(cnt_dist.items()))})")
    all_samples += cnt

    print(f"\nTotal samples: {len(all_samples):,}")
    for task, count in sorted(Counter(s["task"] for s in all_samples).items()):
        print(f"  {task:<30} {count:>5}")

    validate_chirality_benchmark(all_samples)
    print("  Validation: passed")

    out_path = Path(cfg.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, indent=2, ensure_ascii=False)
    tmp_path.replace(out_path)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
