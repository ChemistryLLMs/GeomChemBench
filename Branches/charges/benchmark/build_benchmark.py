"""Build partial charges benchmark JSON for LLM evaluation.

Computes Gasteiger-Marsili partial charges via RDKit AllChem.ComputeGasteigerCharges.
Reads molecules from chirality raw_data CSV files.

Tasks:
  - charge_sign        : sign of Gasteiger charge on one labeled heavy atom (MCQ A/B)
  - charge_comparison  : which of 4 labeled atoms has the most negative charge (MCQ A/B/C/D)
  - charge_ranking     : rank 4 labeled atoms from most negative to least negative (generative)
  - charge_acidic      : which H-donor is most acidic (proxy: highest Gasteiger H charge) (MCQ)

Usage:
  # Quick test:
  python build_benchmark.py limit=100

  # Full build:
  python build_benchmark.py
"""

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_holdout import (  # noqa: E402
    drop_reserved,
    load_reserved_skeletons,
    require_effective_holdout,
)
from benchmark_sampling import balanced_positions, place_answer  # noqa: E402
from benchmark_validation import (  # noqa: E402
    CHARGE_SCHEMA_VERSION,
    require_exact_sample_count,
    validate_charge_benchmark,
)

RDLogger.DisableLog("rdApp.*")


def compute_gasteiger(smi: str):
    """
    Parse SMILES, add explicit H, compute Gasteiger charges.
    Returns (mol_noH, mol_H, charges_dict) or None on failure.
      mol_noH : RDKit Mol without explicit H (for SMILES display)
      mol_H   : RDKit Mol with explicit H  (charges computed here)
      charges : {atom_idx_in_mol_H: finite float}
    Heavy atom indices are the same in mol_noH and mol_H (AddHs appends Hs).
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mol_h = Chem.AddHs(mol)
    try:
        AllChem.ComputeGasteigerCharges(mol_h)
    except Exception:
        return None
    charges: dict[int, float] = {}
    for atom in mol_h.GetAtoms():
        c = atom.GetDoubleProp("_GasteigerCharge")
        if not math.isfinite(c):
            return None
        charges[atom.GetIdx()] = c
    return mol, mol_h, charges


def heavy_atom_charges(mol_h, charges: dict) -> dict[int, float]:
    """Return {heavy_atom_idx: charge} for non-hydrogen atoms."""
    return {
        atom.GetIdx(): charges[atom.GetIdx()]
        for atom in mol_h.GetAtoms()
        if atom.GetAtomicNum() > 1
    }


def prepare_molecule(mol_info: dict) -> dict | None:
    """Compute RDKit objects lazily so the full source pool stays memory-light."""
    if "mol" in mol_info:
        return mol_info
    computed = compute_gasteiger(mol_info["smiles"])
    if computed is None:
        return None
    mol, mol_h, charges = computed
    return {
        **mol_info,
        "mol": mol,
        "mol_h": mol_h,
        "charges": charges,
        "heavy_charges": heavy_atom_charges(mol_h, charges),
    }


def compact_molecule(mol_info: dict) -> dict:
    """Drop explicit-H structures and per-H charges once they are no longer needed."""
    return {
        "smiles": mol_info["smiles"],
        "mol": mol_info["mol"],
        "heavy_charges": mol_info["heavy_charges"],
        "sources": mol_info["sources"],
    }


def classify_donor_heavy_atom(mol_h, heavy_atom_idx: int) -> str:
    """
    Return a human-readable description of the functional group context
    for the heavy atom (O/N/S) that bears a protic H.
    """
    atom = mol_h.GetAtomWithIdx(heavy_atom_idx)
    sym = atom.GetSymbol()

    if sym == "O":
        ## Phenol: O bonded to aromatic carbon
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if nbr.GetAtomicNum() > 1 and nbr.GetIsAromatic():
                return "phenol O"
        # Carboxylic acid: O bonded to C that has a =O neighbour
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if nbr.GetSymbol() == "C":
                for b2 in nbr.GetBonds():
                    n2 = b2.GetOtherAtom(nbr)
                    if (
                        n2.GetSymbol() == "O"
                        and n2.GetIdx() != heavy_atom_idx
                        and b2.GetBondTypeAsDouble() > 1.5
                    ):
                        return "carboxylic acid O"
        return "alcohol O"

    elif sym == "N":
        if atom.GetIsAromatic():
            return "pyrrole-type N"
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            ## Aniline: N bonded to aromatic C
            if nbr.GetAtomicNum() == 6 and nbr.GetIsAromatic():
                return "aniline N"
            ## Amide: N bonded to C(=O)
            if nbr.GetSymbol() == "C":
                for b2 in nbr.GetBonds():
                    n2 = b2.GetOtherAtom(nbr)
                    if (
                        n2.GetSymbol() == "O"
                        and n2.GetIdx() != heavy_atom_idx
                        and b2.GetBondTypeAsDouble() > 1.5
                    ):
                        return "amide N"
            ## Sulfonamide: N bonded to S
            if nbr.GetSymbol() == "S":
                return "sulfonamide N"
        return "aliphatic amine N"

    elif sym == "S":
        return "thiol S"

    return f"{sym}H donor"


def get_protic_hs(mol_h, charges: dict) -> list[dict]:
    """
    Return dicts for all protic H atoms (H bonded to N, O, or S):
      { h_idx, heavy_idx, donor_type, h_charge }
    """
    result = []
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if nbr.GetAtomicNum() in (7, 8, 16):  ## N, O, S in table
                result.append(
                    {
                        "h_idx": atom.GetIdx(),
                        "heavy_idx": nbr.GetIdx(),
                        "donor_type": classify_donor_heavy_atom(mol_h, nbr.GetIdx()),
                        "h_charge": charges.get(atom.GetIdx(), 0.0),
                    }
                )
                break  ## each H has exactly one bond
    return result


def load_all_molecules(
    chiral_path: Path, achiral_path: Path, limit: int | None = None
) -> list[dict]:
    """
    Load both CSV files and retain unique canonical SMILES. Gasteiger charges
    are computed lazily by each task builder to avoid retaining hundreds of
    thousands of explicit-H RDKit molecules in memory.
    """
    frames = []
    for path in (chiral_path, achiral_path):
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df)
        else:
            print(f"  WARNING: {path} not found, skipping")

    if not frames:
        raise FileNotFoundError("No CSV files found")

    df = pd.concat(frames, ignore_index=True)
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

        can_smi = Chem.MolToSmiles(mol)
        if can_smi in seen:
            continue
        seen.add(can_smi)
        n_parsed += 1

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
                "sources": sources,
            }
        )

    print(f"  Rows read: {n_parsed:,}  |  Unique molecules retained: {len(result):,}")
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
    **extra,
) -> dict:
    return {
        "schema_version": CHARGE_SCHEMA_VERSION,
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
        **extra,
    }


FEW_SHOT_SIGN = (
    "Example (for format reference only):\n"
    "  <SMILES> [CH3:1]COC </SMILES>\n"
    "  What is the sign of the Gasteiger partial charge on atom [1]?\n"
    "  A) Positive  B) Negative\n"
    '  \u2192 {"answer": "B"}  (this methyl carbon carries a small negative charge \u2248 \u22120.04)\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_COMPARISON = (
    "Example (for format reference only):\n"
    "  <SMILES> [CH3:1][CH2:2][C:3](=O)O[CH3:4] </SMILES>  (methyl propanoate)\n"
    "  Which atom has the most negative Gasteiger partial charge?\n"
    "  A) Atom 1 (C)  B) Atom 2 (C)  C) Atom 3 (C)  D) Atom 4 (C)\n"
    '  \u2192 {"answer": "A"}  (the terminal methyl carbon, \u2248 \u22120.06; the ester carbonyl carbon is +0.31)\n'
    "Now answer the question below.\n\n"
)

FEW_SHOT_RANKING = (
    "Example (for format reference only):\n"
    "  <SMILES> [CH3:1][CH2:2][C:3](=O)O[CH3:4] </SMILES>  (methyl propanoate)\n"
    "  Rank atoms [1]\u2013[4] from most negative to least negative Gasteiger partial charge.\n"
    '  \u2192 {"ranking": ["1","2","4","3"]}'
    "  (\u22120.06 < +0.04 < +0.08 < +0.31)\n"
    "Now answer the question below.\n\n"
)

# Four real atoms per question, never a padded or invented one.
N_ACIDIC_OPTIONS = 4

FEW_SHOT_ACIDIC = (
    "Example (for format reference only):\n"
    "  <SMILES> OC(=O)Cc1cc(O)cc(O)c1CCN </SMILES>\n"
    "  Which hydrogen atom is the most acidic?\n"
    "  A) H on phenol O  B) H on carboxylic acid O  C) H on phenol O  D) H on aliphatic amine N\n"
    '  → {"answer": "B"}  (the carboxylic acid H carries the highest Gasteiger partial charge)\n'
    "Now answer the question below.\n\n"
)


def build_charge_sign(
    molecules: list[dict],
    n_samples: int,
    seed: int,
    band_min: float = 0.02,
    band_max: float = 0.15,
) -> list[dict]:
    """
    Binary MCQ: is the Gasteiger charge on atom [1] positive or negative?
    A) Positive  B) Negative

    Candidates are drawn from a narrow |q| band and balanced *within each
    element*. Selecting the single most positive and most negative atom of a
    molecule instead made the element symbol answer the question: O and N were
    always negative, C almost always positive, and a lookup table on the
    element alone scored 99.9%. Taking equal numbers of both signs per element
    forces the element to carry no information, so only elements that genuinely
    occur with both signs (carbon, mostly) contribute at all.
    """
    rng = random.Random(seed)

    shuffled = list(molecules)
    rng.shuffle(shuffled)

    ## element -> sign -> [(mol_info, atom_idx, charge)]
    by_element: dict[str, dict[str, list[tuple]]] = {}
    # Rounded up: candidates are gathered in balanced pairs, so an odd target
    # needs one pair more than half and is then trimmed. Rounding down built
    # n_samples - 1 questions and failed the exact-count guard every time.
    target_per_sign = (n_samples + 1) // 2

    for mol_info in shuffled:
        prepared = prepare_molecule(mol_info)
        if prepared is None:
            continue
        mol_info = compact_molecule(prepared)
        seen_here: set[tuple[str, str]] = set()
        for idx, charge in mol_info["heavy_charges"].items():
            if not band_min <= abs(charge) <= band_max:
                continue
            element = mol_info["mol"].GetAtomWithIdx(idx).GetSymbol()
            sign = "A" if charge > 0 else "B"
            if (element, sign) in seen_here:
                continue  ## at most one candidate per element and sign per molecule
            seen_here.add((element, sign))
            by_element.setdefault(element, {"A": [], "B": []})[sign].append((mol_info, idx, charge))
        # Only the total number of balanced pairs matters. Also requiring every
        # element seen so far to be balanced can never be satisfied — rare
        # elements never reach the quota — so the scan would never stop early.
        if sum(min(len(b["A"]), len(b["B"])) for b in by_element.values()) >= target_per_sign:
            break

    ## Keep only elements that occur with both signs, then take equal counts.
    usable = {
        element: buckets for element, buckets in by_element.items() if buckets["A"] and buckets["B"]
    }
    if not usable:
        print("  WARNING: no element occurs with both charge signs in the band")
        return []

    capacity = {element: min(len(b["A"]), len(b["B"])) for element, b in usable.items()}
    total_capacity = sum(capacity.values())
    if total_capacity < target_per_sign:
        print(
            f"  WARNING: only {total_capacity} balanced pairs available "
            f"(need {target_per_sign}); element balance is preserved regardless"
        )

    selected: list[tuple] = []
    for element in sorted(usable, key=lambda e: -capacity[e]):
        if len(selected) >= 2 * target_per_sign:
            break
        share = min(
            capacity[element],
            max(1, round(target_per_sign * capacity[element] / total_capacity)),
        )
        remaining_pairs = (2 * target_per_sign - len(selected)) // 2
        share = min(share, remaining_pairs)
        buckets = usable[element]
        rng.shuffle(buckets["A"])
        rng.shuffle(buckets["B"])
        for sign in ("A", "B"):
            for mol_info, idx, charge in buckets[sign][:share]:
                selected.append((mol_info, idx, charge, sign))

    rng.shuffle(selected)
    # Signs are balanced in pairs, so an odd target ends one sample away from
    # perfect balance. That is the lesser evil against refusing to build it.
    selected = selected[:n_samples]

    results = []
    for i, (mol_info, atom_idx, charge, answer) in enumerate(selected):
        # Preserve atom indices used for the charge calculation. Re-parsing the
        # canonical SMILES can reorder atoms and silently move the map label.
        mol_display = Chem.RWMol(mol_info["mol"])
        mol_display.GetAtomWithIdx(atom_idx).SetAtomMapNum(1)
        mapped_smi = Chem.MolToSmiles(mol_display)
        atom_sym = mol_info["mol"].GetAtomWithIdx(atom_idx).GetSymbol()

        results.append(
            make_record(
                sample_id=f"charge_sign.test.{i + 1}",
                task="charge_sign",
                input_text=(
                    f"{FEW_SHOT_SIGN}"
                    f"What is the sign of the Gasteiger partial charge on atom [1] in "
                    f"<SMILES> {mapped_smi} </SMILES>?\n"
                    f"A) Positive\nB) Negative\n"
                    f'Respond with JSON only: {{"answer": "A"}} or {{"answer": "B"}}'
                ),
                output_text=f"The answer is <ANSWER> {answer} </ANSWER>.",
                raw_input=mapped_smi,
                raw_output=answer,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=mol_info["sources"],
                atom_charges={"1": round(charge, 8)},
                correct_atom_num=1,
                atom_element=atom_sym,
                charge_band=[band_min, band_max],
            )
        )

    return results


def select_4_heavy_atoms(
    mol_info: dict,
    *,
    require_full_ranking: bool = False,
    min_ranking_gap: float = 0.02,
    same_element: bool = True,
) -> tuple | None:
    """
    Select 4 heavy atoms for comparison/ranking tasks.
    Requirements:
      - all four atoms share an element, unless same_element=False
      - charge range > 0.15
      - gap between 1st and 2nd most negative >= 0.05 (clear winner)
      - for full rankings, every adjacent selected charge differs by >= 0.02
    Returns (selected_4_idxs: list[int], most_negative_idx: int) or None.

    The same-element requirement is what keeps the task about charges. With
    mixed elements the answer was recoverable from electronegativity alone:
    "pick the O, else the N" scored 72.3% on comparison and Kendall tau 0.725
    on ranking, and the option list printed the element of every choice.
    """
    h_charges = mol_info["heavy_charges"]
    if len(h_charges) < 4:
        return None

    if same_element:
        by_element: dict[str, dict[int, float]] = {}
        for idx, charge in h_charges.items():
            element = mol_info["mol"].GetAtomWithIdx(idx).GetSymbol()
            by_element.setdefault(element, {})[idx] = charge
        # Prefer the element whose charges span the widest range.
        candidates = [
            charges
            for charges in by_element.values()
            if len(charges) >= 4 and max(charges.values()) - min(charges.values()) > 0.15
        ]
        if not candidates:
            return None
        h_charges = max(candidates, key=lambda c: max(c.values()) - min(c.values()))

    sorted_atoms = sorted(h_charges.keys(), key=lambda i: h_charges[i])

    charge_range = h_charges[sorted_atoms[-1]] - h_charges[sorted_atoms[0]]
    if charge_range < 0.15:
        return None

    gap = h_charges[sorted_atoms[1]] - h_charges[sorted_atoms[0]]
    if gap < 0.05:
        return None

    n = len(sorted_atoms)
    if n == 4:
        selected_4 = sorted_atoms[:]
    else:
        mid = n // 2
        selected_4 = [
            sorted_atoms[0],  ## most negative
            sorted_atoms[1],  ## 2nd most negative
            sorted_atoms[mid],  ## middle
            sorted_atoms[-1],  ## most positive
        ]
        ## Deduplicate (edge case: n==5, mid==2 == second)
        seen_s: set[int] = set()
        unique: list[int] = []
        for idx in selected_4:
            if idx not in seen_s:
                unique.append(idx)
                seen_s.add(idx)
        if len(unique) < 4:
            for idx in sorted_atoms:
                if idx not in seen_s:
                    unique.append(idx)
                    seen_s.add(idx)
                if len(unique) == 4:
                    break
        selected_4 = unique[:4]

    if require_full_ranking:
        selected_charges = sorted(h_charges[index] for index in selected_4)
        if any(
            right - left < min_ranking_gap
            for left, right in zip(selected_charges, selected_charges[1:])
        ):
            return None

    return selected_4, sorted_atoms[0]


def _build_mapped_mol(mol_info: dict, display_order: list[int]):
    """
    Build mapped SMILES and related dicts for 4 atoms in display_order.
    Returns (mapped_smi, atom_map_to_idx, atom_map_to_sym, atom_charges_dict).
    """
    # Preserve the atom ordering of mol_info["mol"], which is also the ordering
    # used by heavy_charges. Canonical-SMILES re-parsing may renumber atoms.
    mol_display = Chem.RWMol(mol_info["mol"])
    for map_num, atom_idx in enumerate(display_order, start=1):
        mol_display.GetAtomWithIdx(atom_idx).SetAtomMapNum(map_num)
    mapped_smi = Chem.MolToSmiles(mol_display)

    atom_map_to_idx = {(i + 1): idx for i, idx in enumerate(display_order)}
    atom_map_to_sym = {
        mn: mol_info["mol"].GetAtomWithIdx(idx).GetSymbol() for mn, idx in atom_map_to_idx.items()
    }
    atom_charges_dict = {
        str(mn): round(mol_info["heavy_charges"][idx], 8) for mn, idx in atom_map_to_idx.items()
    }
    return mapped_smi, atom_map_to_idx, atom_map_to_sym, atom_charges_dict


def build_charge_comparison(molecules: list[dict], n_samples: int, seed: int) -> list[dict]:
    """
    MCQ A/B/C/D: which of 4 labeled atoms has the most negative charge?
    Exact A:B:C:D = 1:1:1:1 balance enforced via round-robin target position.
    """
    rng = random.Random(seed)
    shuffled = list(molecules)
    rng.shuffle(shuffled)
    ## Balanced but unpredictable: index % 4 made sample_id the answer key.
    positions = balanced_positions(n_samples, 4, rng)

    results = []
    for mol_info in shuffled:
        if len(results) >= n_samples:
            break
        prepared = prepare_molecule(mol_info)
        if prepared is None:
            continue
        mol_info = compact_molecule(prepared)
        sel = select_4_heavy_atoms(mol_info)
        if sel is None:
            continue
        selected_4, most_neg_idx = sel

        ## Force the correct atom (most_neg_idx) to target position 0/1/2/3 → A/B/C/D
        target_pos = positions[len(results)]
        others = [idx for idx in selected_4 if idx != most_neg_idx]
        rng.shuffle(others)
        display_order = place_answer(others, most_neg_idx, target_pos)

        mapped_smi, atom_map_to_idx, atom_map_to_sym, atom_charges_dict = _build_mapped_mol(
            mol_info, display_order
        )
        correct_map_num = target_pos + 1  # map num = position 1-indexed
        correct_letter = "ABCD"[target_pos]

        choices_text = "\n".join(
            f"{'ABCD'[mn - 1]}) Atom {mn} ({atom_map_to_sym[mn]})" for mn in range(1, 5)
        )

        i = len(results) + 1
        results.append(
            make_record(
                sample_id=f"charge_comparison.test.{i}",
                task="charge_comparison",
                input_text=(
                    f"{FEW_SHOT_COMPARISON}"
                    f"Which atom has the most negative Gasteiger partial charge in "
                    f"<SMILES> {mapped_smi} </SMILES>?\n"
                    f"{choices_text}\n"
                    f'Respond with JSON only: {{"answer": "A"}}, {{"answer": "B"}}, '
                    f'{{"answer": "C"}} or {{"answer": "D"}}'
                ),
                output_text=f"The answer is <ANSWER> {correct_letter} </ANSWER>.",
                raw_input=mapped_smi,
                raw_output=correct_letter,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=mol_info["sources"],
                atom_charges=atom_charges_dict,
                correct_atom_num=correct_map_num,
                atom_elements={str(k): v for k, v in atom_map_to_sym.items()},
            )
        )

    return results


def build_charge_ranking(molecules: list[dict], n_samples: int, seed: int) -> list[dict]:
    """Generative: rank 4 labeled atoms from most negative to least negative."""
    rng = random.Random(seed + 1)  ## +1 to differ from comparison shuffle
    shuffled = list(molecules)
    rng.shuffle(shuffled)

    results = []
    for mol_info in shuffled:
        if len(results) >= n_samples:
            break
        prepared = prepare_molecule(mol_info)
        if prepared is None:
            continue
        mol_info = compact_molecule(prepared)
        sel = select_4_heavy_atoms(mol_info, require_full_ranking=True)
        if sel is None:
            continue
        selected_4, _ = sel

        display_order = list(selected_4)
        rng.shuffle(display_order)

        mapped_smi, atom_map_to_idx, atom_map_to_sym, atom_charges_dict = _build_mapped_mol(
            mol_info, display_order
        )

        ## Rank map nums from most negative to least negative
        sorted_map_nums = sorted(
            atom_map_to_idx.keys(),
            key=lambda mn: mol_info["heavy_charges"][atom_map_to_idx[mn]],
        )
        correct_ranking = [str(mn) for mn in sorted_map_nums]

        atom_symbols_str = ", ".join(f"[{mn}]={atom_map_to_sym[mn]}" for mn in range(1, 5))

        i = len(results) + 1
        results.append(
            make_record(
                sample_id=f"charge_ranking.test.{i}",
                task="charge_ranking",
                input_text=(
                    f"{FEW_SHOT_RANKING}"
                    f"Rank atoms [1]–[4] from most negative to least negative "
                    f"Gasteiger partial charge in "
                    f"<SMILES> {mapped_smi} </SMILES>.\n"
                    f"Atom symbols: {atom_symbols_str}\n"
                    f'Respond with JSON only: {{"ranking": ["1","2","3","4"]}} '
                    f"(replace with the actual order, most negative first)"
                ),
                output_text=f"The ranking is <RANKING> {json.dumps(correct_ranking)} </RANKING>.",
                raw_input=mapped_smi,
                raw_output=json.dumps(correct_ranking),
                in_tag="SMILES",
                out_tag="RANKING",
                sources=mol_info["sources"],
                atom_charges=atom_charges_dict,
                correct_ranking=correct_ranking,
                atom_elements={str(k): v for k, v in atom_map_to_sym.items()},
            )
        )

    return results


def build_charge_acidic(molecules: list[dict], n_samples: int, seed: int) -> list[dict]:
    """
    MCQ: which H-donor is the most acidic?
    Proxy: highest Gasteiger partial charge on H atom.

    Four options always, and every one of them a real labelled atom of the
    molecule. Earlier editions asked over *all* the donors a molecule happened
    to have, so 90% of the questions offered two or three choices while the
    runner parsed answers against a fixed A-D: a model naming an option that did
    not exist was recorded as a plain wrong answer rather than as a response the
    parser could not use. Padding the list with invented atoms would have been
    worse -- an option whose map number is absent from the SMILES is detectable
    without any chemistry and is never the answer, which lowers the printed
    chance level from 43.3% to 25% while leaving the real one untouched.

    So molecules with fewer than four distinct H-donor atoms are skipped, and
    those with more contribute their four most acidic. Taking the top four
    rather than the winner plus three random others keeps the distractors the
    strongest available, and keeps the clear-winner gap measured against the
    same competitor it was measured against before.
    """
    rng = random.Random(seed + 2)
    shuffled = list(molecules)
    rng.shuffle(shuffled)

    ## Balanced-but-shuffled winner positions; one queue now that every
    ## question has the same four slots.
    position_queue = balanced_positions(n_samples, N_ACIDIC_OPTIONS, rng)
    position_used = 0

    results = []
    for mol_info in shuffled:
        if len(results) >= n_samples:
            break

        prepared = prepare_molecule(mol_info)
        if prepared is None:
            continue
        mol_info = prepared

        protic_hs = get_protic_hs(mol_info["mol_h"], mol_info["charges"])
        if not protic_hs:
            continue

        ## Group by donor heavy atom. NH2/NH3 hydrogens attached to the same atom
        ## are equivalent options; distinct OH/NH groups remain separate even if
        ## they share the same human-readable donor type.
        by_heavy_atom: dict[int, list] = {}
        for h_info in protic_hs:
            by_heavy_atom.setdefault(h_info["heavy_idx"], []).append(h_info)

        donor_best: list[dict] = [
            max(hs_list, key=lambda h: h["h_charge"]) for hs_list in by_heavy_atom.values()
        ]

        if len(donor_best) < N_ACIDIC_OPTIONS:
            continue

        ## The four most acidic donors, most acidic first.
        donor_best_sorted = sorted(donor_best, key=lambda h: h["h_charge"], reverse=True)[
            :N_ACIDIC_OPTIONS
        ]

        ## Clear winner: gap > 0.02 against the strongest atom actually shown.
        if donor_best_sorted[0]["h_charge"] - donor_best_sorted[1]["h_charge"] < 0.02:
            continue

        winner = donor_best_sorted[0]

        ## Force the winner to a balanced, non-predictable position
        target_pos = position_queue[position_used]
        position_used += 1

        non_winners = donor_best_sorted[1:]
        rng.shuffle(non_winners)
        options = place_answer(non_winners, winner, target_pos)
        correct_letter = "ABCD"[target_pos]

        # Donor indices come from mol_h and match mol_info["mol"] because AddHs
        # appends hydrogens. Re-parsing canonical SMILES would break that mapping.
        mol_display = Chem.RWMol(mol_info["mol"])
        for map_num, option in enumerate(options, start=1):
            mol_display.GetAtomWithIdx(option["heavy_idx"]).SetAtomMapNum(map_num)
        mapped_smi = Chem.MolToSmiles(mol_display)

        choices_text = "\n".join(
            f"{'ABCD'[j]}) H attached to atom [{j + 1}] ({opt['donor_type']})"
            for j, opt in enumerate(options)
        )

        ## Build respond instruction dynamically
        letters = list("ABCD"[:N_ACIDIC_OPTIONS])
        respond_options = ", ".join(f'{{"answer": "{letter}"}}' for letter in letters[:-1])
        respond_options += f' or {{"answer": "{letters[-1]}"}}'

        h_charges_meta = {
            str(map_num): round(opt["h_charge"], 8) for map_num, opt in enumerate(options, start=1)
        }
        donor_types_meta = {
            str(map_num): opt["donor_type"] for map_num, opt in enumerate(options, start=1)
        }

        i = len(results) + 1
        results.append(
            make_record(
                sample_id=f"charge_acidic.test.{i}",
                task="charge_acidic",
                input_text=(
                    f"{FEW_SHOT_ACIDIC}"
                    f"Which hydrogen atom is the most acidic in "
                    f"<SMILES> {mapped_smi} </SMILES>? "
                    f"(Higher Gasteiger partial charge on H → more acidic)\n"
                    f"{choices_text}\n"
                    f"Respond with JSON only: {respond_options}"
                ),
                output_text=f"The answer is <ANSWER> {correct_letter} </ANSWER>.",
                raw_input=mapped_smi,
                raw_output=correct_letter,
                in_tag="SMILES",
                out_tag="ANSWER",
                sources=mol_info["sources"],
                h_charges=h_charges_meta,
                donor_types=donor_types_meta,
                correct_donor_type=winner["donor_type"],
                correct_donor_atom=target_pos + 1,
                n_options=N_ACIDIC_OPTIONS,
            )
        )

    return results


@hydra.main(version_base=None, config_path="conf", config_name="build")
def main(cfg: DictConfig) -> None:
    chiral_path = Path(cfg.input)
    achiral_path = Path(cfg.achiral_input)

    reserved = load_reserved_skeletons(cfg.holdout) if cfg.holdout else set()

    print(f"Loading molecules from:\n  {chiral_path}\n  {achiral_path}")
    molecules = load_all_molecules(chiral_path, achiral_path, limit=cfg.limit)
    if reserved:
        before = len(molecules)
        molecules = drop_reserved(molecules, reserved, lambda m: m["smiles"], "molecule")
        require_effective_holdout(before, len(molecules), cfg.holdout)
    print(f"  Total: {len(molecules):,} molecules available\n")

    all_samples: list[dict] = []

    print(f"Building charge_sign        (n_target={cfg.n_sign}) ...")
    sign_samples = build_charge_sign(
        molecules, cfg.n_sign, cfg.seed, cfg.sign_band_min, cfg.sign_band_max
    )
    require_exact_sample_count(sign_samples, cfg.n_sign, "charge_sign")
    cnt = Counter(s["raw_output"] for s in sign_samples)
    print(f"  -> {len(sign_samples)} samples  (A={cnt['A']}, B={cnt['B']})")
    all_samples += sign_samples

    print(f"Building charge_comparison  (n_target={cfg.n_comparison}) ...")
    comp_samples = build_charge_comparison(molecules, cfg.n_comparison, cfg.seed)
    require_exact_sample_count(comp_samples, cfg.n_comparison, "charge_comparison")
    cnt = Counter(s["raw_output"] for s in comp_samples)
    print(
        f"  -> {len(comp_samples)} samples  "
        + "  ".join(f"{letter}={cnt[letter]}" for letter in "ABCD")
    )
    all_samples += comp_samples

    print(f"Building charge_ranking     (n_target={cfg.n_ranking}) ...")
    rank_samples = build_charge_ranking(molecules, cfg.n_ranking, cfg.seed)
    require_exact_sample_count(rank_samples, cfg.n_ranking, "charge_ranking")
    print(f"  -> {len(rank_samples)} samples")
    all_samples += rank_samples

    print(f"Building charge_acidic      (n_target={cfg.n_acidic}) ...")
    acidic_samples = build_charge_acidic(molecules, cfg.n_acidic, cfg.seed)
    require_exact_sample_count(acidic_samples, cfg.n_acidic, "charge_acidic")
    cnt = Counter(s["raw_output"] for s in acidic_samples)
    print(
        f"  -> {len(acidic_samples)} samples  "
        + "  ".join(f"{letter}={cnt[letter]}" for letter in "ABCD" if cnt[letter])
    )
    all_samples += acidic_samples

    print(f"\nTotal samples: {len(all_samples):,}")
    for task, count in sorted(Counter(s["task"] for s in all_samples).items()):
        print(f"  {task:<30} {count:>5}")

    validate_charge_benchmark(all_samples)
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
