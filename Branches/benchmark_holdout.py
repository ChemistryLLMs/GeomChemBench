"""Keeping a fine-tuning shard disjoint from the evaluation set.

A different random seed only reshuffles the same pool, which is not a split.
Measured on ``chirality_convert``: drawing the evaluation set with seed 42 and a
training shard with seed 1337 from the same pool put 13.4% of the evaluation
prompts into a 20k shard and 34.1% into a 50k one -- verbatim, answer included
-- and the share grows linearly with the shard until it reaches every one of
them.

Leakage also happens without a single prompt repeating. Two members of one
tautomer group produce the identical RDKit tautomer set 70% of the time, so a
shard that covers every group teaches the evaluation answer under a different
question. The unit of the split is therefore the *structure a question is
about*, not the sample: a training pool must drop every structure the released
evaluation artifacts already use.

Structures are keyed by their stereo-free canonical skeleton so that a molecule
cannot re-enter a shard as a differently written, differently labelled, or
differently configured copy of itself. The chirality pool is already
deduplicated on exactly this key (``generate_chiral_data.py`` keeps one
molecule per achiral scaffold), and the charge tasks draw from the same CSVs,
so one key space covers all three sub-benchmarks.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from rdkit import Chem, rdBase

# Released evaluation artifacts, relative to the Branches/ directory.
EVAL_ARTIFACT_GLOB = "*/benchmark/benchmark.json"


def skeleton_key(smiles) -> str | None:
    """Return the stereo-free, map-free canonical SMILES, or None if unparsable.

    Atom map numbers are stripped because the charge tasks label their atoms
    with them, and stereochemistry is removed because the chirality tasks turn
    one skeleton into several stereoisomers.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)


def sample_structures(sample: dict) -> list[str]:
    """Every SMILES a sample shows to the model or accepts as its answer.

    Distractors count: they appear verbatim in an evaluation prompt, so a shard
    that trains on them has seen part of that prompt.
    """
    found: list[str] = []
    pair = sample.get("pair_smiles")
    if isinstance(pair, list):
        found.extend(item for item in pair if isinstance(item, str))
    choices = sample.get("choices")
    if isinstance(choices, dict):
        found.extend(item for item in choices.values() if isinstance(item, str))
    ground_truth = sample.get("ground_truth_smiles")
    if isinstance(ground_truth, list):
        found.extend(item for item in ground_truth if isinstance(item, str))
    raw_input = sample.get("raw_input")
    # For pair tasks raw_input is the JSON encoding of pair_smiles, already read.
    if isinstance(raw_input, str) and not isinstance(pair, list):
        found.append(raw_input)
    if sample.get("task") == "chirality_convert" and isinstance(sample.get("raw_output"), str):
        found.append(sample["raw_output"])
    return found


def resolve_artifacts(source) -> list[Path]:
    """The evaluation artifacts named by a file path or a directory."""
    path = Path(source)
    if path.is_dir():
        return sorted(path.glob(EVAL_ARTIFACT_GLOB))
    return [path]


def holdout_skeletons(source) -> tuple[set[str], list[Path]]:
    """Skeletons reserved for evaluation, plus the artifacts they came from.

    Every sub-benchmark is read, not just the matching one: the chirality and
    charge tasks are generated from the same molecule CSVs, so a structure held
    out of one is reachable from the other.
    """
    artifacts = resolve_artifacts(source)
    if not artifacts:
        raise FileNotFoundError(f"no evaluation artifact found at {source}")
    reserved: set[str] = set()
    for artifact in artifacts:
        samples = json.loads(Path(artifact).read_text(encoding="utf-8"))
        for sample in samples:
            for smiles in sample_structures(sample):
                key = skeleton_key(smiles)
                if key:
                    reserved.add(key)
    return reserved, artifacts


def load_reserved_skeletons(source) -> set[str]:
    """Read the holdout and report which artifacts and how many structures."""
    reserved, artifacts = holdout_skeletons(source)
    print(f"Holdout: {len(reserved):,} evaluation structures reserved from")
    for artifact in artifacts:
        print(f"  {artifact}")
    return reserved


def drop_reserved(items: Iterable, reserved: set[str], smiles_of=None, label: str = "pool") -> list:
    """Return the items whose structure is not reserved for evaluation.

    ``smiles_of`` extracts the SMILES from one item; it defaults to the item
    itself, for pools that are plain lists of SMILES.
    """
    items = list(items)
    if not reserved:
        return items
    smiles_of = smiles_of or (lambda item: item)
    kept = [item for item in items if skeleton_key(smiles_of(item)) not in reserved]
    print(
        f"  Holdout: {len(items) - len(kept):,} of {len(items):,} {label} "
        "entries reserved for evaluation"
    )
    return kept


def drop_reserved_groups(groups: dict, reserved: set[str], label: str = "groups") -> dict:
    """Drop whole tautomer groups, not individual members.

    Members of one group answer for each other: keeping the siblings of a
    reserved molecule would still teach its enumeration answer.
    """
    if not reserved:
        return groups
    kept = {
        key: info
        for key, info in groups.items()
        if not any(skeleton_key(smiles) in reserved for smiles in info["smiles"])
    }
    print(f"  Holdout: {len(groups) - len(kept):,} of {len(groups):,} {label} reserved")
    return kept


def require_effective_holdout(before: int, after: int, source) -> None:
    """Fail when a configured holdout removed nothing.

    Nothing removed means the artifacts and the pool do not describe the same
    molecules -- a wrong path, or a pool regenerated after the evaluation set --
    and the shard would be built with a guarantee that was never applied.
    """
    if after == before:
        raise RuntimeError(
            f"holdout={source} removed nothing from a pool of {before:,} entries; "
            "the evaluation artifacts and this pool do not share any structure"
        )


def find_holdout_leaks(samples: Iterable[dict], reserved: set[str], limit: int = 20) -> list[str]:
    """Sample ids in ``samples`` that reuse a structure reserved for evaluation."""
    leaks: list[str] = []
    for sample in samples:
        if any(skeleton_key(smiles) in reserved for smiles in sample_structures(sample)):
            leaks.append(str(sample.get("sample_id")))
            if len(leaks) >= limit:
                break
    return leaks
