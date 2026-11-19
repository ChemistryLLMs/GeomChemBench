"""Fail-fast validation for generated benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# v4/v3 add structured molecule pairs to the tautomer tasks, shortcut-resistant
# atom selection to the charge tasks, and pinned stereo perception to chirality.
# charge-v5 fixes charge_acidic at four real options: earlier editions asked over
# however many donors a molecule had, so 90% of the questions offered two or
# three while the runner parsed against a fixed A-D, and an answer naming an
# option that did not exist was scored as merely wrong instead of unparsable.
TAUTOMER_SCHEMA_VERSION = "tautomer-v4"
CHARGE_SCHEMA_VERSION = "charge-v5"
CHIRALITY_SCHEMA_VERSION = "chirality-v4"
STEREO_PERCEPTION_MODE = "rdkit.legacy"
# How a two-molecule sample was assembled. Positives come from one tautomer
# group; negatives are matched on molecular formula where the pool allows it,
# and fall back to pure similarity otherwise.
PAIR_KINDS = {"same_group", "formula_matched", "similarity_only"}
NEGATIVE_PAIR_KINDS = {"formula_matched", "similarity_only"}
TAUTOMER_ENUMERATOR_NAME = "rdkit.TautomerEnumerator"
TAUTOMER_ENUMERATOR_MAX_TAUTOMERS = 101
TAUTOMER_ENUMERATOR_MAX_TRANSFORMS = 1000
CHARGE_RANKING_MIN_GAP = 0.02
# Every acidity option is a real labelled atom, so the count is fixed rather
# than whatever the molecule happened to offer.
CHARGE_ACIDIC_OPTIONS = 4
# Bump whenever a validator rule changes, so cached "already validated" stamps
# for unchanged artifacts are invalidated.
VALIDATOR_VERSION = "validator-v8"


def molecular_formula(smiles: str) -> str | None:
    """Return the Hill-notation molecular formula, or None for invalid SMILES."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return rdMolDescriptors.CalcMolFormula(mol) if mol else None


def structured_pair_errors(sample: dict, sample_id: str) -> list[str]:
    """Check that a two-molecule sample is unambiguous.

    Pairs are stored as a list and rendered in separate tags so that a dot
    inside a salt can never be mistaken for the separator between molecules.
    """
    errors: list[str] = []
    pair = sample.get("pair_smiles")
    if not isinstance(pair, list) or len(pair) != 2:
        return [f"{sample_id}: pair_smiles must contain exactly two SMILES"]
    try:
        raw_pair = json.loads(sample.get("raw_input", ""))
    except (TypeError, json.JSONDecodeError):
        raw_pair = None
    if raw_pair != pair:
        errors.append(f"{sample_id}: raw_input must be the JSON-encoded pair_smiles")
    prompt = sample.get("input", "")
    if f"<SMILES_1> {pair[0]} </SMILES_1>" not in prompt:
        errors.append(f"{sample_id}: first molecule is missing from its dedicated tag")
    if f"<SMILES_2> {pair[1]} </SMILES_2>" not in prompt:
        errors.append(f"{sample_id}: second molecule is missing from its dedicated tag")
    return errors


def canonical_smiles(smiles: str) -> str | None:
    """Return an isomeric canonical SMILES without tautomer normalization."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def _legacy_chiral_centers(mol) -> list[tuple[int, str]]:
    """Return assigned tetrahedral centres using the benchmark's pinned mode."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.FindMolChiralCenters(
        mol,
        includeUnassigned=False,
        useLegacyImplementation=True,
    )


def _potential_chiral_centers(smiles: str, *, legacy: bool = True) -> list | None:
    """Tetrahedral centres RDKit perceives as stereogenic, assigned or not.

    None means the structure could not be parsed, or the requested perception
    raised -- the current CIP implementation does so on some large ring systems.
    """
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    try:
        return Chem.FindMolChiralCenters(
            mol,
            includeUnassigned=True,
            force=True,
            useLegacyImplementation=legacy,
        )
    except Exception:
        return None


def _stereo_free_smiles(smiles: str) -> str | None:
    """Canonical SMILES with every stereo token removed."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def _invert_all_tetrahedral_centers(smiles: str) -> str | None:
    """Return canonical SMILES after inverting every encoded tetrahedral centre."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CW)
    inverted = Chem.MolToSmiles(mol, isomericSmiles=True)
    # A small class of highly bridged structures oscillates between two
    # stereoisomeric SMILES on repeated RDKit parse/write cycles. Such a target
    # is not a stable answer key and must be rejected.
    return inverted if canonical_smiles(inverted) == inverted else None


def enantiomer_relationship(first_smiles, second_smiles) -> str | None:
    """Which of A/B/C a two-molecule pair is, or None if it is one molecule twice.

    The answer key for chirality_enantiomer, in one place because the builder
    and the validator must not decide it differently. They did: the builder
    compared skeletons with RemoveStereochemistry and the validator with
    ``isomericSmiles=False``, which also drops isotope labels. A pair differing
    only in an [18F] therefore looked structurally different to one and
    identical to the other, and a finished 1.2M-sample build was rejected over
    a single such pair -- twice, because the first repair mirrored the wrong
    one of the two comparisons.

    ``None`` is not an error here: it says the two molecules are the same
    stereoisomer, which the caller decides what to do about.
    """
    first = Chem.MolFromSmiles(str(first_smiles).strip())
    second = Chem.MolFromSmiles(str(second_smiles).strip())
    if first is None or second is None:
        return None
    if Chem.MolToSmiles(first, isomericSmiles=False) != Chem.MolToSmiles(
        second, isomericSmiles=False
    ):
        return "C"
    second_stereo = Chem.MolToSmiles(second, isomericSmiles=True)
    if Chem.MolToSmiles(first, isomericSmiles=True) == second_stereo:
        return None
    if _invert_all_tetrahedral_centers(first_smiles) == second_stereo:
        return "A"
    return "B"


def _record_sample_id(sample: dict, seen: set[str], errors: list[str]) -> str:
    """Validate and record a sample identifier for cache-safe artifacts."""
    sample_id = sample.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        errors.append("<missing sample_id>: sample_id must be a non-empty string")
        return "<missing sample_id>"
    if sample_id in seen:
        errors.append(f"{sample_id}: duplicate sample_id")
    else:
        seen.add(sample_id)
    return sample_id


def require_exact_sample_count(samples: list[dict], expected: int, task: str) -> None:
    """Fail when a builder silently exhausts its source pool before its target."""
    expected = int(expected)
    actual = len(samples)
    if actual != expected:
        raise RuntimeError(
            f"{task}: requested {expected:,} samples but built {actual:,}; "
            "increase the source pool or lower the requested count"
        )


def require_class_capacity(available: int, required: int, task: str, label: str) -> None:
    """Fail when one answer class cannot be filled from the source pool.

    A total-count check is not enough on its own: a builder that derives one
    class as "whatever is left" still hits its target while the label mix
    collapses, and a constant answer then beats the task.
    """
    if available < required:
        raise RuntimeError(
            f"{task}: answer class {label!r} needs {required:,} samples but the pool "
            f"offers {available:,}; increase the source pool or lower the requested count"
        )


def enumerate_rdkit_tautomers(smiles: str) -> list[str] | None:
    """Return the complete, deterministic RDKit tautomer set or None if truncated."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None
        enumerator = rdMolStandardize.TautomerEnumerator()
        # The benchmark admits at most 100 forms. Stopping at the 101st rejects an
        # ineligible molecule without spending time enumerating a huge tautomer space.
        enumerator.SetMaxTautomers(TAUTOMER_ENUMERATOR_MAX_TAUTOMERS)
        enumerator.SetMaxTransforms(TAUTOMER_ENUMERATOR_MAX_TRANSFORMS)
        result = enumerator.Enumerate(mol)
        if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
            return None
        return sorted({Chem.MolToSmiles(tautomer, isomericSmiles=True) for tautomer in result})


@lru_cache(maxsize=200_000)
def _cached_enumeration(smiles: str) -> tuple[str, ...] | None:
    """Memoised enumeration: one query is checked against several distractors."""
    result = enumerate_rdkit_tautomers(smiles)
    return tuple(result) if result is not None else None


def _enumerator_connects(first: str, second: str) -> bool:
    """Whether RDKit reaches either molecule from the other.

    The relation is not symmetric -- one molecule can enumerate to a single
    form while that form enumerates back to nine including it -- so both
    directions are tried. A truncated enumeration returns None and cannot
    settle the question either way.
    """
    first_canonical, second_canonical = canonical_smiles(first), canonical_smiles(second)
    if not first_canonical or not second_canonical:
        return False
    forward = _cached_enumeration(first_canonical)
    if forward and second_canonical in set(forward):
        return True
    backward = _cached_enumeration(second_canonical)
    return bool(backward and first_canonical in set(backward))


def _raise_if_errors(kind: str, errors: list[str]) -> None:
    if not errors:
        return
    preview = "\n".join(f"  - {error}" for error in errors[:20])
    remainder = len(errors) - 20
    suffix = f"\n  ... and {remainder} more" if remainder > 0 else ""
    raise ValueError(f"Invalid {kind} benchmark ({len(errors)} errors):\n{preview}{suffix}")


def validate_tautomer_benchmark(samples: Iterable[dict]) -> None:
    """Validate schema and structural-identity invariants for tautomer tasks."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for sample in samples:
        sample_id = _record_sample_id(sample, seen_ids, errors)
        if sample.get("schema_version") != TAUTOMER_SCHEMA_VERSION:
            errors.append(f"{sample_id}: missing schema {TAUTOMER_SCHEMA_VERSION}")
            continue

        task = sample.get("task")
        if task == "tautomer_detection":
            pair_errors = structured_pair_errors(sample, sample_id)
            errors.extend(pair_errors)
            pair = sample.get("pair_smiles")
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            canonical = [canonical_smiles(smiles) for smiles in pair]
            if None in canonical:
                errors.append(f"{sample_id}: invalid SMILES in pair_smiles")
            elif canonical[0] == canonical[1]:
                errors.append(f"{sample_id}: pair contains the same molecular structure")
            pair_kind = sample.get("pair_kind")
            if pair_kind not in PAIR_KINDS:
                errors.append(f"{sample_id}: pair_kind must be one of {sorted(PAIR_KINDS)}")
            else:
                # How the pair was assembled decides the answer: positives come
                # from one tautomer group, negatives from another. Leaving the
                # two unlinked let a formula-matched negative be relabelled
                # "Yes" -- the formulas match by construction -- and pass.
                expected_answer = "Yes" if pair_kind == "same_group" else "No"
                if sample.get("raw_output") != expected_answer:
                    errors.append(
                        f"{sample_id}: pair_kind {pair_kind!r} requires "
                        f"answer {expected_answer!r}, found {sample.get('raw_output')!r}"
                    )
            # A positive pair is a pair of tautomers, which are isomers.
            if sample.get("raw_output") == "Yes" and molecular_formula(
                pair[0]
            ) != molecular_formula(pair[1]):
                errors.append(f"{sample_id}: tautomer pair does not share a molecular formula")
            # The builder rejects a negative the enumerator reaches in either
            # direction, and the manuscript states that of the released
            # artifact. Enforcing it here is what keeps that sentence true
            # after a change to the builder: nothing else looks.
            if sample.get("raw_output") == "No" and _enumerator_connects(pair[0], pair[1]):
                errors.append(f"{sample_id}: negative pair is reachable by the tautomer enumerator")

        elif task == "tautomer_multi_detection":
            choices = sample.get("choices")
            if not isinstance(choices, dict) or set(choices) != set("ABCD"):
                errors.append(f"{sample_id}: choices must contain A/B/C/D")
                continue
            query = canonical_smiles(sample.get("raw_input", ""))
            canonical_choices = [canonical_smiles(choices[label]) for label in "ABCD"]
            if query is None or None in canonical_choices:
                errors.append(f"{sample_id}: invalid query or choice SMILES")
                continue
            if len(set(canonical_choices)) != 4:
                errors.append(f"{sample_id}: choices are not structurally unique")
            correct_label = sample.get("raw_output")
            if correct_label not in choices:
                errors.append(f"{sample_id}: invalid correct answer label")
            elif canonical_smiles(choices[correct_label]) == query:
                errors.append(f"{sample_id}: correct choice is identical to the query")
            if sample.get("distractor_kind") not in NEGATIVE_PAIR_KINDS:
                errors.append(
                    f"{sample_id}: distractor_kind must be one of {sorted(NEGATIVE_PAIR_KINDS)}"
                )
            # hard_negatives fills both the detection negatives and these
            # distractors, so a regression on this path has to be caught here
            # too: a distractor the enumerator reaches is a second correct
            # answer to a single-answer question.
            for label in "ABCD":
                if label != correct_label and _enumerator_connects(
                    sample.get("raw_input", ""), choices[label]
                ):
                    errors.append(
                        f"{sample_id}: distractor {label} is reachable by the tautomer "
                        "enumerator, so the question has two correct answers"
                    )
            if correct_label in choices and molecular_formula(
                choices[correct_label]
            ) != molecular_formula(sample.get("raw_input", "")):
                errors.append(f"{sample_id}: keyed tautomer does not share the query formula")

        elif task == "tautomer_enumeration":
            ground_truth = sample.get("ground_truth_smiles")
            if not isinstance(ground_truth, list):
                errors.append(f"{sample_id}: ground_truth_smiles must be a list")
                continue
            canonical = [canonical_smiles(smiles) for smiles in ground_truth]
            if None in canonical:
                errors.append(f"{sample_id}: invalid enumeration SMILES")
            # raw_output is dot-joined and the scorer splits predictions on the
            # dot, so a multi-fragment structure here would silently turn one
            # answer into two. The builder rejects them; nothing re-checked it.
            if any("." in str(smiles) for smiles in ground_truth):
                errors.append(f"{sample_id}: enumeration ground truth contains a dot")
            elif len(canonical) != len(set(canonical)):
                errors.append(f"{sample_id}: canonical duplicates in enumeration ground truth")
            elif len(canonical) < 2:
                errors.append(f"{sample_id}: enumeration requires at least two structures")
            if sample.get("enumeration_engine") != TAUTOMER_ENUMERATOR_NAME:
                errors.append(f"{sample_id}: unsupported enumeration engine")
            if sample.get("enumeration_engine_version") != rdBase.rdkitVersion:
                errors.append(
                    f"{sample_id}: enumeration engine version must be {rdBase.rdkitVersion}"
                )
            if sample.get("enumeration_max_tautomers") != TAUTOMER_ENUMERATOR_MAX_TAUTOMERS:
                errors.append(f"{sample_id}: unexpected enumeration tautomer limit")
            if sample.get("enumeration_max_transforms") != TAUTOMER_ENUMERATOR_MAX_TRANSFORMS:
                errors.append(f"{sample_id}: unexpected enumeration transform limit")
            expected = enumerate_rdkit_tautomers(sample.get("raw_input", ""))
            if expected is None:
                errors.append(f"{sample_id}: RDKit enumeration failed or was truncated")
            elif canonical and set(canonical) != set(expected):
                errors.append(f"{sample_id}: ground truth is not the complete RDKit tautomer set")
        else:
            errors.append(f"{sample_id}: unsupported tautomer task {task!r}")

    _raise_if_errors("tautomer", errors)


def validate_charge_benchmark(samples: Iterable[dict]) -> None:
    """Validate charge schemas, mapped atoms, and answers derived from charges."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for sample in samples:
        sample_id = _record_sample_id(sample, seen_ids, errors)
        if sample.get("schema_version") != CHARGE_SCHEMA_VERSION:
            errors.append(f"{sample_id}: missing schema {CHARGE_SCHEMA_VERSION}")
            continue

        task = sample.get("task")
        expected_count = {
            "charge_sign": 1,
            "charge_comparison": 4,
            "charge_ranking": 4,
            "charge_acidic": sample.get("n_options"),
        }.get(task)
        if expected_count is None:
            errors.append(f"{sample_id}: unsupported charge task {task!r}")
            continue

        if task == "charge_acidic" and expected_count != CHARGE_ACIDIC_OPTIONS:
            errors.append(f"{sample_id}: n_options must be {CHARGE_ACIDIC_OPTIONS}")
            continue

        expected = {str(index) for index in range(1, expected_count + 1)}
        charge_field = "h_charges" if task == "charge_acidic" else "atom_charges"
        charge_values = sample.get(charge_field)
        if not isinstance(charge_values, dict) or set(charge_values) != expected:
            errors.append(f"{sample_id}: {charge_field} keys must be {sorted(expected)}")
            charge_values = None
        elif not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in charge_values.values()
        ):
            errors.append(f"{sample_id}: {charge_field} values must be finite numbers")
            charge_values = None

        mol = Chem.MolFromSmiles(sample.get("raw_input", ""))
        maps = (
            {str(atom.GetAtomMapNum()) for atom in mol.GetAtoms() if atom.GetAtomMapNum()}
            if mol
            else set()
        )
        if maps != expected:
            errors.append(f"{sample_id}: atom-map labels {sorted(maps)} != {sorted(expected)}")

        if task == "charge_acidic":
            donor_types = sample.get("donor_types")
            if not isinstance(donor_types, dict) or set(donor_types) != expected:
                errors.append(f"{sample_id}: donor_types keys must be {sorted(expected)}")
            valid_letters = set("ABCD"[:expected_count])
            if sample.get("raw_output") not in valid_letters:
                errors.append(f"{sample_id}: answer is outside the available choices")
            elif charge_values:
                answer_map = str("ABCD".index(sample["raw_output"]) + 1)
                if charge_values[answer_map] != max(charge_values.values()):
                    errors.append(f"{sample_id}: answer does not match the largest H charge")
        elif task == "charge_sign":
            if sample.get("raw_output") not in {"A", "B"}:
                errors.append(f"{sample_id}: sign answer must be A or B")
            elif charge_values and charge_values["1"] != 0:
                expected_answer = "A" if charge_values["1"] > 0 else "B"
                if sample["raw_output"] != expected_answer:
                    errors.append(f"{sample_id}: sign answer does not match atom charge")
        elif task == "charge_comparison":
            if sample.get("raw_output") not in set("ABCD"):
                errors.append(f"{sample_id}: comparison answer must be A, B, C, or D")
            elif charge_values:
                answer_map = str("ABCD".index(sample["raw_output"]) + 1)
                if charge_values[answer_map] != min(charge_values.values()):
                    errors.append(f"{sample_id}: answer does not match the most negative charge")
        elif task == "charge_ranking":
            try:
                ranking = json.loads(sample.get("raw_output", ""))
            except (TypeError, json.JSONDecodeError):
                ranking = None
            if not isinstance(ranking, list) or set(ranking) != expected or len(ranking) != 4:
                errors.append(f"{sample_id}: ranking must be a permutation of 1--4")
            elif charge_values:
                ranked_charges = [charge_values[key] for key in ranking]
                if ranked_charges != sorted(ranked_charges):
                    errors.append(f"{sample_id}: ranking does not match atom charges")
                elif any(
                    right - left < CHARGE_RANKING_MIN_GAP
                    for left, right in zip(ranked_charges, ranked_charges[1:])
                ):
                    errors.append(
                        f"{sample_id}: adjacent ranking charges differ by less than "
                        f"{CHARGE_RANKING_MIN_GAP}"
                    )

    _raise_if_errors("charge", errors)


def validate_chirality_benchmark(samples: Iterable[dict]) -> None:
    """Validate chirality schemas and unambiguous structured molecule pairs."""
    errors: list[str] = []
    supported = {
        "chirality_enantiomer",
        "chirality_rs",
        "chirality_convert",
        "chirality_count",
    }
    seen_ids: set[str] = set()
    for sample in samples:
        sample_id = _record_sample_id(sample, seen_ids, errors)
        if sample.get("schema_version") != CHIRALITY_SCHEMA_VERSION:
            errors.append(f"{sample_id}: missing schema {CHIRALITY_SCHEMA_VERSION}")
            continue
        task = sample.get("task")
        if task not in supported:
            errors.append(f"{sample_id}: unsupported chirality task {task!r}")
            continue
        if sample.get("stereo_perception") != STEREO_PERCEPTION_MODE:
            errors.append(f"{sample_id}: stereo_perception must be {STEREO_PERCEPTION_MODE}")
        molecule = None
        if task == "chirality_enantiomer":
            pair = sample.get("pair_smiles")
            if not isinstance(pair, list) or len(pair) != 2:
                errors.append(f"{sample_id}: pair_smiles must contain exactly two SMILES")
                continue
            parsed_pair = [
                Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None for smiles in pair
            ]
            if any(mol is None for mol in parsed_pair):
                errors.append(f"{sample_id}: pair_smiles contains invalid SMILES")
                continue
            errors.extend(structured_pair_errors(sample, sample_id))
            first, second = parsed_pair
            molecule = first

            expected_answer = enantiomer_relationship(pair[0], pair[1])
            if expected_answer is None:
                errors.append(f"{sample_id}: pair contains the same stereoisomer twice")
            if expected_answer is not None and sample.get("raw_output") != expected_answer:
                errors.append(
                    f"{sample_id}: answer {sample.get('raw_output')!r} does not match "
                    f"the molecular relationship ({expected_answer})"
                )
        else:
            raw_input = sample.get("raw_input", "")
            molecule = Chem.MolFromSmiles(raw_input) if isinstance(raw_input, str) else None
            if molecule is None:
                errors.append(f"{sample_id}: raw_input contains invalid SMILES")
                continue

        centers = _legacy_chiral_centers(molecule)
        expected_config = [{"atom_idx": atom_idx, "config": config} for atom_idx, config in centers]
        if sample.get("n_centers") != len(centers):
            errors.append(f"{sample_id}: n_centers does not match RDKit ground truth")
        if sample.get("rs_config") != expected_config:
            errors.append(f"{sample_id}: rs_config does not match RDKit ground truth")

        if task == "chirality_rs":
            if len(centers) == 0:
                expected_answer = "C"
            elif len(centers) == 1:
                expected_answer = "A" if centers[0][1] == "R" else "B"
            else:
                expected_answer = None
                errors.append(f"{sample_id}: chirality_rs requires zero or one assigned centre")
            if expected_answer is not None and sample.get("raw_output") != expected_answer:
                errors.append(
                    f"{sample_id}: answer {sample.get('raw_output')!r} != {expected_answer!r}"
                )
        elif task == "chirality_convert":
            expected = _invert_all_tetrahedral_centers(sample.get("raw_input", ""))
            actual = sample.get("raw_output")
            if (
                expected is None
                or not isinstance(actual, str)
                or canonical_smiles(actual) != actual
                or actual != expected
            ):
                errors.append(f"{sample_id}: raw_output is not the complete enantiomer")
        elif task == "chirality_count":
            # The question is only non-trivial while the configuration is
            # absent: with the tokens present, counting '@' answered 99.2% of it.
            raw_input = sample.get("raw_input", "")
            if _stereo_free_smiles(raw_input) != raw_input:
                errors.append(f"{sample_id}: count input must be the canonical stereo-free SMILES")
            potential = _potential_chiral_centers(raw_input)
            if potential is None:
                errors.append(f"{sample_id}: count input could not be re-parsed")
            else:
                if str(sample.get("raw_output")) != str(len(potential)):
                    errors.append(f"{sample_id}: count answer does not match RDKit ground truth")
                if sample.get("n_potential_centers") != len(potential):
                    errors.append(
                        f"{sample_id}: n_potential_centers does not match RDKit ground truth"
                    )
                # Re-deriving the key the way the builder did proves only that
                # the two agree. The legacy perception is documented as
                # incorrect for dependent stereocentres, so a sample the two
                # implementations count differently has no defensible answer.
                modern = _potential_chiral_centers(raw_input, legacy=False)
                if modern is not None and len(modern) != len(potential):
                    errors.append(
                        f"{sample_id}: stereo perception modes disagree on the centre count "
                        f"({len(potential)} legacy vs {len(modern)} current)"
                    )

    _raise_if_errors("chirality", errors)


def validate_cached(path: Path, samples: list[dict], validator) -> bool:
    """Validate ``samples`` unless an unchanged artifact was already validated.

    Re-running full validation costs ~140 s per 15k tautomer samples: an RDKit
    enumeration for every enumeration sample, for both directions of every
    negative pair, and for all three distractors of every multiple-choice item,
    which is the part that dominates. Enumerations are memoised within a run,
    not across runs, so on an 815k shard this is ~2 hours added to *every*
    invocation, including a ten-sample smoke test.
    A sidecar stamp keyed on the file digest, the validator version and the
    RDKit version keeps the guarantee while paying for it once. RDKit belongs in
    the key because the verdict depends on it: the tautomer validator rejects a
    sample whose enumeration engine version differs from the installed one, so a
    stamp that ignored RDKit would skip the check that exists to catch exactly
    that upgrade.
    """
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stamp_path = path.with_suffix(path.suffix + ".validated")
    if stamp_path.exists():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stamp = {}
        if (
            stamp.get("sha256") == digest
            and stamp.get("validator") == VALIDATOR_VERSION
            and stamp.get("rdkit") == rdBase.rdkitVersion
        ):
            return False

    validator(samples)
    tmp_path = stamp_path.with_suffix(stamp_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(
            {
                "sha256": digest,
                "validator": VALIDATOR_VERSION,
                "rdkit": rdBase.rdkitVersion,
            }
        ),
        encoding="utf-8",
    )
    tmp_path.replace(stamp_path)
    return True
