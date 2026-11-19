"""Tier-0: what each task scores for a rule that does no chemistry.

Schema validation proves an artifact is well-formed. It cannot notice that the
answer became recoverable from a feature the task never meant to test — the
molecular formula, the element symbol, or the number of '@' tokens in a string.
Every rule here is a few lines, needs no model and no API, and runs in seconds,
so a task that drifts back toward triviality fails in CI rather than in review.

Run standalone:
    uv run python Branches/tier0_baselines.py
    uv run python Branches/tier0_baselines.py --json tier0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_validation import molecular_formula  # noqa: E402

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
BENCHMARKS = {
    "tautomers": ROOT / "tautomers/benchmark/benchmark.json",
    "chirality": ROOT / "chirality/benchmark/benchmark.json",
    "charges": ROOT / "charges/benchmark/benchmark.json",
}

# Ceiling a shortcut may reach before the task stops measuring what it claims.
# Chance level plus head-room for genuine signal a simple rule may legitimately
# capture; exceeding it means the label is recoverable without the chemistry.
MAX_SHORTCUT_ACCURACY = {
    "tautomer_detection": 0.65,
    "tautomer_multi_detection": 0.45,
    "chirality_rs": 0.70,
    "chirality_count": 0.40,
    "charge_sign": 0.65,
    "charge_comparison": 0.45,
}

# Tasks whose shortcut is inherent to the task definition rather than a flaw in
# how the data was built. They are still measured and reported: the number is
# the honest baseline any model must beat, and the paper must quote it.
INHERENT_SHORTCUT = {
    "chirality_convert": "inverting every '@'/'@@' token is the operation itself",
    "tautomer_enumeration": "echoing the input scores because the input is in the answer set",
    "charge_ranking": "reported as Kendall tau, not accuracy",
    # The partner of an enantiomer or diastereomer pair is made by inverting
    # '@'/'@@' tokens of the canonical reference, so comparing the two strings
    # recovers the class unless canonicalization reorders the atoms.
    "chirality_enantiomer": "partners are made by inverting stereo tokens of the canonical string",
    # Gasteiger puts more charge on an O-H hydrogen than on an N-H or S-H one,
    # so the donor element alone answers about three questions in four.
    "charge_acidic": "Gasteiger charges an O-H hydrogen above N-H and S-H",
}

_ELECTRONEGATIVITY_RANK = {
    "O": 0,
    "F": 1,
    "N": 2,
    "Cl": 3,
    "Br": 4,
    "I": 5,
    "S": 6,
    "P": 7,
    "C": 8,
}
# Donor element only. A ranking of donor types (acid before phenol before
# alcohol) is textbook chemistry, which a Level-0 rule must not use.
_DONOR_ELEMENT_RANK = {"O": 0, "N": 1, "S": 2}


def _mapped_symbols(smiles: str) -> dict[str, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        str(atom.GetAtomMapNum()): atom.GetSymbol()
        for atom in mol.GetAtoms()
        if atom.GetAtomMapNum()
    }


def _flat_skeleton(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def _potential_centers(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return len(
        Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, force=True, useLegacyImplementation=True
        )
    )


# --------------------------------------------------------------------------
# Rules: each takes the samples of one task and returns (score, description).
# --------------------------------------------------------------------------


def rule_tautomer_detection(samples: list[dict]) -> tuple[float, str]:
    hits = sum(
        (
            "Yes"
            if molecular_formula(s["pair_smiles"][0]) == molecular_formula(s["pair_smiles"][1])
            else "No"
        )
        == s["raw_output"]
        for s in samples
    )
    return hits / len(samples), "same molecular formula -> Yes"


def rule_tautomer_multi_detection(samples: list[dict]) -> tuple[float, str]:
    hits = 0
    for sample in samples:
        query = molecular_formula(sample["raw_input"])
        matching = [
            label for label in "ABCD" if molecular_formula(sample["choices"][label]) == query
        ]
        if (matching[0] if len(matching) == 1 else "A") == sample["raw_output"]:
            hits += 1
    return hits / len(samples), "pick the choice sharing the query's formula"


def rule_tautomer_enumeration(samples: list[dict]) -> tuple[float, str]:
    # Answering with the input alone: precision 1.0, recall 1/|GT|.
    jaccard = sum(1 / len(s["ground_truth_smiles"]) for s in samples) / len(samples)
    return jaccard, "answer with the input molecule alone (mean Jaccard)"


def _flip_tags(smiles: str) -> str:
    return smiles.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")


def rule_chirality_enantiomer(samples: list[dict]) -> tuple[float, str]:
    # A topology rule (skeletons differ -> C, one centre -> A, else B) scored
    # 0.667. Comparing the strings themselves scores far higher, because both
    # partners are canonical SMILES of one skeleton and differ only in tokens.
    hits = 0
    for sample in samples:
        first, second = sample["pair_smiles"]
        if _flip_tags(first) == second:
            prediction = "A"
        elif first.replace("@", "") == second.replace("@", ""):
            prediction = "B"
        else:
            prediction = "C"
        hits += prediction == sample["raw_output"]
    return hits / len(samples), "flip every tag of the first string: equal -> A, equal without tags -> B, else C"


def rule_chirality_rs(samples: list[dict]) -> tuple[float, str]:
    by_tag: dict[str, Counter] = defaultdict(Counter)
    for sample in samples:
        smiles = sample["raw_input"]
        tag = "none" if "@" not in smiles else ("@@" if "@@" in smiles else "@")
        by_tag[tag][sample["raw_output"]] += 1
    hits = sum(counts.most_common(1)[0][1] for counts in by_tag.values())
    return hits / len(samples), "majority label per stereo-tag shape"


def rule_chirality_convert(samples: list[dict]) -> tuple[float, str]:
    def canonical(smiles: str) -> str | None:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol else None

    hits = sum(canonical(_flip_tags(s["raw_input"])) == canonical(s["raw_output"]) for s in samples)
    return hits / len(samples), "swap '@' and '@@' in the input string"


def rule_chirality_count(samples: list[dict]) -> tuple[float, str]:
    # Counting '@' scored 0.992 until the displayed SMILES stopped carrying the
    # tokens. With nothing left to read off the string, the strongest rule that
    # does no chemistry is the artifact's own most common answer.
    counts = Counter(str(sample["raw_output"]) for sample in samples)
    return counts.most_common(1)[0][1] / len(samples), "always answer the most common count"


def rule_charge_sign(samples: list[dict]) -> tuple[float, str]:
    # Upper bound on element leakage: look the answer up by element, using the
    # artifact's own majority label. 0.5 means the element says nothing.
    by_element: dict[str, Counter] = defaultdict(Counter)
    for sample in samples:
        element = _mapped_symbols(sample["raw_input"]).get("1", "?")
        by_element[element][sample["raw_output"]] += 1
    hits = sum(counts.most_common(1)[0][1] for counts in by_element.values())
    return hits / len(samples), "majority label per element of the labelled atom"


def _mappable(samples: list[dict]) -> int:
    """Samples whose atom-map labels the electronegativity rule can read."""
    return sum(1 for sample in samples if _mapped_symbols(sample["raw_input"]))


def rule_charge_comparison(samples: list[dict]) -> tuple[float, str]:
    # Scored over the samples the rule could actually map: dividing by all of
    # them let an artifact whose atom maps break lower the shortcut score, so
    # the guard relaxed exactly as the data got worse.
    hits = 0
    mapped = 0
    for sample in samples:
        symbols = _mapped_symbols(sample["raw_input"])
        if not symbols:
            continue
        mapped += 1
        best = min(
            symbols,
            key=lambda key: (_ELECTRONEGATIVITY_RANK.get(symbols[key], 9), int(key)),
        )
        hits += "ABCD"[int(best) - 1] == sample["raw_output"]
    return (
        hits / mapped if mapped else 0.0
    ), "most electronegative element, ties by lowest map number"


def rule_charge_ranking(samples: list[dict]) -> tuple[float, str]:
    taus = []
    for sample in samples:
        symbols = _mapped_symbols(sample["raw_input"])
        if len(symbols) != 4:
            continue
        prediction = sorted(
            symbols, key=lambda key: (_ELECTRONEGATIVITY_RANK.get(symbols[key], 9), int(key))
        )
        truth = json.loads(sample["raw_output"])
        position = {value: index for index, value in enumerate(truth)}
        concordant = discordant = 0
        for i in range(len(prediction)):
            for j in range(i + 1, len(prediction)):
                if position[prediction[i]] < position[prediction[j]]:
                    concordant += 1
                else:
                    discordant += 1
        taus.append((concordant - discordant) / 6)
    return (sum(taus) / len(taus) if taus else 0.0), "sort by elemental electronegativity (tau)"


def rule_charge_acidic(samples: list[dict]) -> tuple[float, str]:
    hits = 0
    for sample in samples:
        symbols = _mapped_symbols(sample["raw_input"])
        best = min(symbols, key=lambda key: (_DONOR_ELEMENT_RANK.get(symbols[key], 9), int(key)))
        hits += "ABCD"[int(best) - 1] == sample["raw_output"]
    return hits / len(samples), "element of the donor atom, O > N > S, ties to the first option"


# The enumeration task is reported on two metrics, so the F1 of the same rule
# is computed here rather than by hand: a number in the manuscript with no code
# behind it is a number that drifts.
EXTRA_METRICS = {
    "tautomer_enumeration": lambda samples: {
        # Answering with the input alone: precision 1, recall 1/|GT|.
        "shortcut_f1": sum(2 / (len(s["ground_truth_smiles"]) + 1) for s in samples) / len(samples)
    }
}

RULES = {
    "tautomer_detection": rule_tautomer_detection,
    "tautomer_multi_detection": rule_tautomer_multi_detection,
    "tautomer_enumeration": rule_tautomer_enumeration,
    "chirality_enantiomer": rule_chirality_enantiomer,
    "chirality_rs": rule_chirality_rs,
    "chirality_convert": rule_chirality_convert,
    "chirality_count": rule_chirality_count,
    "charge_sign": rule_charge_sign,
    "charge_comparison": rule_charge_comparison,
    "charge_ranking": rule_charge_ranking,
    "charge_acidic": rule_charge_acidic,
}


def even_sample(items: list, sample: int) -> list:
    """At most ``sample`` items, spread across the whole list.

    Builders shuffle their output, so the head is usually representative, but
    that is a property of each builder rather than a guarantee of the format,
    and a shortcut measured on a biased slice is worse than no measurement. An
    integer stride is not enough: it collapses to 1 -- and therefore to the
    head -- for any list shorter than twice the sample, and it always drops the
    tail.
    """
    if sample <= 0 or len(items) <= sample:
        return items
    if sample == 1:
        return [items[0]]
    # Endpoints included: int(index * len/sample) never reaches the last item,
    # which is the tail-dropping this function exists to avoid.
    step = (len(items) - 1) / (sample - 1)
    return [items[round(index * step)] for index in range(sample)]


def evaluate(paths: dict[str, Path] | None = None, sample: int | None = None) -> list[dict]:
    """Run every rule against the committed artifacts.

    ``sample`` caps how many items per task are measured, which is what makes
    the check affordable on a multi-million-sample training shard.
    """
    paths = paths or BENCHMARKS
    by_task: dict[str, list[dict]] = defaultdict(list)
    for path in paths.values():
        if not Path(path).exists():
            # Silence here would shrink the guard to whatever happens to be on
            # disk and still report success.
            print(f"WARNING: {path} is missing; its tasks are not measured")
            continue
        for item in json.loads(Path(path).read_text(encoding="utf-8")):
            by_task[item["task"]].append(item)

    if sample is not None:
        for task, items in by_task.items():
            by_task[task] = even_sample(items, sample)

    report = []
    for task, rule in RULES.items():
        samples = by_task.get(task)
        if not samples:
            continue
        score, description = rule(samples)
        entry = {
            "task": task,
            # What the rule scored over, which is not always every sample:
            # charge_comparison skips those whose atom maps it cannot read.
            "n": len(samples) if task != "charge_comparison" else _mappable(samples),
            "shortcut_score": round(score, 4),
            "rule": description,
        }
        limit = MAX_SHORTCUT_ACCURACY.get(task)
        if limit is not None:
            entry["limit"] = limit
            entry["over_limit"] = score > limit
        if task in INHERENT_SHORTCUT:
            entry["inherent"] = INHERENT_SHORTCUT[task]
        for name, value in EXTRA_METRICS.get(task, lambda _: {})(samples).items():
            entry[name] = round(value, 4)
        report.append(entry)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    parser.add_argument(
        "--benchmark",
        action="append",
        type=Path,
        help="artifact to measure instead of the committed 55k set; repeatable. "
        "The training shards are never checked otherwise",
    )
    parser.add_argument(
        "--sample",
        type=int,
        help="measure at most this many items per task, taken at an even stride "
        "(for large shards). Rules fitted in-sample, such as the majority label "
        "per stereo-tag shape, read high on a small sample: use tens of thousands",
    )
    args = parser.parse_args()

    paths = {str(path): path for path in args.benchmark} if args.benchmark else None
    report = evaluate(paths, args.sample)
    if not report:
        # evaluate() has already named each missing artifact. A guard that
        # measured nothing has not passed: returning 0 here would let CI read
        # "no artifacts on disk" as "no shortcuts found".
        print("No benchmark artifact could be read — nothing was measured.")
        return 1
    width = max(len(entry["task"]) for entry in report)
    print(f"{'task':<{width}}  {'n':>6}  {'tier-0':>7}  {'limit':>6}  rule")
    print("-" * (width + 60))
    over = []
    for entry in report:
        limit = entry.get("limit")
        flag = ""
        if entry.get("over_limit"):
            flag = "  <-- OVER LIMIT"
            over.append(entry["task"])
        elif "inherent" in entry:
            flag = f"  ({entry['inherent']})"
        print(
            f"{entry['task']:<{width}}  {entry['n']:>6}  {entry['shortcut_score']:>7.3f}  "
            f"{('' if limit is None else f'{limit:.2f}'):>6}  {entry['rule']}{flag}"
        )

    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved -> {args.json}")

    if over:
        print(f"\nFAIL: shortcut exceeds its limit for {', '.join(over)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
