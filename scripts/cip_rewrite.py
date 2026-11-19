#!/usr/bin/env python3
"""Does a model read the configuration of a stereocentre, or only its token?

In SMILES the chirality token of a centre (@ or @@) is relative to the order in
which its neighbours are written: the same molecule, written from another atom,
can carry the other token on the same centre with the same configuration. A
model that assigns R/S from the structure answers every writing of a molecule
alike; one that has tied the token to a letter changes its answer with the
token.

build: from the CIP task (chirality_rs) of the benchmark, the first N questions
with one stereocentre, each in five writings -- the benchmark's own, two random
SMILES with @ on the centre and two with @@ -- in the benchmark's prompt, with
the benchmark's answer key. Every writing is checked to give the key's label by
the perception that computed it (RDKit legacy CIP); a molecule for which one
does not is left out.

  .venv/bin/python scripts/cip_rewrite.py build --n 200
      -> Branches/chirality/benchmark/benchmark_cip_rewrite.json

analyse: per model, from the runner's results file
(Branches/chirality/benchmark/results/<model>_cip_rewrite.json):
  accuracy per writing; how often all five writings of a molecule get the same
  answer, and how often two writings agree when they carry the same token and
  when they carry the other; and whether the answer follows the configuration
  (P(answer R | true R) - P(answer R | true S)) or the token (P(answer R | @) -
  P(answer R | @@)), each with a 95% interval from a bootstrap over molecules
  and a permutation p-value.

  .venv/bin/python scripts/cip_rewrite.py analyse qwen25_7b qwen35_9b qwen35_27b \
      codex_gpt_56_luna_low codex_gpt_56_sol_low
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "Branches/chirality/benchmark"
OUT = BENCH / "benchmark_cip_rewrite.json"
TASK = "chirality_rs"
LETTER = {"R": "A", "S": "B", "No": "C"}
ANSWER = {v: k for k, v in LETTER.items()}
BRACKET = re.compile(r"\[[^\]]*\]")


def token_of(smiles: str) -> str | None:
    """The one chirality token in a SMILES, or None if there is not exactly one."""
    tokens = [b for b in BRACKET.findall(smiles) if "@" in b]
    if len(tokens) != 1:
        return None
    return "@@" if "@@" in tokens[0] else "@"


def legacy_label(smiles: str) -> str | None:
    """The single centre's CIP label by the perception the key used."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centres = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=True)
    return centres[0][1] if len(centres) == 1 else None


def writings(smiles: str, seed: int, per_token: int = 2) -> dict[str, str] | None:
    """Random SMILES of the molecule, per_token with each token on the centre."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    found: dict[str, list[str]] = {"@": [], "@@": []}
    for candidate in Chem.MolToRandomSmilesVect(mol, 200, randomSeed=seed):
        token = token_of(candidate)
        if token and candidate != smiles and candidate not in found[token] and len(found[token]) < per_token:
            found[token].append(candidate)
    if any(len(v) < per_token for v in found.values()):
        return None
    out = {}
    for token, name in (("@", "at"), ("@@", "atat")):
        for i, s in enumerate(found[token], 1):
            out[f"{name}{i}"] = s
    return out


def build(n: int, seed: int) -> int:
    from rdkit import Chem

    sys.path.insert(0, str(ROOT / "Branches"))
    import benchmark_validation as bv

    samples =[s for s in json.loads((BENCH / "benchmark.json").read_text()) if s["task"] == TASK]
    out, kept, dropped = [], 0, Counter()
    for sample in samples:
        if kept == n:
            break
        if sample["n_centers"] != 1:
            continue
        original = sample["raw_input"]
        key = sample["rs_correct"]
        if token_of(original) is None:
            dropped["not one token"] += 1
            continue
        variants = writings(original, seed + kept)
        if variants is None:
            dropped["too few writings"] += 1
            continue
        variants = {"orig": original, **variants}
        if any(legacy_label(s) != key for s in variants.values()):
            dropped["label changes with the writing"] += 1
            continue
        # The question is the benchmark's: only the last SMILES (the asked
        # molecule, after the format examples) is replaced.
        head, sep, tail = sample["input"].rpartition(f"<SMILES> {original} </SMILES>")
        assert sep, sample["sample_id"]
        number = sample["sample_id"].rsplit(".", 1)[1]
        for name, smiles in variants.items():
            q = dict(sample)
            # rs_config names the centre by its atom index, which another
            # writing renumbers: recomputed per writing, as the runner's
            # validator does.
            centres = bv._legacy_chiral_centers(Chem.MolFromSmiles(smiles))
            q.update(sample_id=f"{TASK}.rewrite.{number}.{name}", input=f"{head}<SMILES> {smiles} </SMILES>{tail}",
                     raw_input=smiles, rs_config=[{"atom_idx": i, "config": c} for i, c in centres],
                     rewrite={"source": sample["sample_id"], "writing": name, "token": token_of(smiles)})
            out.append(q)
        kept += 1
    # The runner refuses a benchmark that fails this check; fail here instead.
    bv.validate_chirality_benchmark(out)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    labels = Counter(s["rs_correct"] for s in out if s["rewrite"]["writing"] == "orig")
    tokens = Counter((s["rewrite"]["token"], s["rs_correct"]) for s in out if s["rewrite"]["writing"] == "orig")
    print(f"{kept} molecules, {len(out)} questions -> {OUT}")
    print(f"  labels {dict(labels)}; benchmark writing token x label {dict(tokens)}")
    print(f"  left out: {dict(dropped)}")
    return 0


def centre_kind(smiles: str) -> str:
    """How the centre is written: [C@H] after an atom, first in the string, or without an H.

    The implicit H of a [C@H] counts as the neighbour right after the preceding
    atom, or as the first one when nothing precedes the centre. A reader who
    always takes it as the first neighbour inverts every answer of the first
    kind and none of the other two.
    """
    bracket = next(m for m in BRACKET.finditer(smiles) if "@" in m.group(0))
    if bracket.start() == 0:
        return "first"
    return "after" if "H" in bracket.group(0) else "no_h"


def reasoning_of(model: str) -> dict | None:
    """Reasoning tokens and cost from a run's raw log (CHEMBENCH_RAW_LOG), if it has one."""
    path = BENCH / "results" / f"{model}_cip_rewrite_raw.jsonl"
    if not path.exists():
        return None
    tokens, cost = [], 0.0
    for line in path.read_text().splitlines():
        if line.strip():
            usage = json.loads(line)["response"].get("usage") or {}
            tokens.append((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            cost += usage.get("cost") or 0
    tokens.sort()
    return {"calls": len(tokens), "median_reasoning_tokens": tokens[len(tokens) // 2] if tokens else None,
            "cost_usd": cost}


def answer_of(row: dict) -> str | None:
    """R, S or No from a scored row; None if unreadable."""
    if row.get("error") or row.get("parse_failure"):
        return None
    letter = (row.get("parsed") or row.get("prediction") or row.get("answer") or "")
    letter = str(letter).strip().upper()[:1]
    return ANSWER.get(letter)


def analyse(models: list[str], molecules: int | None = None, boot: int = 10000, seed: int = 0) -> int:
    import numpy as np
    from scipy.stats import fisher_exact

    questions = {s["sample_id"]: s for s in json.loads(OUT.read_text())}
    # The first `molecules` molecules of the set, in its order, so that runs of
    # different length are compared on the same molecules.
    sources = list(dict.fromkeys(q["rewrite"]["source"] for q in questions.values()))
    kept = set(sources[:molecules] if molecules else sources)
    randoms = ("at1", "at2", "atat1", "atat2")
    report = {}
    for model in models:
        path = BENCH / "results" / f"{model}_cip_rewrite.json"
        if path.exists():
            data = json.loads(path.read_text())
            rows = data.get("results") or data.get("rows") or []
        else:  # a run still in progress: its cache
            rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines() if line.strip()]
        by_mol: dict[str, dict] = {}
        for row in rows:
            q = questions.get(row["sample_id"])
            # A failed call (API error, usage limit) is no answer: the question
            # is missing, and so is its molecule.
            if not q or row.get("error") or q["rewrite"]["source"] not in kept:
                continue
            by_mol.setdefault(q["rewrite"]["source"], {})[q["rewrite"]["writing"]] = (
                answer_of(row), q["rewrite"]["token"], q["rs_correct"])
        complete = [source for source, w in by_mol.items() if len(w) == 5]
        mols = [by_mol[source] for source in complete]
        smiles = {(q["rewrite"]["source"], q["rewrite"]["writing"]): q["raw_input"] for q in questions.values()}
        n = len(mols)
        rng = np.random.default_rng(seed)
        # The molecule is the unit: every interval resamples molecules, with
        # all five writings of each, and the same draws serve every statistic.
        draws = rng.integers(0, n, (boot, n))

        def interval(stat, *arrays):
            values = [stat(*(a[d] for a in arrays)) for d in draws]
            return [float(v) for v in np.percentile(values, [2.5, 97.5])]

        correct = np.array([[w[k][0] == w[k][2] for k in ("orig",) + randoms] for w in mols], float)
        acc_orig, acc_random = correct[:, 0], correct[:, 1:].mean(axis=1)

        # Per molecule: answers R, and answers R or S, over the chosen writings.
        def counts(keep):
            return np.array([[sum(a == "R" for a, t, _ in w.values() if keep(t)),
                              sum(a in ("R", "S") for a, t, _ in w.values() if keep(t))] for w in mols], float)

        def share(c):
            return c[:, 0].sum() / c[:, 1].sum()

        every, at, atat = counts(lambda t: True), counts(lambda t: t == "@"), counts(lambda t: t == "@@")
        true_r = np.array([w["orig"][2] == "R" for w in mols])

        # Does the answer follow the configuration? R answers on true-R
        # molecules against true-S ones; null: labels shuffled over molecules.
        def label_effect(c, k):
            return share(c[k]) - share(c[~k])

        # Does it follow the token? R answers on the @ writings against the @@
        # writings of the same molecules; null: the two sides swapped at random
        # within each molecule.
        def token_effect(a, b):
            return share(a) - share(b)

        label_obs, token_obs = label_effect(every, true_r), token_effect(at, atat)
        label_null = [label_effect(every, rng.permutation(true_r)) for _ in range(boot)]
        swaps = rng.random((boot, n)) < 0.5
        token_null = [token_effect(np.where(s[:, None], atat, at), np.where(s[:, None], at, atat)) for s in swaps]

        def p_value(obs, null):
            return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (boot + 1))

        # Agreement with the key by how the centre is written, over R and S answers.
        kinds = {k: [0, 0] for k in ("after", "first", "no_h")}
        for source in complete:
            for name, (a, _, key) in by_mol[source].items():
                if a in ("R", "S"):
                    kind = kinds[centre_kind(smiles[(source, name)])]
                    kind[0] += a == key
                    kind[1] += 1
        after, rest = kinds["after"], [kinds["first"][i] + kinds["no_h"][i] for i in (0, 1)]
        # Fisher's test treats the five answers of a molecule as independent;
        # kept for reference. The table reports the difference with an interval
        # from the same bootstrap over molecules as every other statistic.
        _, p_kind = fisher_exact([[after[0], after[1] - after[0]], [rest[0], rest[1] - rest[0]]])
        per_mol = np.zeros((n, 4))  # agree and n, [C@H] after an atom; agree and n, the rest
        for i, source in enumerate(complete):
            for name, (a, _, key) in by_mol[source].items():
                if a in ("R", "S"):
                    col = 0 if centre_kind(smiles[(source, name)]) == "after" else 2
                    per_mol[i, col] += a == key
                    per_mol[i, col + 1] += 1

        def kind_effect(m):
            if m[:, 1].sum() == 0 or m[:, 3].sum() == 0:
                return np.nan
            return m[:, 0].sum() / m[:, 1].sum() - m[:, 2].sum() / m[:, 3].sum()

        kind_draws = np.array([kind_effect(per_mol[d]) for d in draws])
        kind_draws = kind_draws[~np.isnan(kind_draws)]
        kind_ci = [float(v) for v in np.percentile(kind_draws, [2.5, 97.5])]

        answers = Counter(a for w in mols for a, _, _ in w.values())
        same_token = np.mean([w[a][0] == w[b][0] for w in mols for a, b in (("at1", "at2"), ("atat1", "atat2"))])
        other_token = np.mean([w[a][0] == w[b][0] for w in mols for a in ("at1", "at2") for b in ("atat1", "atat2")])
        r = {"molecules": n, "answers": {str(k): v for k, v in answers.items()},
             "accuracy": {k: float(correct[:, i].mean()) for i, k in enumerate(("orig",) + randoms)},
             "accuracy_orig": [float(acc_orig.mean())] + interval(np.mean, acc_orig),
             "accuracy_random": [float(acc_random.mean())] + interval(np.mean, acc_random),
             "all_five_same": float(np.mean([len({a for a, _, _ in w.values()}) == 1 for w in mols])),
             "agree_same_token": float(same_token), "agree_other_token": float(other_token),
             "p_R_given_label": {"R": float(share(every[true_r])), "S": float(share(every[~true_r]))},
             "p_R_given_token": {"@": float(share(at)), "@@": float(share(atat))},
             "label_effect": [float(label_obs)] + interval(label_effect, every, true_r) + [p_value(label_obs, label_null)],
             "token_effect": [float(token_obs)] + interval(token_effect, at, atat) + [p_value(token_obs, token_null)],
             "agreement_by_centre": {k: {"agree": v[0], "n": v[1]} for k, v in kinds.items()},
             "p_after_vs_rest": float(p_kind),
             "after_minus_rest": [float(kind_effect(per_mol))] + kind_ci,
             "reasoning": reasoning_of(model)}
        report[model] = r

        def pct(v):
            return f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"

        print(f"\n{model}: {n} molecules x 5 writings; answers {r['answers']}")
        print(f"  accuracy: benchmark writing {100 * r['accuracy_orig'][0]:.1f}%, random writings "
              f"{100 * r['accuracy_random'][0]:.1f}% [{100 * r['accuracy_random'][1]:.1f}, {100 * r['accuracy_random'][2]:.1f}]")
        print(f"  all five writings answered alike: {100 * r['all_five_same']:.0f}%; two writings agree: "
              f"same token {100 * same_token:.0f}%, other token {100 * other_token:.0f}%")
        print(f"  P(R | true R) {100 * r['p_R_given_label']['R']:.1f}%, P(R | true S) {100 * r['p_R_given_label']['S']:.1f}%: "
              f"difference {pct(r['label_effect'])} points, p = {r['label_effect'][3]:.3g}")
        print(f"  P(R | @) {100 * r['p_R_given_token']['@']:.1f}%, P(R | @@) {100 * r['p_R_given_token']['@@']:.1f}%: "
              f"difference {pct(r['token_effect'])} points, p = {r['token_effect'][3]:.3g}")
        print("  agrees with the key: " + ", ".join(
            f"{k} {100 * v[0] / v[1]:.0f}% of {v[1]}" for k, v in kinds.items() if v[1])
            + f"; [C@H] after an atom minus the rest {pct(r['after_minus_rest'])} points"
            f" (bootstrap over molecules; Fisher, answers as independent, p = {p_kind:.2g})")
        if r["reasoning"]:
            print(f"  reasoning tokens, median {r['reasoning']['median_reasoning_tokens']}; "
                  f"cost ${r['reasoning']['cost_usd']:.2f} over {r['reasoning']['calls']} calls")
    name = f"cip_rewrite_analysis_{molecules}.json" if molecules else "cip_rewrite_analysis.json"
    (BENCH / "results" / name).write_text(json.dumps(report, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyse")
    a.add_argument("models", nargs="+")
    a.add_argument("--molecules", type=int, help="only the first N molecules of the set")
    args = ap.parse_args()
    return build(args.n, args.seed) if args.cmd == "build" else analyse(args.models, args.molecules)


if __name__ == "__main__":
    sys.exit(main())
