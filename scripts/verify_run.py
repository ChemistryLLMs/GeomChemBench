#!/usr/bin/env python3
"""Check that a finished run scored what it was meant to score.

A run can finish with plausible-looking numbers and still be wrong: answers
missing or duplicated, rows from another model or another version of the
benchmark, API errors silently dropped from the denominator, a model that
thinks out loud into its answer, answers cut off at the token limit, or a model
that answers "A" to everything. This script reads the result files of one model
and checks each of these.

Hard checks (any failure -> exit code 1):
  * every selected question has exactly one row, and there are no extra rows;
  * every row's sample fingerprint matches the benchmark artifact;
  * every row names the expected model;
  * no API errors;
  * empty answers in at most 2% of a sub-benchmark's rows (a reasoning model
    may occasionally spend its whole budget thinking; more than that means
    the budget, not the model, is deciding the score);
  * the stored summary agrees with a recount from the rows.

Warnings (printed, exit code unaffected):
  * <think> tags in answers;
  * answers close to the token limit (likely cut off or looping);
  * one answer letter used far more often than the key uses it;
  * more than 2% of answers unreadable;
  * low agreement with a reference run on the questions both answered.

Usage:
  python scripts/verify_run.py qwen38_27b 5000ppt --reference 100ppt --show 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Branches"))
from benchmark_cache import sample_fingerprint  # noqa: E402
from benchmark_runner import select_samples  # noqa: E402

BRANCHES = ("tautomers", "chirality", "charges")
CHOICE_TASKS = {
    "tautomer_detection", "tautomer_multi_detection", "chirality_enantiomer",
    "chirality_rs", "charge_sign", "charge_comparison", "charge_acidic",
}
# Answer budget per task, as the runners send it (tautomer enumeration gets
# 4096 when max_tokens is the default 4096; everything else gets 512).
TOKEN_CAP = defaultdict(lambda: 512, {"tautomer_enumeration": 4096})
# When the first answer was unreadable, the row stores the answer to the
# correction request instead, which has its own, smaller budget.
CORRECTION_CAP = {"tautomers": 2048, "chirality": 512, "charges": 512}


def count_tokens():
    try:
        import tiktoken

        enc = tiktoken.encoding_for_model("gpt-4o")
        return lambda text: len(enc.encode(text))
    except Exception:  # tiktoken missing: a rough characters-per-token rule
        return lambda text: len(text) // 3


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def load(branch: str, model: str, suffix: str):
    path = ROOT / f"Branches/{branch}/benchmark/results/{model}_{suffix}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="name_safe of the model, e.g. qwen38_27b")
    ap.add_argument("suffix", help="result suffix, e.g. 5000ppt or 100ppt")
    ap.add_argument("--reference", help="suffix of an earlier run to compare answers with")
    ap.add_argument("--show", type=int, default=0, help="random examples to print per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int,
                    help="answer budget the run used on every task, if not the default 512/4096")
    ap.add_argument("--empty-warn-only", action="store_true",
                    help="report empty answers as a warning, not a failure (a chemistry fine-tune "
                         "that answers our prompts with nothing is a result to report, not a "
                         "broken setup)")
    args = ap.parse_args()
    if args.max_tokens:
        TOKEN_CAP.default_factory = lambda: args.max_tokens
        TOKEN_CAP["tautomer_enumeration"] = args.max_tokens

    ntok = count_tokens()
    rng = random.Random(args.seed)
    failures: list[str] = []
    warnings: list[str] = []
    table: list[str] = []
    examples: list[str] = []

    for branch in BRANCHES:
        data = load(branch, args.model, args.suffix)
        if data is None:
            failures.append(f"{branch}: no result file {args.model}_{args.suffix}.json")
            continue
        rows = data["results"]
        artifact = json.loads((ROOT / f"Branches/{branch}/benchmark/benchmark.json").read_text())
        per_task = Counter(row["task"] for row in rows)
        limit = max(per_task.values()) if per_task else 0
        selected = select_samples(artifact, None, limit, None)
        expected = {s["sample_id"]: s for s in selected}

        # --- hard checks -------------------------------------------------
        ids = Counter(row["sample_id"] for row in rows)
        duplicates = [sid for sid, n in ids.items() if n > 1]
        missing = sorted(set(expected) - set(ids))
        extra = sorted(set(ids) - set(expected))
        if duplicates:
            failures.append(f"{branch}: {len(duplicates)} questions answered twice, e.g. {duplicates[:3]}")
        if missing:
            failures.append(f"{branch}: {len(missing)} questions have no row, e.g. {missing[:3]}")
        if extra:
            failures.append(f"{branch}: {len(extra)} rows are not in the selected benchmark, e.g. {extra[:3]}")
        bad_fp = [r["sample_id"] for r in rows if r["sample_id"] in expected
                  and r.get("sample_fingerprint") != sample_fingerprint(expected[r["sample_id"]])]
        if bad_fp:
            failures.append(f"{branch}: {len(bad_fp)} rows answered a different version of the question, e.g. {bad_fp[:3]}")
        models = Counter(r.get("model") for r in rows)
        if set(models) != {data.get("model")}:
            failures.append(f"{branch}: rows from several models {dict(models)}")
        errors = [r for r in rows if r.get("error")]
        if errors:
            by_task = Counter(r["task"] for r in errors)
            failures.append(f"{branch}: {len(errors)} API errors (not scored): {dict(by_task)}")
        empty = [r for r in rows if not r.get("error") and not (r.get("raw_response") or "").strip()]
        if empty:
            message = f"{branch}: {len(empty)} of {len(rows)} answers are empty (counted wrong)"
            hard = len(empty) > 0.02 * len(rows) and not args.empty_warn_only
            (failures if hard else warnings).append(message)
        coverage = data.get("summary", {}).get("coverage", {})
        if coverage and (coverage.get("requested") != len(rows) or coverage.get("api_errors") != len(errors)):
            failures.append(f"{branch}: summary coverage {coverage} disagrees with the rows")

        reference = load(branch, args.model, args.reference) if args.reference else None
        ref_parsed = {r["sample_id"]: r.get("parsed") for r in (reference or {}).get("results", [])
                      if not r.get("error")}

        # --- per task ----------------------------------------------------
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_task[row["task"]].append(row)
        for task, task_rows in by_task.items():
            ok = [r for r in task_rows if not r.get("error")]
            n = len(ok)
            correct = sum(bool(r["score"].get("correct")) for r in ok)
            lo, hi = wilson(correct, n)
            metric = f"acc {correct / n:6.1%} [{lo:5.1%}, {hi:5.1%}]" if n else "acc   n/a"
            if task == "tautomer_enumeration" and n:
                mean = lambda key: sum(r["score"].get(key, 0) for r in ok) / n  # noqa: E731
                metric += (f"  F1 {mean('f1'):.3f}  Sør {mean('sorensen'):.3f}  "
                           f"Jac {mean('jaccard'):.3f}  Valid {mean('pct_valid_smiles'):.1%}")
            if task == "charge_ranking" and n:
                metric += f"  tau {sum(r['score'].get('kendall_tau', 0) for r in ok) / n:+.3f}"

            parse_fail = sum(bool(r.get("parse_failure")) for r in ok)
            corrections = sum(bool(r.get("correction")) for r in ok)
            think = sum("<think>" in (r.get("raw_response") or "") for r in ok)
            def cap(r):
                # A run under a context cap (conf/model max_context) records the
                # budget each answer actually had; it is below the nominal one.
                if r.get("max_tokens"):
                    return r["max_tokens"]
                return CORRECTION_CAP[branch] if r.get("correction") else TOKEN_CAP[task]

            near_cap = sum(ntok(r.get("raw_response") or "") >= 0.9 * cap(r) for r in ok)
            agree = ""
            shared = [r for r in ok if r["sample_id"] in ref_parsed]
            if shared:
                same = sum(r.get("parsed") == ref_parsed[r["sample_id"]] for r in shared)
                agree = f"  same as {args.reference}: {same}/{len(shared)}"
                if task in CHOICE_TASKS and same / len(shared) < 0.8:
                    warnings.append(f"{task}: only {same}/{len(shared)} answers match the {args.reference} run")
            table.append(
                f"  {task:26} n={n:5}  {metric}  unreadable={parse_fail} corrections={corrections} "
                f"near-cap={near_cap}{agree}"
            )
            if n and parse_fail / n > 0.02:
                warnings.append(f"{task}: {parse_fail}/{n} answers unreadable (counted wrong)")
            if think:
                warnings.append(f"{task}: {think} answers contain <think> -- thinking was not off")
            if near_cap:
                warnings.append(f"{task}: {near_cap} answers within 10% of their token limit (cut off or looping)")
            if task in CHOICE_TASKS and n:
                pred = Counter(str(r.get("parsed")) for r in ok)
                key = Counter(str(r.get("ground_truth")) for r in ok)
                top, top_n = pred.most_common(1)[0]
                if top_n / n > 0.8 and key.most_common(1)[0][1] / n < 0.5:
                    warnings.append(f"{task}: answers '{top}' {top_n}/{n} times; key distribution {dict(key)}")

            for r in rng.sample(ok, min(args.show, n)):
                prompt = expected.get(r["sample_id"], {}).get("input", "")
                examples.append(
                    f"--- {r['sample_id']}  score={r['score'].get('correct')}\n"
                    f"    question ...{prompt[-220:]!r}\n"
                    f"    answer   {(r.get('raw_response') or '')[:300]!r}\n"
                    f"    parsed   {r.get('parsed')!r}\n"
                    f"    key      {str(r.get('ground_truth'))[:300]!r}"
                )

    print(f"Model {args.model}, run {args.suffix}")
    print("\n".join(table))
    if examples:
        print("\nExamples to read by eye:")
        print("\n".join(examples))
    if warnings:
        print("\nWARNINGS")
        print("\n".join(f"  - {w}" for w in warnings))
    if failures:
        print("\nFAILED")
        print("\n".join(f"  - {f}" for f in failures))
        return 1
    print("\nAll hard checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
