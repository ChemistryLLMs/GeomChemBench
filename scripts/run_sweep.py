"""
Run all three benchmarks (tautomers, chirality, charges) for every model,
then print and save a consolidated summary table.

Usage:
  uv run python scripts/run_sweep.py                              # all models, 100 samples/task
  uv run python scripts/run_sweep.py --models gpt4o qwen3_235b   # subset of models
  uv run python scripts/run_sweep.py --limit 25                   # 25 samples per task (quick test)
  uv run python scripts/run_sweep.py --bench tautomers            # one benchmark only
  uv run python scripts/run_sweep.py --dry                        # print commands, don't run
  uv run python scripts/run_sweep.py --summary_only --limit 10   # read existing results only
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Branches"))
from benchmark_cache import sample_fingerprint  # noqa: E402

BENCHMARKS = {
    "tautomers": ROOT / "Branches/tautomers/benchmark",
    "chirality": ROOT / "Branches/chirality/benchmark",
    "charges": ROOT / "Branches/charges/benchmark",
}

MODELS = [
    "gpt4o",
    "qwen3_235b",
    "deepseek_v3",
    "llama_31_70b",
]

# Ordered list of (task_key, display_name, format)
# format: "pct" → multiply by 100 and show %, "tau" → show as float
COLUMNS = [
    # tautomers
    ("tautomer_detection", "accuracy", "Binary (Acc%)", "pct"),
    ("tautomer_multi_detection", "accuracy", "MCQ (Acc%)", "pct"),
    ("tautomer_enumeration", "avg_f1", "Gen. F1", "f2"),
    ("tautomer_enumeration", "avg_jaccard", "Gen. Jacc.", "f2"),
    ("tautomer_enumeration", "avg_pct_valid_smiles", "Gen. Valid%", "pct"),
    # chirality
    ("chirality_enantiomer", "accuracy", "Enantiomer (Acc%)", "pct"),
    ("chirality_rs", "accuracy", "CIP R/S (Acc%)", "pct"),
    ("chirality_convert", "accuracy", "Enant.Gen (Acc%)", "pct"),
    ("chirality_convert", "pct_valid_smiles", "Enant.Gen Valid%", "pct"),
    ("chirality_count", "accuracy", "Count (Acc%)", "pct"),
    # charges
    ("charge_sign", "accuracy", "Sign (Acc%)", "pct"),
    ("charge_comparison", "accuracy", "Comparison (Acc%)", "pct"),
    ("charge_ranking", "mean_kendall_tau", "Ranking (τ)", "f3"),
    ("charge_acidic", "accuracy", "Acidity (Acc%)", "pct"),
]


# A task name starts with the singular form of the sub-benchmark that owns it.
TASK_PREFIX_TO_BENCH = {
    "tautomer": "tautomers",
    "chirality": "chirality",
    "charge": "charges",
}


def bench_of(task: str) -> str:
    return TASK_PREFIX_TO_BENCH[task.split("_")[0]]


def columns_for(benches) -> list:
    """The table columns owned by the requested sub-benchmarks.

    A sweep restricted with --bench must not report the other two: their result
    files are still on disk from an earlier run, and printing them beside fresh
    numbers presents stale results as part of this run.
    """
    selected = set(benches)
    return [column for column in COLUMNS if bench_of(column[0]) in selected]


def summary_path(limit: int, benches) -> Path:
    """Where a sweep of these sub-benchmarks may write its summary.

    A partial sweep gets its own file: overwriting the full table with a subset
    of its columns would silently drop the numbers it never measured.
    """
    if set(benches) == set(BENCHMARKS):
        return ROOT / "results" / f"results_summary_{limit}ppt.json"
    return ROOT / "results" / f"results_summary_{limit}ppt_{'-'.join(sorted(benches))}.json"


def fmt_val(val, fmt):
    if val is None:
        return "—"
    if fmt == "pct":
        return f"{val * 100:.1f}"
    if fmt == "f2":
        return f"{val:.2f}"
    if fmt == "f3":
        return f"{val:.3f}"
    return str(val)


def configured_model_slug(bench_dir: Path, model: str) -> str | None:
    """The API slug configured under this model key, or None if unconfigurable.

    A result file is named by the Hydra config key (``gpt4o``) while the payload
    records the API slug (``openai/gpt-4o``), so the two can only be tied
    together through the config. A missing config is not treated as an error
    here: Hydra owns that failure when the runner is actually invoked.
    """
    config_path = bench_dir / "conf" / "model" / f"{model}.yaml"
    if not config_path.exists():
        return None
    slug = OmegaConf.load(config_path).get("name")
    return str(slug) if slug else None


def unconfigured_models(models, benches) -> dict[str, list[str]]:
    """Requested model keys with no conf/model entry, keyed by model.

    MODELS lists four of the six configured keys, so --models is the only way to
    reach the others -- and a typo there is otherwise invisible until the sweep
    has finished: the runner is never asked for that key, every column comes
    back "—", and the table prints an empty row beside the real ones.

    A sub-benchmark with no conf/model directory at all is skipped: there is no
    set of valid keys to reject against, and Hydra owns that failure when the
    runner is actually invoked.
    """
    missing: dict[str, list[str]] = {}
    for bench_name in benches:
        config_dir = BENCHMARKS[bench_name] / "conf" / "model"
        if not config_dir.is_dir():
            continue
        for model in models:
            if not (config_dir / f"{model}.yaml").exists():
                missing.setdefault(model, []).append(bench_name)
    return missing


_ARTIFACT_INDEX: dict[Path, dict] = {}


def benchmark_index(bench_dir: Path) -> dict:
    """Task counts and per-sample fingerprints of an artifact, read once.

    Reading a 30 MB artifact looks wasteful next to a result file that could
    simply state its own totals -- but a file stating its own totals proves
    nothing, which is the whole reason this check exists. The artifact and the
    sweep's --limit are the only figures the result file cannot forge.

    The fingerprint covers the sample id, the task and the question text, so it
    is what ties a result to the *version* of the benchmark it answered. Sample
    ids are positional and get reused when an artifact is regenerated, which
    makes the id alone worthless for that purpose.
    """
    if bench_dir not in _ARTIFACT_INDEX:
        counts: dict[str, int] = {}
        fingerprints: dict[str, str] = {}
        path = bench_dir / "benchmark.json"
        try:
            with path.open(encoding="utf-8") as artifact:
                samples = json.load(artifact)
        except (OSError, json.JSONDecodeError):
            samples = None
        if samples is None:
            _ARTIFACT_INDEX[bench_dir] = {"counts": {}, "fingerprints": {}}
        else:
            for sample in samples:
                task = sample.get("task")
                counts[task] = counts.get(task, 0) + 1
                if {"sample_id", "task", "input"} <= set(sample):
                    fingerprints[sample["sample_id"]] = sample_fingerprint(sample)
            _ARTIFACT_INDEX[bench_dir] = {"counts": counts, "fingerprints": fingerprints}
    return _ARTIFACT_INDEX[bench_dir]


def benchmark_task_counts(bench_dir: Path) -> dict[str, int]:
    """Samples per task in a sub-benchmark artifact."""
    return benchmark_index(bench_dir)["counts"]


def expected_result_counts(bench_dir: Path, limit: int) -> dict[str, int] | None:
    """How many results per task a complete run of this sweep must hold.

    ``limit`` is per task, capped by what the artifact actually holds. Without
    this the only check available is the payload's internal consistency, and a
    file holding a single task -- or a single sample -- satisfies that just as
    well as a finished run.
    """
    available = benchmark_task_counts(bench_dir)
    if not available:
        return None
    return {task: min(limit, count) for task, count in available.items()}


def load_summary(bench_name: str, model: str, limit: int) -> dict:
    bench_dir = BENCHMARKS[bench_name]
    path = bench_dir / f"results/{model}_{limit}ppt.json"
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as results_file:
            data = json.load(results_file)
    except (OSError, json.JSONDecodeError) as error:
        # One unreadable file must cost its own row, not the whole table.
        print(f"   ignoring {path}: unreadable ({error})")
        return {}
    fingerprints = benchmark_index(bench_dir)["fingerprints"]
    expected_counts = expected_result_counts(bench_dir, limit)
    if expected_counts is None:
        # Without the artifact there is no external anchor, and the remaining
        # checks only prove the payload agrees with itself. Refusing is the
        # honest outcome; passing would report a one-sample run as complete.
        print(f"   ignoring {path}: cannot read {bench_dir / 'benchmark.json'} to size the run")
        return {}
    valid, reason = validate_result_payload(
        data,
        configured_model_slug(bench_dir, model),
        expected_counts,
        fingerprints,
    )
    if not valid:
        # Saying why beats an unexplained row of dashes, especially under
        # --summary_only where nothing else reports on the file.
        print(f"   ignoring {path}: {reason}")
        return {}
    return data.get("summary", {})


def build_table(models: list, limit: int, columns: list | None = None) -> list[dict]:
    columns = COLUMNS if columns is None else columns
    rows = []
    for model in models:
        row = {"model": model}
        # One read per sub-benchmark, not one per column: the same file backs
        # every column of its benchmark, and it is validated on each read.
        summaries: dict[str, dict] = {}
        for task, field, col_name, fmt in columns:
            bench = bench_of(task)
            if bench not in summaries:
                summaries[bench] = load_summary(bench, model, limit)
            val = summaries[bench].get(task, {}).get(field)
            row[col_name] = (val, fmt)
        rows.append(row)
    return rows


TIER0_FIELDS = {
    ("tautomer_enumeration", "avg_jaccard"): "tautomer_enumeration",
    ("tautomer_enumeration", "avg_f1"): ("tautomer_enumeration", "f1"),
    ("charge_ranking", "mean_kendall_tau"): "charge_ranking",
    # tier0_baselines does not model SMILES validity, so these print as "—"
    # rather than reusing an unrelated shortcut score.
    ("tautomer_enumeration", "avg_pct_valid_smiles"): None,
    ("chirality_convert", "pct_valid_smiles"): None,
}


def tier0_row(columns: list | None = None) -> dict | None:
    """A row of scores for rules that do no chemistry.

    Printed beside the models so a task whose label is recoverable from a
    surface feature cannot be read as a model result.
    """
    try:
        import tier0_baselines
    except ImportError:
        return None
    scores = {}
    for entry in tier0_baselines.evaluate():
        scores[entry["task"]] = entry["shortcut_score"]
        if "shortcut_f1" in entry:
            scores[(entry["task"], "f1")] = entry["shortcut_f1"]
    if not scores:
        return None
    row = {"model": "tier-0 (no chemistry)"}
    for task, field, col_name, fmt in COLUMNS if columns is None else columns:
        key = TIER0_FIELDS.get((task, field), task)
        row[col_name] = (scores.get(key) if key else None, fmt)
    return row


def print_table(rows: list[dict], columns: list | None = None):
    col_names = [c[2] for c in (COLUMNS if columns is None else columns)]
    # header
    header = f"{'Model':<20}" + "".join(f"{c:>16}" for c in col_names)
    print("\n" + "═" * len(header))
    print(header)
    print("─" * len(header))
    for row in rows:
        if row["model"].startswith("tier-0"):
            print("─" * len(header))
        line = f"{row['model']:<20}"
        for col_name in col_names:
            val, fmt = row[col_name]
            line += f"{fmt_val(val, fmt):>16}"
        print(line)
    print("═" * len(header))


def save_summary_json(rows: list[dict], limit: int, benches=None, columns: list | None = None):
    benches = list(BENCHMARKS) if benches is None else benches
    col_names = [c[2] for c in (COLUMNS if columns is None else columns)]
    out = []
    for row in rows:
        r = {"model": row["model"]}
        for col_name in col_names:
            val, fmt = row[col_name]
            r[col_name] = fmt_val(val, fmt)
        out.append(r)

    # A table where no model produced a single number means the results could
    # not be read, not that the models scored nothing. Overwriting a good
    # summary with that is worse than writing nothing at all.
    measured = [
        value
        for row, entry in zip(rows, out)
        if not str(row["model"]).startswith("tier-0")
        for key, value in entry.items()
        if key != "model" and value != "—"
    ]
    if not measured:
        print("\nNo model results could be read — summary file left untouched.")
        return

    path = summary_path(limit, benches)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)
    print(f"\nSummary saved → {path}")


def clear_cache(bench_dir: Path, model: str, limit: int):
    stem = bench_dir / f"results/{model}_{limit}ppt"
    for path in (stem.with_suffix(".jsonl"), stem.with_suffix(".json")):
        if path.exists():
            path.unlink()
            print(f"   deleted: {path}")


# summary field -> the per-result score key it averages. "accuracy" is the
# mean of a boolean, which is the same operation.
_SUMMARY_MEANS = {
    "accuracy": "correct",
    "avg_jaccard": "jaccard",
    "avg_precision": "precision",
    "avg_recall": "recall",
    "avg_f1": "f1",
    "avg_sorensen": "sorensen",
    "avg_pct_valid_smiles": "pct_valid_smiles",
    "pct_valid_smiles": "valid_smiles",
    "mean_kendall_tau": "kendall_tau",
}
# The runners round every reported figure to four decimals, so validator and
# runner cannot differ by more than 5e-5 -- the worst disagreement observed over
# every committed result file is exactly that. Twice the ceiling leaves room for
# float noise without tolerating a stale or fabricated value, which would have to
# be off by 1e-4 in the fourth decimal to survive.
_SUMMARY_TOLERANCE = 1e-4


def summary_mismatch(task: str, reported: dict, entries: list[dict]) -> str:
    """Return why a reported summary disagrees with its results, or ""."""
    if "total" in reported and reported["total"] != len(entries):
        return (
            f"summary.{task}.total is {reported['total']}, but {len(entries)} "
            "results carry that task"
        )
    correct = sum(1 for entry in entries if (entry.get("score") or {}).get("correct"))
    if "correct" in reported and reported["correct"] != correct:
        return (
            f"summary.{task}.correct is {reported['correct']}, but {correct} "
            "results are scored correct"
        )
    for field, score_key in _SUMMARY_MEANS.items():
        if field not in reported:
            continue
        values = [
            (entry.get("score") or {}).get(score_key)
            for entry in entries
            if score_key in (entry.get("score") or {})
        ]
        if not values:
            return f"summary.{task}.{field} is reported, but no result carries {score_key!r}"
        expected = sum(float(value) for value in values) / len(values)
        try:
            found = float(reported[field])
        except (TypeError, ValueError):
            return f"summary.{task}.{field} is not a number"
        # Any comparison with NaN is False, so it would pass every check below.
        if not math.isfinite(found):
            return f"summary.{task}.{field} is {reported[field]!r}, not a finite number"
        if abs(found - expected) > _SUMMARY_TOLERANCE:
            return f"summary.{task}.{field} is {found}, but the results average {expected:.4f}"
    return ""


def validate_result_payload(
    payload: dict,
    expected_model: str | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_fingerprints: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Accept only complete runner output, including in --summary_only mode."""
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        return False, "missing model identifier"
    if expected_model is not None and payload["model"] != expected_model:
        # The filename decides which row a result lands on, so a renamed or
        # mis-copied file would otherwise be reported under another model.
        return False, f"model {payload['model']!r} does not match configured {expected_model!r}"
    coverage = payload.get("summary", {}).get("coverage", {})
    if coverage.get("api_errors") != 0:
        return False, f"incomplete API coverage: {coverage}"
    if coverage.get("requested") != coverage.get("scored"):
        return False, f"requested/scored mismatch: {coverage}"
    results = payload.get("results", [])
    if len(results) != coverage.get("requested"):
        return False, "result count does not match summary.coverage.requested"

    # Everything above is the payload agreeing with itself, which a file holding
    # one task -- or one sample -- does just as convincingly as a finished run.
    # The sweep's own target is the external anchor.
    if expected_counts is not None:
        scored: dict[str, int] = {}
        for result in results:
            task = result.get("task")
            scored[task] = scored.get(task, 0) + 1
        missing = sorted(set(expected_counts) - set(scored))
        if missing:
            return False, f"no results for {', '.join(missing)}"
        unexpected = sorted(set(scored) - set(expected_counts))
        if unexpected:
            return False, f"results for unknown tasks {', '.join(map(str, unexpected))}"
        short = [
            f"{task}={scored[task]}/{expected}"
            for task, expected in sorted(expected_counts.items())
            if scored[task] != expected
        ]
        if short:
            return False, f"incomplete per-task coverage: {', '.join(short)}"

    # Right count, right tasks, right model -- and possibly answers to an older
    # edition of the questions, since regenerating an artifact reuses the same
    # positional sample ids. The fingerprint is over the question text.
    if expected_fingerprints:
        for result in results:
            expected = expected_fingerprints.get(result.get("sample_id"))
            if expected is None:
                # Skipping these let a payload of ids the artifact has never
                # heard of pass with zero fingerprints actually compared.
                return False, (f"{result.get('sample_id')!r} is not a sample of this benchmark")
            found = result.get("sample_fingerprint")
            if found is None:
                return False, (
                    f"{result.get('sample_id')} has no sample_fingerprint: the file "
                    "predates the check that ties a result to a benchmark version"
                )
            if found != expected:
                return False, (
                    f"{result.get('sample_id')} answers a different version of the "
                    "question than the artifact now holds"
                )

    # Everything above validates `results`, and the table is built from
    # `summary`. Every reported field is therefore recomputed from the results,
    # not just the counts: the columns the table prints are `accuracy`,
    # `avg_f1`, `avg_jaccard` and `mean_kendall_tau`, so checking only
    # correct/total would leave the printed numbers unverified.
    summary = payload.get("summary", {})
    scored_by_task: dict[str, list[dict]] = {}
    for result in results:
        scored_by_task.setdefault(result.get("task"), []).append(result)
    for task, entries in scored_by_task.items():
        reported = summary.get(task)
        if not isinstance(reported, dict):
            continue
        mismatch = summary_mismatch(task, reported, entries)
        if mismatch:
            return False, mismatch
    return True, ""


def validate_fresh_output(
    path: Path,
    expected_model: str | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_fingerprints: dict[str, str] | None = None,
) -> tuple[bool, str]:
    if not path.exists():
        return False, "runner returned success but did not create its output JSON"
    try:
        with path.open(encoding="utf-8") as output_file:
            payload = json.load(output_file)
    except (OSError, json.JSONDecodeError) as error:
        return False, f"invalid output JSON: {error}"
    return validate_result_payload(payload, expected_model, expected_counts, expected_fingerprints)


def run_one(bench_name: str, bench_dir: Path, model: str, limit: int, dry: bool) -> bool:
    output = f"results/{model}_{limit}ppt.json"
    cmd = [
        sys.executable,
        "run_benchmark.py",
        f"model={model}",
        f"limit_per_task={limit}",
        f"output={output}",
    ]
    label = f"[{bench_name}] {model} (limit_per_task={limit})"
    print(f"\n{'─' * 60}")
    print(f"▶  {label}")
    print(f"   {' '.join(cmd)}")
    if dry:
        return True
    output_path = bench_dir / output
    # Never let a failed subprocess leave an older final JSON looking fresh.
    if output_path.exists():
        output_path.unlink()
    t0 = time.time()
    result = subprocess.run(cmd, cwd=bench_dir)
    elapsed = time.time() - t0
    ok = result.returncode == 0
    reason = ""
    if ok:
        expected_counts = expected_result_counts(bench_dir, limit)
        if expected_counts is None:
            ok, reason = False, f"cannot read {bench_dir / 'benchmark.json'} to size the run"
        else:
            ok, reason = validate_fresh_output(
                output_path,
                configured_model_slug(bench_dir, model),
                expected_counts,
                benchmark_index(bench_dir)["fingerprints"],
            )
    if not ok and output_path.exists():
        output_path.unlink()
    status = "✓" if ok else "✗"
    print(f"{status}  finished in {elapsed:.0f}s  →  {output_path}")
    if reason:
        print(f"   {reason}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--bench", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    parser.add_argument("--limit", type=int, default=100, help="samples per task (default: 100)")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete cached .jsonl and final .json files before running (start from scratch)",
    )
    parser.add_argument(
        "--summary_only", action="store_true", help="skip running, just collect existing results"
    )
    parser.add_argument(
        "--no_tier0",
        action="store_true",
        help="omit the Tier-0 (no-chemistry rule) row from the table",
    )
    args = parser.parse_args()

    unconfigured = unconfigured_models(args.models, args.bench)
    if unconfigured:
        for model, benches in sorted(unconfigured.items()):
            print(f"no conf/model/{model}.yaml in {', '.join(benches)}")
        return 1

    if not args.summary_only:
        failures = []
        total = len(args.bench) * len(args.models)
        done = 0
        for bench_name in args.bench:
            bench_dir = BENCHMARKS[bench_name]
            if not args.dry:
                (bench_dir / "results").mkdir(exist_ok=True)
            for model in args.models:
                done += 1
                print(f"\n[{done}/{total}]", end="")
                if args.force and not args.dry:
                    clear_cache(bench_dir, model, args.limit)
                ok = run_one(bench_name, bench_dir, model, args.limit, args.dry)
                if not ok:
                    failures.append(f"{bench_name}/{model}")

        print(f"\n{'═' * 60}")
        if failures:
            print(f"FAILED ({len(failures)}/{total}):")
            for f in failures:
                print(f"  ✗ {f}")
            return 1

    # always print summary table, with the no-chemistry floor underneath it
    columns = columns_for(args.bench)
    rows = build_table(args.models, args.limit, columns)
    if not args.no_tier0:
        baseline = tier0_row(columns)
        if baseline is not None:
            rows.append(baseline)
    print_table(rows, columns)
    if not args.dry:
        save_summary_json(rows, args.limit, args.bench, columns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
