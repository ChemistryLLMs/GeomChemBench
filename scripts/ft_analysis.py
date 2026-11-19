#!/usr/bin/env python3
"""Chemistry fine-tunes against their base models with tools.

The question: instead of fine-tuning a model on chemistry, give its base model
a Python tool -- does the base model with tools beat the fine-tune? The pairs
are the registry's series ft_pair (cluster/trend_models.yaml): each fine-tune
(role ft) beside the model it started from (role base).

  pair       fine-tune                 base (single call)     base (tools)
  ether0     ether0                    Mistral-Small-24B      the same
  chemdfm    ChemDFM-v2.0, ChemDFM-R   Qwen2.5-14B            the same
  intern_s1  Intern-S1-mini            Qwen3-8B               the same
  chemllm    ChemLLM-7B-1.5            InternLM2-Chat-7B      the same
  llasmol    LlaSMol-Mistral-7B        Mistral-7B-v0.1        Mistral-7B-v0.3

For LlaSMol the tool runs use Mistral-7B-Instruct-v0.3 -- v0.1, the instruct
model of LlaSMol's own base, has no function calling -- which is a newer base
of the same size: base+tools there is not quite the same model as the base.

Conditions, on the first 100 questions of every task (the questions the tool
runs answered): each model's single-call run cut to those questions (JSON mode,
as in the main tables), and its tool runs -- none (the harness without a tool),
bare (run_python, standard library) and rdkit (run_python with RDKit). A
fine-tune whose chat template has no tool format, or that made no tool call
the server could read, is reported "not supported" for bare and rdkit, with
the reason. Also the full-benchmark comparison: fine-tune against base, single
call, 5000 questions per task.

Per model x condition x task: the main metric (accuracy; Jaccard for TSP;
Kendall tau for CR), the share of unreadable answers (parse failures, counted
wrong), Valid% where the answer is a structure (TSP, EG), and for the tool
runs RDKit use (scripts/tool_analysis.py). Aggregate: mean skill above Level-0
over the tasks (EG and SRel excluded: string rules solve them), with question-bootstrap
95% CIs, and paired bootstrap CIs -- the same resampled questions in both
conditions -- for the differences that answer the question:

  BASE+rdkit - FT      base with RDKit against the fine-tune (single call)
  BASE+bare  - FT      base with plain Python against the fine-tune
  BASE single - FT single
  FT+rdkit - FT, FT+bare - FT      what tools add to the fine-tune itself
  FT none - FT single, BASE none - BASE single   what the harness changes (prompts,
                       free-form answers; for the ether0 pair also the tokenizer mode
                       and chat template: the base's tool job serves it in Mistral's
                       own mode, its single calls in hf mode)

Two caveats the output repeats. With RDKit the comparison is near-oracle: the
answer key was computed with RDKit, so a model that calls it right is scored
against its own tool; bare (no chemistry library) against the fine-tune is the
less circular comparison. And the fine-tunes were trained on their own prompt
formats (native_format in the registry) while every model gets our prompts:
the unreadable rates show how much of a gap is format.

Nothing is re-scored: every number is a mean of the per-question scores the
runner stored, tied to its run's cache key as scripts/tool_analysis.py does.
Works on partial results: a missing condition is a gap, an incomplete
aggregate is left out.

Usage:
  .venv/bin/python scripts/ft_analysis.py
  .venv/bin/python scripts/ft_analysis.py --pairs chemdfm --boot 200 --out output/ft_test

Writes to output/ft_pairs/: ft_pairs.csv (model x condition x task),
ft_pairs.json (that, the aggregates and the differences with their CIs, the
notes), ft_pairs.pdf/.png and ft_pairs.tex (a LaTeX snippet).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "Branches", ROOT / "scripts", ROOT / "cluster", ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import tool_analysis as ta  # noqa: E402
import trend_analysis as tr  # noqa: E402
import trend_config  # noqa: E402
from tool_harness import unsupported_reason  # noqa: E402

CONDITIONS = ("single", "none", "bare", "rdkit")
TOOL_CONDITIONS = ("bare", "rdkit")
LABELS = {"single": "single call", "none": "harness, no tool", "bare": "+Python",
          "rdkit": "+Python+RDKit"}
# Per-row validity, where the answer is a structure.
VALID_FIELD = {"tautomer_enumeration": "pct_valid_smiles", "chirality_convert": "valid_smiles"}
NOTES = [
    "With RDKit the comparison is near-oracle: the answer key was computed with RDKit "
    "2026.03.5, the version the rdkit condition offers, so a model that calls it right is "
    "scored against its own tool. Base with plain Python (bare) against the fine-tune is the "
    "less circular comparison.",
    ta.PROMPT_NOTE,
    "Every model gets the benchmark's prompts; the fine-tunes were trained on their own formats "
    "(native_format below). The unreadable rates show how much of a gap is format.",
    "FT means the fine-tune's single-call run (JSON mode, as in the main tables).",
    "ChemDFM-R's single calls run with its thinking suppressed: JSON mode constrains the whole "
    "answer and no reasoning parser fits it; in the harness's free-form turns any thinking "
    "stays in the content.",
    "For the ether0 pair, BASE none - BASE single also changes the tokenizer mode and chat "
    "template (Mistral's own mode in the tool job, hf mode in the single calls), not only "
    "the harness.",
]
COLORS = {"ft": ["#eb6834", "#1baf7a"], "base": "#2a78d6"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def pairs_of(registry: dict) -> dict[str, dict]:
    """pair -> {ft: [names], base_single: name, base_tools: name}."""
    pairs: dict[str, dict] = {}
    for name, entry in registry.items():
        if not entry["pair"]:
            continue
        pair = pairs.setdefault(entry["pair"], {"ft": [], "base_single": None, "base_tools": None})
        if entry["role"] == "ft":
            pair["ft"].append(name)
        else:
            if entry["single_call"]:
                pair["base_single"] = name
            if entry["tool_port"] is not None:
                pair["base_tools"] = name
    return pairs


def per_question(rows: list[dict], task: str) -> dict[str, float]:
    """sample_id -> the score the summary averages, for answered rows."""
    key = tr.score_key(task)
    return {r["sample_id"]: float(r["score"][key]) for r in rows
            if not r.get("error") and key in (r.get("score") or {})}


def load_model(model: str, condition: str, per_task: int, selections: dict, entries: dict,
               notes: list[str]) -> dict:
    """task -> {"scores": {sid: score}, "rows": [...], "tool": {...}} for one model
    and condition; {"unsupported": reason} for a tool condition it cannot run."""
    if condition in TOOL_CONDITIONS:
        reason = unsupported_reason(model)
        if reason:
            return {"unsupported": reason}
    tasks: dict[str, dict] = {}
    for branch, selected in selections.items():
        sha_of = {sid: hashlib.sha1(s["input"].encode()).hexdigest() for sid, s in selected.items()}
        loaded = ta.load_condition(branch, model, condition, per_task, selected, notes, entries)
        for task in ta.TASKS:
            if ta.BRANCH_OF_PREFIX[task.split("_")[0]] != branch:
                continue
            task_rows = [r for r in loaded.rows if r["task"] == task]
            if not task_rows:
                continue
            record = {"scores": per_question(task_rows, task), "rows": task_rows,
                      "source": loaded.source}
            if condition != "single" and loaded.key:
                record["tool"] = ta.tool_stats(task_rows, task, loaded.usage, sha_of, notes, loaded.name)
            tasks[task] = record
    return {"tasks": tasks}


def task_record(task: str, data: dict) -> dict:
    """The per-task figures: the main metric, n, unreadable and valid shares."""
    rows = data["rows"]
    answered = [r for r in rows if not r.get("error")]
    score, n = ta.task_score(rows, task)
    record = {"score": score, "n": n,
              "unreadable": (sum(bool(r.get("parse_failure")) for r in answered) / len(answered)
                             if answered else math.nan)}
    field = VALID_FIELD.get(task)
    if field:
        values = [float(r["score"][field]) for r in answered if field in (r.get("score") or {})]
        record["valid"] = sum(values) / len(values) if values else math.nan
    tool = data.get("tool") or {}
    for key in ("rdkit_use_rate", "rdkit_try_rate", "tool_rate", "mean_calls"):
        if key in tool:
            record[key] = tool[key]
    return record


def aggregate_ci(tasks: dict, floors: dict, n_boot: int, seed: int,
                 expected: int | None = None) -> dict | None:
    """Mean skill above Level-0 over the aggregate tasks, with a question-bootstrap CI.

    Only over complete tasks: with `expected`, every aggregate task must have
    that many answered questions, so a partial cache never yields a number."""
    if not all(task in tasks and tasks[task]["scores"] for task in tr.AGGREGATE_TASKS):
        return None
    if expected is not None and any(len(tasks[t]["scores"]) < expected for t in tr.AGGREGATE_TASKS):
        return None
    values = {t: np.array(list(tasks[t]["scores"].values())) for t in tr.AGGREGATE_TASKS}
    points = {t: float(v.mean()) for t, v in values.items()}
    draws = tr.aggregate({t: tr.question_bootstrap(v, t, n_boot, seed) for t, v in values.items()},
                         floors)
    return {"value": float(tr.aggregate(points, floors)), "ci95": tr.percentile_ci(draws)}


def paired_difference(a: dict, b: dict, floors: dict, n_boot: int, seed: int) -> dict | None:
    """Aggregate skill of b minus a on the questions both answered, with a paired
    bootstrap: per task the same resampled questions for both."""
    if not all(t in a and t in b for t in tr.AGGREGATE_TASKS):
        return None
    boot_a, boot_b, point_a, point_b, n = {}, {}, {}, {}, {}
    for t in tr.AGGREGATE_TASKS:
        shared = sorted(set(a[t]["scores"]) & set(b[t]["scores"]))
        if not shared:
            return None
        va = np.array([a[t]["scores"][s] for s in shared])
        vb = np.array([b[t]["scores"][s] for s in shared])
        rng = np.random.default_rng([seed, list(tr.TASKS).index(t), len(shared)])
        index = rng.integers(0, len(shared), size=(n_boot, len(shared)))
        boot_a[t], boot_b[t] = va[index].mean(axis=1), vb[index].mean(axis=1)
        point_a[t], point_b[t] = float(va.mean()), float(vb.mean())
        n[t] = len(shared)
    draws = tr.aggregate(boot_b, floors) - tr.aggregate(boot_a, floors)
    return {"value": float(tr.aggregate(point_b, floors) - tr.aggregate(point_a, floors)),
            "ci95": tr.percentile_ci(draws), "n_questions": n}


def comparisons(pair: dict) -> list[tuple[str, tuple, tuple]]:
    """(label, (model, condition) of a, (model, condition) of b): b - a."""
    out = []
    bs, bt = pair["base_single"], pair["base_tools"]
    for ft in pair["ft"]:
        if bt:
            out += [(f"BASE+rdkit - {ft}", (ft, "single"), (bt, "rdkit")),
                    (f"BASE+bare - {ft}", (ft, "single"), (bt, "bare"))]
        if bs:
            out.append((f"BASE single - {ft} single", (ft, "single"), (bs, "single")))
        out += [(f"{ft}+rdkit - {ft}", (ft, "single"), (ft, "rdkit")),
                (f"{ft}+bare - {ft}", (ft, "single"), (ft, "bare")),
                (f"{ft} none - {ft} single", (ft, "single"), (ft, "none"))]
    if bt and bt == bs:  # one base model: what the harness alone changes for it
        out.append(("BASE none - BASE single", (bs, "single"), (bt, "none")))
    return [c for c in out if c[1][0] and c[2][0]]


def analyse(names: list[str], per_task: int, full_limit: int, n_boot: int, seed: int) -> dict:
    registry = trend_config.load_registry()
    pairs = pairs_of(registry)
    names = names or sorted(pairs)
    notes: list[str] = []
    selections = {b: ta.selected_samples(b, per_task) for b in ta.BRANCHES}
    floors = tr.level0_floors(per_task)
    full_selections = {b: ta.selected_samples(b, full_limit) for b in ta.BRANCHES}
    full_floors = tr.level0_floors(full_limit)
    result = {"per_task": per_task, "full_limit": full_limit, "n_boot": n_boot, "seed": seed,
              "level0": floors, "notes": list(NOTES), "pairs": {}}
    for pair_name in names:
        pair = pairs[pair_name]
        models = list(dict.fromkeys(pair["ft"] + [m for m in (pair["base_single"], pair["base_tools"]) if m]))
        data: dict[tuple, dict] = {}
        record = {"ft": pair["ft"], "base_single": pair["base_single"],
                  "base_tools": pair["base_tools"], "models": {}, "comparisons": {}, "full": {}}
        for model in models:
            entry = registry[model]
            role = entry["role"]
            conditions = [c for c in CONDITIONS
                          if (c == "single" and entry["single_call"])
                          or (c != "single" and entry["tool_port"] is not None)]
            model_record = {"label": entry["label"], "role": role, "hf_id": entry["hf_id"],
                            "native_format": entry["native_format"], "conditions": {}}
            for condition in conditions:
                loaded = load_model(model, condition, per_task, selections, registry, notes)
                if "unsupported" in loaded:
                    model_record["conditions"][condition] = {"supported": False,
                                                             "reason": loaded["unsupported"]}
                    continue
                data[(model, condition)] = loaded["tasks"]
                model_record["conditions"][condition] = {
                    "supported": True,
                    "tasks": {t: task_record(t, d) for t, d in loaded["tasks"].items()},
                    "aggregate": aggregate_ci(loaded["tasks"], floors, n_boot, seed, per_task),
                }
            record["models"][model] = model_record
        for label, a, b in comparisons(pair):
            if a in data and b in data:
                record["comparisons"][label] = paired_difference(data[a], data[b], floors, n_boot, seed)
        # The full benchmark: fine-tune against base, single call.
        if pair["base_single"]:
            base_full = load_model(pair["base_single"], "single", full_limit, full_selections,
                                   registry, notes)["tasks"]
            for ft in pair["ft"]:
                ft_full = load_model(ft, "single", full_limit, full_selections, registry, notes)["tasks"]
                record["full"][f"BASE single - {ft} single"] = {
                    "ft": aggregate_ci(ft_full, full_floors, n_boot, seed, full_limit),
                    "base": aggregate_ci(base_full, full_floors, n_boot, seed, full_limit),
                    "difference": paired_difference(ft_full, base_full, full_floors, n_boot, seed),
                }
        if pair["base_tools"] and pair["base_tools"] != pair["base_single"]:
            record["caveat"] = (f"base single call = {registry[pair['base_single']]['label']}, "
                                f"base with tools = {registry[pair['base_tools']]['label']} "
                                "(a newer base of the same size: the former has no function calling)")
        result["pairs"][pair_name] = record
    result["notes"] += sorted(set(notes))
    return result


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

CSV_FIELDS = ["pair", "model", "label", "role", "condition", "supported", "task", "abbrev",
              "metric", "score", "n", "unreadable", "valid", "rdkit_use_rate", "rdkit_try_rate",
              "tool_rate", "mean_calls", "reason"]


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def write_csv(result: dict, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for pair, record in result["pairs"].items():
            for model, m in record["models"].items():
                for condition, c in m["conditions"].items():
                    base = {"pair": pair, "model": model, "label": m["label"], "role": m["role"],
                            "condition": condition, "supported": c["supported"]}
                    if not c["supported"]:
                        writer.writerow({**base, "reason": c["reason"]})
                        continue
                    for task, t in c["tasks"].items():
                        writer.writerow({**base, "task": task, "abbrev": ta.TASKS[task][0],
                                         "metric": ta.TASKS[task][4],
                                         **{k: _clean(t.get(k)) for k in CSV_FIELDS if k in t}})


def _pct(entry) -> str:
    if not entry:
        return "--"
    lo, hi = entry["ci95"]
    return f"{100 * entry['value']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def _tex(text: str) -> str:
    return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")


def latex(result: dict) -> str:
    """Aggregate skill above Level-0 (%, 95% CI) per model and condition, then the
    paired differences, in points of skill."""
    lines = [
        "% Generated by scripts/ft_analysis.py -- do not edit by hand.",
        *(f"% {note}" for note in NOTES[:2]),
        "\\begin{tabular}{lllcccc}", "\\toprule",
        "\\textbf{Pair} & \\textbf{Model} & \\textbf{Role} & \\textbf{Single call} & "
        "\\textbf{Harness, no tool} & \\textbf{+Python} & \\textbf{+Python+RDKit} \\\\",
        "\\midrule",
    ]
    for pair, record in result["pairs"].items():
        for i, (model, m) in enumerate(record["models"].items()):
            cells = []
            for condition in CONDITIONS:
                c = m["conditions"].get(condition)
                if c is None:
                    cells.append("")
                elif not c["supported"]:
                    cells.append("n/s")
                else:
                    cells.append(_pct(c["aggregate"]))
            lines.append(f"{_tex(pair) if i == 0 else ''} & {_tex(m['label'])} & {m['role']} & "
                         + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "", "\\begin{tabular}{llc}", "\\toprule",
              "\\textbf{Pair} & \\textbf{Difference} & \\textbf{Skill points [95\\% CI]} \\\\",
              "\\midrule"]
    for pair, record in result["pairs"].items():
        for label, d in record["comparisons"].items():
            lines.append(f"{_tex(pair)} & {_tex(label)} & {_pct(d) if d else '--'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def plot(result: dict, out: Path) -> None:
    """One panel per pair: aggregate skill above Level-0 per model and condition,
    with its 95% CI; 'n/s' where a condition is not supported."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = list(result["pairs"].items())
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 1, figsize=(8, 2.2 * len(pairs) + 0.6),
                             constrained_layout=True, squeeze=False)
    for ax, (pair, record) in zip(axes[:, 0], pairs):
        ft_index = 0
        y = 0
        ticks, labels = [], []
        for model, m in record["models"].items():
            if m["role"] == "ft":
                color = COLORS["ft"][ft_index % 2]
                ft_index += 1
            else:
                color = COLORS["base"]
            for condition in CONDITIONS:
                c = m["conditions"].get(condition)
                if c is None:
                    continue
                ticks.append(y)
                labels.append(f"{m['label']} · {LABELS[condition]}")
                if not c["supported"]:
                    ax.text(0.0, y, "  not supported", va="center", fontsize=7, color=MUTED)
                elif c["aggregate"]:
                    value, (lo, hi) = c["aggregate"]["value"], c["aggregate"]["ci95"]
                    ax.errorbar(100 * value, y, xerr=[[100 * (value - lo)], [100 * (hi - value)]],
                                fmt="o", color=color, markersize=5, capsize=2, linewidth=1.2)
                y += 1
            y += 0.6
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=7, color=INK)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(pair + (f"  ({record['caveat']})" if record.get("caveat") else ""),
                     fontsize=8, loc="left", color=INK)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=7)
    axes[-1, 0].set_xlabel("skill above the shortcut solution, % of the headroom (mean over tasks, EG and SRel excluded)",
                           fontsize=8, color=MUTED)
    from matplotlib.lines import Line2D

    axes[0, 0].legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=COLORS["ft"][0], label="fine-tune"),
        Line2D([], [], marker="o", linestyle="none", color=COLORS["ft"][1], label="second fine-tune"),
        Line2D([], [], marker="o", linestyle="none", color=COLORS["base"], label="base model"),
    ], loc="lower right", fontsize=7, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"ft_pairs.{suffix}", dpi=200)
    plt.close(fig)


def report(result: dict) -> None:
    for pair, record in result["pairs"].items():
        print(f"\n=== {pair} ===" + (f"  ({record['caveat']})" if record.get("caveat") else ""))
        for model, m in record["models"].items():
            cells = []
            for condition in CONDITIONS:
                c = m["conditions"].get(condition)
                if c is None:
                    continue
                if not c["supported"]:
                    cells.append(f"{condition}: n/s")
                    continue
                unread = [t["unreadable"] for t in c["tasks"].values() if not math.isnan(t["unreadable"])]
                share = f", unreadable {100 * sum(unread) / len(unread):.0f}%" if unread else ""
                cells.append(f"{condition}: {_pct(c['aggregate'])}{share}")
            print(f"  {m['label']:20} {m['role']:4}  " + "  |  ".join(cells))
        for label, d in record["comparisons"].items():
            print(f"    {label:40} {_pct(d) if d else '--'}")
        for label, full in record["full"].items():
            print(f"    full {result['full_limit']}/task: {label:30} "
                  f"{_pct(full['difference']) if full['difference'] else '--'}")
    print("\nNotes:\n  " + "\n  ".join(result["notes"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", help="pair ids (default: all)")
    ap.add_argument("--per-task", type=int, default=100)
    ap.add_argument("--full-limit", type=int, default=5000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output/ft_pairs")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    result = analyse(args.pairs or [], args.per_task, args.full_limit, args.boot, args.seed)
    for record in result["pairs"].values():
        for m in record["models"].values():
            if m["native_format"]:
                result["notes"].append(f"{m['label']} native format: {m['native_format']}")
    write_csv(result, out / "ft_pairs.csv")
    (out / "ft_pairs.json").write_text(json.dumps(_clean(result), indent=1, ensure_ascii=False))
    (out / "ft_pairs.tex").write_text(latex(result))
    plot(result, out)
    report(result)
    print(f"\nWritten to {out}/: ft_pairs.csv, ft_pairs.json, ft_pairs.tex, ft_pairs.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
