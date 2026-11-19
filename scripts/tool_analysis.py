#!/usr/bin/env python3
"""Scores and tool use of the Qwen3.5 series with and without a run_python tool
(scripts/tool_harness.py).

Per model x task, four conditions:

  single  the ordinary single-call run, <model>_100ppt.json -- or a larger run
          of the same model (5000ppt) restricted to the first 100 questions of
          every task, the questions the harness runs answered. Every answer
          there is constrained to a JSON object.
  none    <model>_tools_none_100ppt.json: the harness, its prompts and its
          answer handling, no tool offered;
  bare    <model>_tools_bare_100ppt.json: run_python, standard library only;
  rdkit   <model>_tools_rdkit_100ppt.json: run_python with RDKit 2026.03.5.

none vs bare vs rdkit isolates the tool; single vs none shows what the
harness itself (free-form answers, the extra closing sentence) changes.

Main metric per task as in the paper: accuracy; Jaccard for tautomer set
prediction (TSP); Kendall tau for charge ranking (CR). Nothing is re-scored:
every figure is a mean of the per-question scores the runner stored, computed
the way the runner's own summary computes it (error rows left out), and checked
against that summary wherever a file holds exactly the questions used.

Tool use, from results/<name>_<N>ppt_usage.jsonl, per question:
  RDKit used     at least one call in which RDKit was applied: rdkit.Chem
                 loaded from the environment, exit 0, and the code calls an
                 RDKit function (tool_harness.call_record) -- S9's "ran RDKit
                 successfully", without counting a bare availability check
  RDKit loaded   at least one call that imported rdkit.Chem and exited 0
  RDKit tried    at least one call whose code imports or names rdkit
  calls          run_python calls, the share that failed, turns cut at the
                 token limit and calls that then failed with a SyntaxError
and per task the score split by whether RDKit was used, as S9 reported it.

Two tasks name RDKit in their own prompts -- TSP ("the standard RDKit
TautomerEnumerator transformation rules") and AP (the answer key is the
Gasteiger charge "as computed by RDKit") -- so on those two RDKit use is not
unprompted; the tables mark them.

Pairing. A usage log can hold rows of several harness keys (a run repeated
with other settings); usage rows are joined to result rows only under the key
the result rows were answered with, found by recomputing each row's inference
fingerprint with the runner's own build_inference_config. A result file not
yet written is read from its .jsonl cache, keeping only the rows of that key.
Where the key cannot be established the tool statistics are left out, with a
note, rather than joined across keys.

Works on partial results: a missing file is a gap, and a task with fewer
questions than asked is reported with its n.

Usage:
  .venv/bin/python scripts/tool_analysis.py
  .venv/bin/python scripts/tool_analysis.py --models qwen35_9b qwen35_27b --out output/tools_test

Writes to output/tools/: tool_results.csv and tool_results.json (one row per
model x task x condition), tool_scores_vs_size and tool_rdkit_use_vs_size as
PDF and PNG, and tool_table.tex (a LaTeX table snippet; task macros from
abbreviations.tex).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Branches"))
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_cache import sample_fingerprint  # noqa: E402
from benchmark_runner import select_samples  # noqa: E402
from tool_harness import (  # noqa: E402
    PORTS,
    model_defaults,
    read_usage,
    runner_fingerprint,
    usage_keys,
)

BRANCHES = ("tautomers", "chirality", "charges")
# A task name starts with the singular of its sub-benchmark (as in run_sweep).
BRANCH_OF_PREFIX = {"tautomer": "tautomers", "chirality": "chirality", "charge": "charges"}
CONDITIONS = ("single", "none", "bare", "rdkit")
TOOL_CONDITIONS = ("bare", "rdkit")
CONDITION_LABELS = {"single": "single call", "none": "no tool", "bare": "Python, no RDKit",
                    "rdkit": "Python + RDKit"}
# task -> (abbreviation, LaTeX macro, score field, summary field, metric name)
TASKS = {
    "tautomer_detection": ("TPR", r"\tTPR", "correct", "accuracy", "acc"),
    "tautomer_multi_detection": ("TS", r"\tTS", "correct", "accuracy", "acc"),
    "tautomer_enumeration": ("TSP", r"\tTSP", "jaccard", "avg_jaccard", "Jaccard"),
    "chirality_enantiomer": ("SRel", r"\tSRel", "correct", "accuracy", "acc"),
    "chirality_rs": ("CIP", r"\tCIP", "correct", "accuracy", "acc"),
    "chirality_convert": ("EG", r"\tEG", "correct", "accuracy", "acc"),
    "chirality_count": ("StC", r"\tStC", "correct", "accuracy", "acc"),
    "charge_sign": ("ACS", r"\tACS", "correct", "accuracy", "acc"),
    "charge_comparison": ("MNA", r"\tMNA", "correct", "accuracy", "acc"),
    "charge_ranking": ("CR", r"\tCR", "kendall_tau", "mean_kendall_tau", "tau"),
    "charge_acidic": ("AP", r"\tAP", "correct", "accuracy", "acc"),
}
# The tasks whose prompts name RDKit (tautomers' enumeration prompt, the
# acidic-proton system prompt).
RDKIT_IN_PROMPT = {"tautomer_enumeration", "charge_acidic"}
PROMPT_NOTE = ("TSP and AP name RDKit in their own prompts (the RDKit TautomerEnumerator "
               "rules; Gasteiger charges 'as computed by RDKit'): RDKit use on those two "
               "tasks is not unprompted.")
# Used when cluster/trend_models.yaml cannot be read; the same figures.
FALLBACK_MODELS = {
    "qwen35_0_8b": ("Qwen3.5-0.8B", 0.9, None),
    "qwen35_2b": ("Qwen3.5-2B", 2.3, None),
    "qwen35_4b": ("Qwen3.5-4B", 4.7, None),
    "qwen35_9b": ("Qwen3.5-9B", 9.7, None),
    "qwen35_27b": ("Qwen3.5-27B", 27.8, None),
    "qwen35_35b_a3b": ("Qwen3.5-35B-A3B", 36.0, 3.0),
    "qwen35_122b_a10b": ("Qwen3.5-122B-A10B", 125.1, 10.0),
}
# The three harness conditions take categorical slots 1-3 of the dataviz
# reference palette, which pass the colour-blind checks for every pair; the
# single-call run is a reference, drawn in grey and dashed. Each condition
# keeps its colour and marker in every figure.
STYLE = {
    "single": {"color": "#898781", "marker": "D", "linestyle": "--"},
    "none": {"color": "#2a78d6", "marker": "o", "linestyle": "-"},
    "bare": {"color": "#eb6834", "marker": "s", "linestyle": "-"},
    "rdkit": {"color": "#1baf7a", "marker": "^", "linestyle": "-"},
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def registry() -> dict[str, dict]:
    """Sizes and single-call ports from cluster/trend_models.yaml, read directly
    (trend_config.load_registry also needs the weights' location)."""
    try:
        import yaml

        sys.path.insert(0, str(ROOT / "cluster"))
        from trend_config import hashed_port

        document = yaml.safe_load((ROOT / "cluster/trend_models.yaml").read_text())
        return {entry["name_safe"]: {**entry, "port": entry.get("port") or hashed_port(entry["name_safe"])}
                for entry in document["models"]}
    except Exception as error:  # noqa: BLE001 -- the analysis must run without it
        print(f"warning: cluster/trend_models.yaml not read ({error}); built-in sizes used")
        return {}


def model_info(names: list[str], entries: dict) -> dict[str, dict]:
    info = {}
    for name in names:
        if name in entries:
            entry = entries[name]
            info[name] = {"label": entry["label"], "params_b": entry["params_b"],
                          "active_params_b": entry.get("active_params_b")}
        else:
            label, params, active = FALLBACK_MODELS.get(name, (name, math.nan, None))
            info[name] = {"label": label, "params_b": params, "active_params_b": active}
    return info


def selected_samples(branch: str, per_task: int) -> dict[str, dict]:
    """The first `per_task` questions of every task, as the runners select them."""
    path = ROOT / f"Branches/{branch}/benchmark/benchmark.json"
    samples = json.loads(path.read_text(encoding="utf-8"))
    return {s["sample_id"]: s for s in select_samples(samples, None, per_task, None)}


def find_result(branch: str, name: str, per_task: int) -> tuple[Path | None, int | None, str]:
    """The result file to read: <name>_<per_task>ppt, else the smallest larger run;
    the .jsonl cache of such a run when its .json has not been written yet."""
    results = ROOT / f"Branches/{branch}/benchmark/results"
    for suffix, source in ((".json", "result"), (".jsonl", "cache")):
        pattern = re.compile(rf"^{re.escape(name)}_(\d+)ppt{re.escape(suffix)}$")
        sizes = sorted(int(m.group(1)) for p in results.glob(f"{name}_*ppt{suffix}")
                       if (m := pattern.match(p.name)) and int(m.group(1)) >= per_task)
        if sizes:
            return results / f"{name}_{sizes[0]}ppt{suffix}", sizes[0], source
    return None, None, "missing"


def load_rows(path: Path, source: str) -> tuple[list[dict], dict]:
    if source == "result":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("results", []), data.get("summary", {})
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows, {}


def latest_per_question(rows: list[dict]) -> list[dict]:
    """As the cache keeps them: the last row per question, an error row voiding it."""
    kept: dict[str, dict] = {}
    for row in rows:
        if row.get("error"):
            kept.pop(row.get("sample_id"), None)
        else:
            kept[row.get("sample_id")] = row
    return list(kept.values())


def matching(rows, branch, name, base_url, selected, max_tokens=None) -> tuple[set[str] | None, str]:
    """Sample ids whose row was answered at this endpoint (and, for a reasoning
    model, with its answer budget) -- or None, and why, if the runner's
    fingerprint cannot be recomputed here."""
    try:
        fingerprint = runner_fingerprint(branch, name, base_url, max_tokens)
    except Exception as error:  # noqa: BLE001 -- reported by the caller
        return None, f"{type(error).__name__}: {error}"
    return {r["sample_id"] for r in rows
            if r.get("inference_fingerprint") == fingerprint(selected[r["sample_id"]])}, ""


def pick_key(rows, source, branch, name, usage_path, selected, notes,
             max_tokens=None) -> tuple[str | None, list]:
    """The harness key the result rows were answered under, and the rows to use.

    Cache rows are kept only if they belong to that key. Without a key the
    rows of a finished result file are still scored, but no usage is joined.
    """
    keep_if_unknown = rows if source == "result" else []
    candidates = usage_keys(usage_path)
    if not candidates:
        notes.append(f"{name} {branch}: no usage log; tool statistics left out")
        return None, keep_if_unknown
    matches = {}
    for key in candidates:
        found, error = matching(rows, branch, name, key, selected, max_tokens)
        if found is None:
            if source == "result" and len(candidates) == 1:
                notes.append(f"{name} {branch}: key not verified ({error}); "
                             "the usage log holds one key only, so it is used")
                return candidates[0], rows
            notes.append(f"{name} {branch}: cannot tie rows to a harness key "
                         f"({error}); tool statistics left out")
            return None, keep_if_unknown
        matches[key] = found
    best = max(candidates, key=lambda k: (len(matches[k]), candidates.index(k)))
    if not matches[best]:
        notes.append(f"{name} {branch}: no row was answered under a key of the usage log; "
                     "tool statistics left out")
        return None, keep_if_unknown
    if len(matches[best]) < len(rows):
        what = "cache rows of other settings left out" if source == "cache" else \
            "rows of other settings in a result file"
        notes.append(f"{name} {branch}: {len(rows) - len(matches[best])} {what}")
    return best, [r for r in rows if r["sample_id"] in matches[best]]


def task_score(rows: list[dict], task: str) -> tuple[float, int]:
    """Mean score over the rows that were answered, as the runner's summary has it."""
    field = TASKS[task][2]
    answered = [r for r in rows if not r.get("error")]
    if field == "correct":
        values = [float(bool(r.get("score", {}).get("correct"))) for r in answered]
    else:
        values = [float(r["score"][field]) for r in answered if field in r.get("score", {})]
    return (sum(values) / len(values) if values else math.nan), len(values)


def load_condition(branch, model, condition, per_task, selected, notes, entries):
    """One model's rows in one condition, restricted to the selected questions.

    single: its single-call run (the smallest run with at least per_task
    questions per task, cut to the selected ones; a cache file is kept only
    for rows answered at the single-call endpoint). none/bare/rdkit: its tool
    run, with the harness key its rows were answered under and the usage
    rows of that key. A reasoning model's answer budget enters both keys.
    """
    name = model if condition == "single" else f"{model}_tools_{condition}"
    path, size, source = find_result(branch, name, per_task)
    rows, summary = load_rows(path, source) if path else ([], {})
    if source == "cache":
        rows = latest_per_question(rows)
    stale = {r["sample_id"] for r in rows if r.get("sample_id") in selected
             and r.get("sample_fingerprint") != sample_fingerprint(selected[r["sample_id"]])}
    if stale:
        notes.append(f"{name} {branch}: {len(stale)} rows of another benchmark version left out")
    rows = [r for r in rows if r.get("sample_id") in selected and r["sample_id"] not in stale]
    usage, key = {}, None
    if condition == "single":
        max_tokens = (entries.get(model) or {}).get("max_tokens")
        if source == "cache" and rows:
            port = (entries.get(model) or {}).get("port")
            found, _error = matching(rows, branch, name, f"http://127.0.0.1:{port}/v1",
                                     selected, max_tokens) if port else (None, "no port")
            if found is None:
                notes.append(f"{name} {branch}: cache rows not tied to the "
                             "single-call endpoint; left out")
                rows = []
            else:
                if len(found) < len(rows):
                    notes.append(f"{name} {branch}: {len(rows) - len(found)} cache "
                                 "rows not answered at the single-call endpoint; left out")
                rows = [r for r in rows if r["sample_id"] in found]
    elif path:
        usage_path = path.parent / f"{name}_{size}ppt_usage.jsonl"
        key, rows = pick_key(rows, source, branch, name, usage_path, selected, notes,
                             model_defaults(model)["max_tokens"])
        usage = read_usage(usage_path, key) if key else {}
    return SimpleNamespace(name=name, path=path, size=size, source=source, rows=rows,
                           summary=summary, key=key, usage=usage)


def collect(models: list[str], per_task: int) -> tuple[list[dict], list[str], dict]:
    rows_out: list[dict] = []
    notes: list[str] = []
    entries = registry()
    info = model_info(models, entries)
    for branch in BRANCHES:
        selected = selected_samples(branch, per_task)
        sha_of = {sid: hashlib.sha1(s["input"].encode()).hexdigest() for sid, s in selected.items()}
        for model in models:
            for condition in CONDITIONS:
                loaded = load_condition(branch, model, condition, per_task, selected, notes, entries)
                name, path, size, source = loaded.name, loaded.path, loaded.size, loaded.source
                rows, summary, key, usage = loaded.rows, loaded.summary, loaded.key, loaded.usage
                for task in TASKS:
                    if BRANCH_OF_PREFIX[task.split("_")[0]] != branch:
                        continue
                    task_rows = [r for r in rows if r["task"] == task]
                    score, n = task_score(task_rows, task)
                    record = {
                        "model": model, **info[model], "task": task, "abbrev": TASKS[task][0],
                        "metric": TASKS[task][4], "condition": condition, "name": name,
                        "source": source if task_rows else "missing",
                        "file": path.name if path else None, "n": n,
                        "n_expected": per_task, "score": score, "harness_key": key,
                        "rdkit_in_prompt": task in RDKIT_IN_PROMPT,
                    }
                    # The summary figure, where the file holds exactly these questions.
                    stored = summary.get(task, {}).get(TASKS[task][3])
                    if stored is not None and size == per_task and n and abs(stored - score) > 1e-3:
                        notes.append(f"{name} {task}: rows give {score:.4f}, summary {stored}")
                    if condition != "single" and key:
                        record.update(tool_stats(task_rows, task, usage, sha_of, notes, name))
                    rows_out.append(record)
    return rows_out, notes, info


def tool_stats(task_rows, task, usage, sha_of, notes, name) -> dict:
    """Tool use over the answered questions of one task, joined by question hash."""
    answered = [r for r in task_rows if not r.get("error")]
    joined = [(r, usage.get((task, sha_of[r["sample_id"]]))) for r in answered]
    missing = sum(u is None for _, u in joined)
    if missing and answered:
        notes.append(f"{name} {task}: {missing} answered questions have no usage row")
    joined = [(r, u) for r, u in joined if u is not None]
    n = len(joined)
    calls = sum(u.get("n_calls", 0) for _, u in joined)
    used = [r for r, u in joined if u.get("rdkit_used")]
    not_used = [r for r, u in joined if not u.get("rdkit_used")]
    imports = Counter()
    for _, u in joined:
        imports.update(u.get("other_imports", {}))

    def share(predicate):
        return sum(bool(predicate(u)) for _, u in joined) / n if n else math.nan

    def total(field):
        return sum(u.get(field, 0) or 0 for _, u in joined)

    score_used, n_used = task_score(used, task)
    score_not, n_not = task_score(not_used, task)
    return {
        "n_usage": n,
        "rdkit_use_rate": share(lambda u: u.get("rdkit_used")),
        "rdkit_loaded_rate": share(lambda u: u.get("rdkit_loaded_any")),
        "rdkit_try_rate": share(lambda u: u.get("n_rdkit_calls")),
        "tool_rate": share(lambda u: u.get("n_calls")),
        "mean_calls": calls / n if n else math.nan,
        "failed_call_share": total("n_failed") / calls if calls else math.nan,
        "rdkit_calls": total("n_rdkit_calls"),
        "rdkit_applied_calls": total("n_rdkit_applied"),
        "syntax_error_calls": total("n_syntax_errors"),
        "truncated_syntax_errors": total("n_truncated_syntax_errors"),
        "length_turn_rate": share(lambda u: u.get("n_length_turns")),
        "length_turns": total("n_length_turns"),
        "results_cut": total("n_results_cut"),
        "pip_attempts": total("pip_attempts"),
        "cap_hit_rate": share(lambda u: u.get("cap_hit")),
        "unparsed_rate": share(lambda u: u.get("unparsed_tool_call")),
        "other_imports": dict(imports.most_common()),
        "score_rdkit_used": score_used, "n_rdkit_used": n_used,
        "score_rdkit_not_used": score_not, "n_rdkit_not_used": n_not,
    }


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------

CSV_FIELDS = [
    "model", "label", "params_b", "active_params_b", "task", "abbrev", "metric", "condition",
    "source", "file", "n", "n_expected", "score", "rdkit_in_prompt", "n_usage",
    "rdkit_use_rate", "rdkit_loaded_rate", "rdkit_try_rate", "tool_rate", "mean_calls",
    "failed_call_share", "rdkit_calls", "rdkit_applied_calls", "syntax_error_calls",
    "truncated_syntax_errors", "length_turn_rate", "length_turns", "results_cut",
    "pip_attempts", "cap_hit_rate", "unparsed_rate", "score_rdkit_used", "n_rdkit_used",
    "score_rdkit_not_used", "n_rdkit_not_used", "harness_key",
]


def _clean(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def write_tables(records: list[dict], out: Path) -> None:
    with open(out / "tool_results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({k: _clean(record.get(k)) for k in CSV_FIELDS})
    (out / "tool_results.json").write_text(json.dumps(
        [{k: _clean(v) for k, v in r.items()} for r in records], indent=1, ensure_ascii=False))


def _fmt(value, metric) -> str:
    if _missing(value):
        return "--"
    return f"{100 * value:.1f}" if metric == "acc" else f"{value:.2f}"


def latex_table(records: list[dict], models: list[str], per_task: int) -> str:
    """Models down, tasks across: four rows of scores per model and the share of
    questions in which RDKit was used. A cell from fewer questions than asked
    carries a dagger; an asterisk marks the tasks whose prompts name RDKit."""
    by = {(r["model"], r["task"], r["condition"]): r for r in records}
    tasks = list(TASKS)
    lines = [
        "% Generated by scripts/tool_analysis.py -- do not edit by hand.",
        f"% {PROMPT_NOTE}",
        "\\begin{tabular}{ll" + "c" * len(tasks) + "}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Condition} & "
        + " & ".join(f"{TASKS[t][1]}{{}}" + ("$^\\ast$" if t in RDKIT_IN_PROMPT else "")
                     for t in tasks) + " \\\\",
        " & & " + " & ".join(TASKS[t][4].replace("tau", "$\\tau$") for t in tasks) + " \\\\",
        "\\midrule",
    ]
    for index, model in enumerate(models):
        label = next((r["label"] for r in records if r["model"] == model), model)
        for condition in CONDITIONS:
            cells = []
            for task in tasks:
                record = by.get((model, task, condition))
                cell = _fmt(record["score"], TASKS[task][4]) if record else "--"
                if record and record["n"] and record["n"] < per_task:
                    cell += "$^\\dagger$"
                cells.append(cell)
            first = label if condition == CONDITIONS[0] else ""
            lines.append(f"{first} & {CONDITION_LABELS[condition]} & " + " & ".join(cells) + " \\\\")
        used = []
        for task in tasks:
            rate = (by.get((model, task, "rdkit")) or {}).get("rdkit_use_rate")
            used.append("--" if _missing(rate) else f"{100 * rate:.0f}\\%")
        lines.append(" & \\textit{RDKit used} & " + " & ".join(used) + " \\\\")
        if index < len(models) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _setup_axes(ax, title: str):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.set_xticklabels(["1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=7, length=2)


def _series(records, models, info, task, condition, value_key):
    """(dense x, dense y, moe x, moe y), x in billions of total parameters."""
    by = {(r["model"], r["task"], r["condition"]): r for r in records}
    dense, moe = ([], []), ([], [])
    for model in models:
        record = by.get((model, task, condition))
        value = record.get(value_key) if record else None
        if _missing(value) or not record.get("n"):
            continue
        target = moe if info[model]["active_params_b"] else dense
        target[0].append(info[model]["params_b"])
        target[1].append(value)
    return dense, moe


def plot_panels(records, models, info, out: Path, stem: str, series: list[tuple], ylabel_for):
    """One panel per task, the conditions as lines through the dense models and
    hollow markers for the MoE models (at their total parameter count)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tasks = list(TASKS)
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.8), constrained_layout=True)
    for ax, task in zip(axes.flat, tasks):
        star = " *" if task in RDKIT_IN_PROMPT else ""
        _setup_axes(ax, f"{TASKS[task][0]}{star}  ({ylabel_for(task)})")
        low = -1.0 if ylabel_for(task) == "tau" else 0.0
        ax.set_ylim(low - 0.05, 1.06)  # room for markers at 0 and 1
        for condition, value_key, _label in series:
            style = STYLE[condition]
            dense, moe = _series(records, models, info, task, condition, value_key)
            if dense[0]:
                ax.plot(dense[0], dense[1], color=style["color"], marker=style["marker"],
                        linestyle=style["linestyle"], markersize=5, linewidth=1.5)
            if moe[0]:
                ax.plot(moe[0], moe[1], linestyle="none", marker=style["marker"], markersize=6,
                        markerfacecolor="white", markeredgecolor=style["color"], markeredgewidth=1.4)
    legend_ax = axes.flat[len(tasks)]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"],
                      linestyle=STYLE[c]["linestyle"], markersize=5, linewidth=1.5, label=label)
               for c, _k, label in series]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor="white",
                          markeredgecolor=MUTED, label="MoE (total parameters)"))
    legend_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=8, labelcolor=INK)
    legend_ax.text(0.0, 0.12, "x: parameters, billions (log scale)", fontsize=7, color=MUTED,
                   transform=legend_ax.transAxes)
    legend_ax.text(0.0, 0.02, "* the task's prompt names RDKit", fontsize=7, color=MUTED,
                   transform=legend_ax.transAxes)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=200)
    plt.close(fig)


def print_summary(records: list[dict], models: list[str]) -> None:
    by = {(r["model"], r["task"], r["condition"]): r for r in records}

    def pct(x):
        return "--" if _missing(x) else f"{100 * x:.0f}%"

    print(f"\n{'model':18} {'task':5} " + " ".join(f"{c:>7}" for c in CONDITIONS)
          + "  used  loaded  tried(bare)  calls/q  cut-turns  cut-SyntaxErr")
    for model in models:
        for task in TASKS:
            cells = []
            for condition in CONDITIONS:
                record = by.get((model, task, condition))
                cells.append(f"{_fmt(record['score'], TASKS[task][4]) if record else '--':>7}")
            rd, bare = by.get((model, task, "rdkit"), {}), by.get((model, task, "bare"), {})
            cut = sum(by.get((model, task, c), {}).get("length_turns", 0) or 0
                      for c in CONDITIONS[1:])
            syntax = sum(by.get((model, task, c), {}).get("truncated_syntax_errors", 0) or 0
                         for c in TOOL_CONDITIONS)
            calls = rd.get("mean_calls")
            star = "*" if task in RDKIT_IN_PROMPT else " "
            print(f"{model:18} {TASKS[task][0]:4}{star} " + " ".join(cells)
                  + f"  {pct(rd.get('rdkit_use_rate')):>4}  {pct(rd.get('rdkit_loaded_rate')):>6}"
                  + f"  {pct(bare.get('rdkit_try_rate')):>11}"
                  + f"  {'--' if _missing(calls) else f'{calls:.1f}':>7}  {cut:>9}  {syntax:>13}")



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(PORTS))
    ap.add_argument("--per-task", type=int, default=100)
    ap.add_argument("--out", default="output/tools")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    records, notes, info = collect(args.models, args.per_task)
    if not any(r["n"] for r in records):
        print("No results yet for these models.")
    write_tables(records, out)
    (out / "tool_table.tex").write_text(latex_table(records, args.models, args.per_task))
    plot_panels(
        records, args.models, info, out, "tool_scores_vs_size",
        [(c, "score", CONDITION_LABELS[c]) for c in CONDITIONS],
        lambda task: TASKS[task][4],
    )
    plot_panels(
        records, args.models, info, out, "tool_rdkit_use_vs_size",
        [("rdkit", "rdkit_use_rate", "RDKit used (Python + RDKit)"),
         ("bare", "rdkit_try_rate", "RDKit tried (Python, no RDKit)")],
        lambda task: "share of questions",
    )
    print_summary(records, args.models)
    print("\nNotes:\n  " + "\n  ".join([PROMPT_NOTE] + notes))
    print(f"\nWritten to {out}/: tool_results.csv, tool_results.json, "
          "tool_table.tex, tool_scores_vs_size.{pdf,png}, tool_rdkit_use_vs_size.{pdf,png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
