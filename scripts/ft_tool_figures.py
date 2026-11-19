#!/usr/bin/env python3
"""Figures for Supplementary Sections S13 and S14: chemistry fine-tunes, their
base models and a Python tool.

  fig1_date_ft       skill against release date: the general open models of the
                     full benchmark, and each fine-tune with an arrow from its base
  fig2_rdkit_split   accuracy on the questions where a model ran RDKit and on
                     those where it did not, the latter re-weighted to the same
                     task mix
  fig3_gain_vs_use   what RDKit adds (+Python+RDKit minus the harness without a
                     tool) against the share of questions with a tool call, and
                     with RDKit run
  fig4_task_gain     that gain per task, models x tasks
  fig5_pairs         per fine-tune: its base, the fine-tune, the base with RDKit
  fig7_format        unreadable answers, and skill on the readable answers only,
                     fine-tunes and bases on the full benchmark

(The size and date trends, the sixth figure of the set, are
scripts/trend_analysis.py's output/trend/trend_aggregate.)

Scores are skill above Level-0, as in scripts/ft_analysis.py: per task
(x - L0) / (1 - L0), averaged over the nine tasks other than EG and SRel. The tool runs
cover the first 100 questions of every task; fig1 and fig7 use the full 5,000.
fig1 takes the general models and the date fit from
output/trend/trend_results.json, so run scripts/trend_analysis.py first;
everything else is read from the stored runs the way scripts/ft_analysis.py
reads them, so the numbers are those of Table S9.

Usage:
  .venv/bin/python scripts/ft_tool_figures.py
  .venv/bin/python scripts/ft_tool_figures.py --boot 200 --out output/ft_figures_test

Writes to output/ft_figures/: fig*.pdf/.png and figures.json (the plotted values).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "Branches", ROOT / "scripts", ROOT / "cluster", ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import ft_analysis as fa  # noqa: E402
import tool_analysis as ta  # noqa: E402
import trend_analysis as tr  # noqa: E402
import trend_config  # noqa: E402

QWEN35 = ["qwen35_0_8b", "qwen35_2b", "qwen35_4b", "qwen35_9b", "qwen35_27b"]
# Categorical slots 1-3 of the dataviz reference palette, as in the other
# figures: the base models keep slot 1 and the fine-tunes slot 2 everywhere,
# the Qwen3.5 models (no fine-tune) slot 3; general models are context, grey.
BASE, FT, RECENT = "#2a78d6", "#eb6834", "#1baf7a"
CONTEXT = "#8a8985"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Diverging pair of the same palette: red (loss) - grey - blue (gain).
LOSS, MID, GAIN = "#e34948", "#f0efec", "#2a78d6"
ACC_TASKS = [t for t in tr.AGGREGATE_TASKS if ta.TASKS[t][2] == "correct"]
SKILL_LABEL = "skill above the shortcut solution (% of headroom, mean over tasks, EG and SRel excluded)"
FIGURES = ("fig5_pairs", "fig3_gain_vs_use", "fig4_task_gain", "fig2_rdkit_split", "fig7_format",
           "fig1_date_ft")


def pct(entry):
    return None if entry is None else {"value": 100 * entry["value"],
                                       "ci95": [100 * entry["ci95"][0], 100 * entry["ci95"][1]]}


class Runs:
    """The stored runs, loaded once per model, condition and question count."""

    def __init__(self, n_boot: int, seed: int):
        self.registry = trend_config.load_registry()
        self.pairs = fa.pairs_of(self.registry)
        self.n_boot, self.seed = n_boot, seed
        self.notes: list[str] = []
        self.selections = {n: {b: ta.selected_samples(b, n) for b in ta.BRANCHES} for n in (100, 5000)}
        self.floors = {n: tr.level0_floors(n) for n in (100, 5000)}
        self._cache: dict = {}

    def label(self, model: str) -> str:
        return self.registry[model]["label"]

    def tasks(self, model: str, condition: str, n: int = 100) -> dict | None:
        """task -> record as fa.load_model has it; None when the run is missing,
        unsupported or has no task at all."""
        key = (model, condition, n)
        if key not in self._cache:
            got = fa.load_model(model, condition, n, self.selections[n], self.registry, self.notes)
            tasks = got.get("tasks") or None
            self._cache[key] = tasks
        return self._cache[key]

    def skill(self, model: str, condition: str, n: int = 100, tasks: dict | None = None) -> dict | None:
        tasks = tasks or self.tasks(model, condition, n)
        if not tasks:
            return None
        # Complete runs only: a cancelled run's partial rows give no number.
        return pct(fa.aggregate_ci(tasks, self.floors[n], self.n_boot, self.seed, n))

    def gain(self, model: str, a: str = "none", b: str = "rdkit") -> dict | None:
        ta_, tb = self.tasks(model, a), self.tasks(model, b)
        if not ta_ or not tb:
            return None
        return pct(fa.paired_difference(ta_, tb, self.floors[100], self.n_boot, self.seed))

    def tool_models(self) -> list[str]:
        """Every model with a +Python+RDKit run: bases, fine-tunes, Qwen3.5."""
        names = []
        for pair in self.pairs.values():
            names += [m for m in [pair["base_tools"]] + pair["ft"] if m]
        names += QWEN35
        return [m for m in dict.fromkeys(names) if self.tasks(m, "rdkit")]

    def role(self, model: str) -> str:
        return self.registry[model]["role"] or "recent"


def colour(role: str) -> str:
    return {"base": BASE, "ft": FT}.get(role, RECENT)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200, facecolor="white")


# --------------------------------------------------------------------------
# fig1: release date
# --------------------------------------------------------------------------


def fig1_date(runs: Runs, out: Path, plt) -> dict:
    """Fig. 5 of the paper, at its printed width. Its encoding is that of the trend
    figures (scripts/trend_analysis.py): blue for the models of the date fit, with
    the fit's line and band; grey for every general model outside it, a hollow
    square for one that reasons; orange, here only, for the chemistry fine-tunes,
    each with an arrow from its base (which is blue or grey like any other model)."""
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    trend = json.loads((ROOT / "output/trend/trend_results.json").read_text())
    paired = {m for p in runs.pairs.values() for m in p["ft"] + [p["base_single"]] if m}
    general = [m for m in trend["models"] if m["complete"] and m["name_safe"] not in paired]
    record = {"general": [], "pairs": []}

    fig, ax = plt.subplots(figsize=(tr.PRINT_WIDTH, 4.7))
    tr._style(ax)
    pending, arrows, shown = [], [], []
    fit = trend["fits"]["date"]["level0"]
    in_fit = set(fit.get("models", []))
    years = [m["year"] for m in trend["models"] if m["name_safe"] in in_fit]
    if years and "slope" in fit:
        xs = np.linspace(min(years) - 0.1, max(years) + 0.1, 100)
        shown += tr._fit_line(ax, fit, xs, xs, 100)

    def dot(x, y, colour, reasoning=False, size=5.5):
        ax.plot(x, y, marker="s" if reasoning else "o", markersize=size, linestyle="none", zorder=4,
                markerfacecolor="white" if reasoning else colour,
                markeredgecolor=colour if reasoning else "white", markeredgewidth=1.0 if reasoning else 0.7)

    for m in general:
        y = 100 * m["aggregate"]["level0"]["value"]
        dot(m["year"], y, tr.FITTED if m["name_safe"] in in_fit else CONTEXT, m["reasoning"])
        pending.append((m["year"], y, m["label"]))
        shown.append(y)
        record["general"].append({"model": m["name_safe"], "year": m["year"], "skill": y,
                                  "params_b": m["params_b"], "in_fit": m["name_safe"] in in_fit})

    for name, pair in runs.pairs.items():
        base = pair["base_single"]
        if not base:
            continue
        b = runs.skill(base, "single", 5000)
        if not b:
            continue
        bx = tr.decimal_year(runs.registry[base]["release_date"])
        dot(bx, b["value"], tr.FITTED if base in in_fit else CONTEXT)
        pending.append((bx, b["value"], runs.label(base)))
        shown.append(b["value"])
        for ft in pair["ft"]:
            f = runs.skill(ft, "single", 5000)
            if not f:
                continue
            fx = tr.decimal_year(runs.registry[ft]["release_date"])
            ax.annotate("", xy=(fx, f["value"]), xytext=(bx, b["value"]),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=0.7,
                                        shrinkA=4, shrinkB=4, mutation_scale=7), zorder=3)
            dot(fx, f["value"], FT)
            pending.append((fx, f["value"], runs.label(ft)))
            shown.append(f["value"])
            arrows.append((bx, b["value"], fx, f["value"]))
            record["pairs"].append({"pair": name, "base": base, "ft": ft, "base_year": bx,
                                    "ft_year": fx, "base_skill": b, "ft_skill": f})
    tr._date_axis(ax, "Release date (Hugging Face repo creation)")
    tr._set_ylim(ax, shown, tr.SKILL_LIMITS, pad=0.06)
    ax.axhline(0, color=MUTED, linewidth=0.7, zorder=1)
    ax.set_ylabel("Skill above the shortcut solution\n(% of headroom, EG and SRel excluded)", color=MUTED, fontsize=7.5)
    # No title: the figure goes into the paper, where the caption carries it.
    s = fit["slope"]
    record["date_fit"] = {"slope": 100 * s["estimate"], "ci95": [100 * c for c in s["ci95"]],
                          "r2": fit["r2"], "n": fit["n"]}
    one = dict(linestyle="none", markersize=5.5)
    entries = [
        ((Patch(color=tr.FITTED, alpha=0.13, linewidth=0), Line2D([], [], color=tr.FITTED, linewidth=1.5)),
         f"fit to the {fit['n']} models of 24\u201372B, {100 * s['estimate']:+.1f} points a year (band: 95% CI)"),
        (Line2D([], [], marker="o", color=tr.FITTED, markeredgecolor="white", **one), "general open model in the fit"),
        (Line2D([], [], marker="o", color=CONTEXT, markeredgecolor="white", **one), "general open model, not fitted"),
        (Line2D([], [], marker="s", color=CONTEXT, markerfacecolor="white", **one), "reasons, not fitted"),
        (Line2D([], [], marker="o", color=FT, markeredgecolor="white", **one),
         "chemistry fine-tune (arrow from its base)"),
    ]
    fig.legend([h for h, _ in entries], [l for _, l in entries], loc="lower center", ncol=2, fontsize=6.6,
               frameon=False, handler_map={tuple: HandlerTuple(ndivide=1)}, handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    tr._place_labels(ax, pending, lines=arrows, fontsize=6.3)
    save(fig, out, "fig1_date_ft")
    plt.close(fig)
    return record


# --------------------------------------------------------------------------
# fig2: questions with and without RDKit
# --------------------------------------------------------------------------


def fig2_rdkit_split(runs: Runs, out: Path, plt, min_used: int = 20) -> list[dict]:
    """Accuracy over the accuracy tasks (TSP and CR have other metrics) on the
    questions where at least one call ran RDKit, against the questions where
    none did, re-weighted to the task mix of the former."""
    rows = []
    for model in runs.tool_models():
        tasks = runs.tasks(model, "rdkit")
        used_n, used_hits, not_std, weight = 0, 0.0, 0.0, 0
        per_task = {}
        for t in ACC_TASKS:
            tool = (tasks.get(t) or {}).get("tool") or {}
            nu, nn = tool.get("n_rdkit_used", 0), tool.get("n_rdkit_not_used", 0)
            if not nu:
                continue
            per_task[ta.TASKS[t][0]] = {"used": tool["score_rdkit_used"], "n_used": nu,
                                        "not_used": tool["score_rdkit_not_used"], "n_not_used": nn}
            used_n += nu
            used_hits += nu * tool["score_rdkit_used"]
            if nn:
                not_std += nu * tool["score_rdkit_not_used"]
                weight += nu
        if used_n < min_used:
            continue
        rows.append({"model": model, "label": runs.label(model), "role": runs.role(model),
                     "n_used": used_n, "used": 100 * used_hits / used_n,
                     "not_used_same_mix": 100 * not_std / weight if weight else None,
                     "per_task": per_task})
    rows.sort(key=lambda r: r["used"])

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4))
    style(ax)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    for y, r in enumerate(rows):
        xs = [v for v in (r["used"], r["not_used_same_mix"]) if v is not None]
        ax.plot([min(xs), max(xs)], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        if r["not_used_same_mix"] is not None:
            ax.plot(r["not_used_same_mix"], y, "o", markersize=8, markerfacecolor="white",
                    markeredgecolor=colour(r["role"]), markeredgewidth=1.6, zorder=3)
        ax.plot(r["used"], y, "o", markersize=8, color=colour(r["role"]), markeredgecolor="white", zorder=3)
        ax.annotate(f"n = {r['n_used']}", (max(xs), y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8, color=INK)
    ax.set_xlim(0, 108)
    ax.set_xlabel("accuracy, % (eight accuracy tasks pooled, 100 questions per task)",
                  color=MUTED, fontsize=8.5)
    ax.set_title("Accuracy with and without RDKit, +Python+RDKit runs", fontsize=10,
                 color=INK, loc="left")
    from matplotlib.lines import Line2D

    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=MUTED, markeredgecolor="white",
               label="questions where a call ran RDKit (n)"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=MUTED,
               label="questions without RDKit, same task mix"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.16 if len(rows) > 4 else -0.3),
        ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout()
    save(fig, out, "fig2_rdkit_split")
    plt.close(fig)
    return rows


# --------------------------------------------------------------------------
# fig3 and fig4: what RDKit adds
# --------------------------------------------------------------------------


def shares(tasks: dict) -> dict:
    """Share of all questions of a run with a readable tool call, and with RDKit run."""
    n = called = used = 0
    for record in tasks.values():
        tool = record.get("tool") or {}
        k = tool.get("n_usage", 0)
        if not k:
            continue
        n += k
        called += k * tool["tool_rate"]
        used += k * tool["rdkit_use_rate"]
    return {"tool_called": 100 * called / n if n else None,
            "rdkit_used": 100 * used / n if n else None, "n": n}


def fig3_gain_vs_use(runs: Runs, out: Path, plt) -> list[dict]:
    rows = []
    for model in runs.tool_models():
        g = runs.gain(model)
        rows.append({"model": model, "label": runs.label(model), "role": runs.role(model),
                     "gain": g, **shares(runs.tasks(model, "rdkit"))})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    pending = {}
    for ax, key, xlabel in ((axes[0], "tool_called", "questions with a readable tool call, %"),
                            (axes[1], "rdkit_used", "questions where a call ran RDKit, %")):
        style(ax)
        points = pending.setdefault(ax, [])
        for r in rows:
            if r["gain"] is None or r[key] is None:
                continue
            g = r["gain"]
            c = colour(r["role"])
            ax.errorbar(r[key], g["value"], yerr=[[g["value"] - g["ci95"][0]], [g["ci95"][1] - g["value"]]],
                        fmt="none", ecolor=c, elinewidth=1, alpha=0.8, zorder=2)
            ax.plot(r[key], g["value"], "o", color=c, markersize=7, markeredgecolor="white", zorder=3)
            points.append((r[key], g["value"], r["label"]))
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.set_xlim(-5, 105)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=8.5)
    axes[0].set_ylabel("+Python+RDKit minus harness without a tool\n(skill points, 95% paired CI)",
                       color=MUTED, fontsize=8.5)
    axes[0].set_title("Calling the tool", fontsize=10, color=INK, loc="left")
    axes[1].set_title("Running RDKit", fontsize=10, color=INK, loc="left")
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=c, markeredgecolor="white", label=l)
                        for c, l in ((BASE, "base of a fine-tune"), (FT, "chemistry fine-tune"),
                                     (RECENT, "Qwen3.5 (no fine-tune)"))],
               loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ax, points in pending.items():
        tr._place_labels(ax, points)
    save(fig, out, "fig3_gain_vs_use")
    plt.close(fig)
    return rows


def task_gain(runs: Runs, model: str, task: str, rng) -> dict | None:
    """Per-task skill gain of rdkit over none, on the questions both answered,
    with a paired bootstrap CI."""
    a, b = runs.tasks(model, "none"), runs.tasks(model, "rdkit")
    if not a or not b or task not in a or task not in b:
        return None
    shared = sorted(set(a[task]["scores"]) & set(b[task]["scores"]))
    if not shared:
        return None
    d = np.array([b[task]["scores"][s] - a[task]["scores"][s] for s in shared])
    scale = 100 / (1 - runs.floors[100][task])
    draws = d[rng.integers(0, len(d), size=(runs.n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": scale * d.mean(), "ci95": [scale * lo, scale * hi], "n": len(d)}


def fig4_task_gain(runs: Runs, out: Path, plt) -> dict:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    rng = np.random.default_rng(runs.seed)
    models = runs.tool_models()
    order = {"base": 0, "ft": 1, "recent": 2}
    models.sort(key=lambda m: (order[runs.role(m)], runs.registry[m]["params_b"]))
    tasks = tr.AGGREGATE_TASKS
    grid = np.full((len(models), len(tasks)), np.nan)
    record = {}
    for i, m in enumerate(models):
        record[m] = {}
        for j, t in enumerate(tasks):
            g = task_gain(runs, m, t, rng)
            record[m][ta.TASKS[t][0]] = g
            if g:
                grid[i, j] = g["value"]
    limit = max(10.0, float(np.nanmax(np.abs(grid))))
    cmap = LinearSegmentedColormap.from_list("gain", [LOSS, MID, GAIN])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(models) + 1.6))
    image = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i, m in enumerate(models):
        for j, t in enumerate(tasks):
            g = record[m][ta.TASKS[t][0]]
            if not g:
                ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            significant = g["ci95"][0] > 0 or g["ci95"][1] < 0
            ink = "white" if abs(g["value"]) > 0.55 * limit else INK
            ax.text(j, i, f"{g['value']:+.0f}", ha="center", va="center", fontsize=7, color=ink,
                    fontweight="bold" if significant else "normal")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([ta.TASKS[t][0] for t in tasks], fontsize=8, color=INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([runs.label(m) for m in models], fontsize=8, color=INK)
    for label, m in zip(ax.get_yticklabels(), models):
        label.set_color(colour(runs.role(m)) if runs.role(m) != "recent" else INK)
    for i in range(1, len(models)):
        if runs.role(models[i]) != runs.role(models[i - 1]):
            ax.axhline(i - 0.5, color="white", linewidth=3)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("What RDKit adds per task: +Python+RDKit minus harness without a tool",
                 fontsize=10, color=INK, loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("skill points (bold: 95% paired CI excludes 0)", fontsize=7.5, color=MUTED)
    bar.ax.tick_params(labelsize=7, colors=MUTED)
    bar.outline.set_visible(False)
    fig.tight_layout()
    save(fig, out, "fig4_task_gain")
    plt.close(fig)
    return record


# --------------------------------------------------------------------------
# fig5: the pairs
# --------------------------------------------------------------------------


def fig5_pairs(runs: Runs, out: Path, plt) -> list[dict]:
    rows = []
    for name, pair in runs.pairs.items():
        for ft in pair["ft"]:
            single = runs.skill(ft, "single")
            # ChemCraft-7B and Qwen2.5-7B have no single-call run: their pair is
            # compared in the harness without a tool.
            cond = "single" if single else "none"
            base_single = runs.skill(pair["base_single"], cond) if pair["base_single"] else None
            rows.append({
                "pair": name, "ft": ft, "label": runs.label(ft), "condition": cond,
                "ft_skill": single or runs.skill(ft, "none"),
                "base": pair["base_single"], "base_label": runs.label(pair["base_single"]),
                "base_skill": base_single,
                "base_tools": pair["base_tools"], "base_rdkit": runs.skill(pair["base_tools"], "rdkit"),
            })
    rows.sort(key=lambda r: r["ft_skill"]["value"])
    ref = {c: runs.skill("qwen35_4b", c) for c in ("single", "rdkit")}

    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.7))
    style(ax)
    ax.grid(False, axis="y")
    for c, dash, text in (("single", (4, 3), "Qwen3.5-4B"), ("rdkit", (1, 2), "Qwen3.5-4B + RDKit")):
        if ref[c]:
            ax.axvline(ref[c]["value"], color=RECENT, linewidth=1.2, dashes=dash, zorder=1)
            ax.text(ref[c]["value"], len(rows) - 0.4, f" {text}", fontsize=7, color=MUTED, va="bottom")
    marks = (("base_skill", BASE, "o", "base"), ("ft_skill", FT, "o", "fine-tune"),
             ("base_rdkit", BASE, "^", "base + Python + RDKit"))
    for y, r in enumerate(rows):
        values = [r[k]["value"] for k, *_ in marks if r[k]]
        ax.plot([min(values), max(values)], [y, y], color=GRID, linewidth=3, zorder=1,
                solid_capstyle="round")
        for key, c, marker, _ in marks:
            v = r[key]
            if not v:
                continue
            hollow = key == "base_rdkit"
            ax.errorbar(v["value"], y, xerr=[[v["value"] - v["ci95"][0]], [v["ci95"][1] - v["value"]]],
                        fmt="none", ecolor=c, elinewidth=0.8, alpha=0.5, zorder=2)
            ax.plot(v["value"], y, marker=marker, markersize=8, zorder=3,
                    markerfacecolor="white" if hollow else c,
                    markeredgecolor=c if hollow else "white", markeredgewidth=1.6)
    labels = []
    for r in rows:
        base = r["base_label"] + (f" / {runs.label(r['base_tools'])}" if r["base_tools"] != r["base"] else "")
        mark = "$^{\\dagger}$" if r["condition"] == "none" else ""
        labels.append(f"{r['label']}{mark}\nbase {base}")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7.5, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_xlabel(SKILL_LABEL + ", 100 questions per task", color=MUTED, fontsize=8.5)
    ax.set_title("Fine-tune, its base, and the base with a Python tool and RDKit",
                 fontsize=10, color=INK, loc="left", pad=14)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker=m, linestyle="none", markersize=7,
                      markerfacecolor="white" if k == "base_rdkit" else c,
                      markeredgecolor=c if k == "base_rdkit" else "white", markeredgewidth=1.4, label=l)
               for k, c, m, l in marks]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3,
              fontsize=7.5, frameon=False)
    fig.text(0.01, 0.01, "Single calls; † no single-call run, harness without a tool. "
             "Bars: 95% bootstrap over questions.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "fig5_pairs")
    plt.close(fig)
    return rows


# --------------------------------------------------------------------------
# fig7: answer format
# --------------------------------------------------------------------------


def fig7_format(runs: Runs, out: Path, plt) -> list[dict]:
    rows = []
    for name, pair in runs.pairs.items():
        for model in pair["ft"] + [pair["base_single"]]:
            tasks = runs.tasks(model, "single", 5000) if model else None
            skill = runs.skill(model, "single", 5000) if tasks else None
            if not skill:
                continue
            answered = [r for t in tasks.values() for r in t["rows"] if not r.get("error")]
            unreadable = sum(bool(r.get("parse_failure")) for r in answered)
            readable = {t: {"scores": {r["sample_id"]: d["scores"][r["sample_id"]] for r in d["rows"]
                                       if not r.get("parse_failure") and r["sample_id"] in d["scores"]}}
                        for t, d in tasks.items()}
            rows.append({"pair": name, "model": model, "label": runs.label(model),
                         "role": runs.role(model), "unreadable": 100 * unreadable / len(answered),
                         "n_unreadable": unreadable, "skill": skill,
                         "skill_readable": pct(fa.aggregate_ci(readable, runs.floors[5000],
                                                               runs.n_boot, runs.seed))})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 0.36 * len(rows) + 1.8), sharey=True,
                                      gridspec_kw={"width_ratios": [1, 1.6]})
    ys, y, last = [], 0, None
    for r in rows:
        if last is not None and r["pair"] != last:
            y += 0.6
        ys.append(y)
        y += 1
        last = r["pair"]
    for ax in (left, right):
        style(ax)
        ax.grid(False, axis="y")
    for y, r in zip(ys, rows):
        c = colour(r["role"])
        left.barh(y, r["unreadable"], height=0.7, color=c)
        left.annotate(f"{r['unreadable']:.1f}", (r["unreadable"], y), xytext=(3, 0),
                      textcoords="offset points", va="center", fontsize=7, color=MUTED)
        a, b = r["skill"]["value"], r["skill_readable"]["value"]
        right.plot([a, b], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        right.plot(a, y, "o", color=c, markersize=7, markeredgecolor="white", zorder=3)
        right.plot(b, y, "o", markersize=7, markerfacecolor="white", markeredgecolor=c,
                   markeredgewidth=1.6, zorder=3)
    left.set_yticks(ys)
    left.set_yticklabels([r["label"] for r in rows], fontsize=8, color=INK)
    left.invert_yaxis()
    left.set_xlabel("unreadable answers, % of 55,000", color=MUTED, fontsize=8.5)
    left.set_title("Answers the scorer could not read", fontsize=10, color=INK, loc="left")
    right.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    right.set_xlabel(SKILL_LABEL, color=MUTED, fontsize=8.5)
    right.set_title("Skill, all answers and readable answers only", fontsize=10, color=INK, loc="left")
    from matplotlib.lines import Line2D

    fig.legend(handles=[
        Line2D([], [], marker="s", linestyle="none", color=BASE, label="base"),
        Line2D([], [], marker="s", linestyle="none", color=FT, label="fine-tune"),
        Line2D([], [], marker="o", linestyle="none", color=MUTED, markeredgecolor="white",
               label="all answers (unreadable counted wrong)"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=MUTED,
               label="readable answers only"),
    ], loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out, "fig7_format")
    plt.close(fig)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output/ft_figures")
    ap.add_argument("--only", nargs="+", choices=FIGURES, help="draw these figures only; "
                    "figures.json keeps the stored values of the others")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    # TrueType, not Type 3, fonts in the PDFs: journals ask for them.
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    runs = Runs(args.boot, args.seed)
    stored = out / "figures.json"
    result = json.loads(stored.read_text()) if args.only and stored.exists() else {}
    result.update({"n_boot": args.boot, "seed": args.seed})
    draw = {"fig5_pairs": fig5_pairs, "fig3_gain_vs_use": fig3_gain_vs_use, "fig4_task_gain": fig4_task_gain,
            "fig2_rdkit_split": fig2_rdkit_split, "fig7_format": fig7_format, "fig1_date_ft": fig1_date}
    for key in FIGURES:
        if not args.only or key in args.only:
            result[key] = draw[key](runs, out, plt)
    result["notes"] = sorted(set(runs.notes) | set(result.get("notes", []) if args.only else []))
    (out / "figures.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"Written to {out}/: fig1-5, fig7 (.pdf/.png), figures.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
