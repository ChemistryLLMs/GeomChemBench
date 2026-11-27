#!/usr/bin/env python3
"""Every run against the shortcut solution, task by task: the paper's overview figure.

One panel per task of the skill aggregate (every task but EG and SRel, which
string rules on the stereo tokens solve), plus the aggregate itself. Each run is
one point, at its skill above the shortcut solution:

    skill = (x - s) / (1 - s)

with x the run's score and s the score of the shortcut solution on the same
questions (all 5,000 for a full run, the first 100 for a 100-per-task run), so
that 0 is the shortcut solution and 100 a perfect score. Runs fall into three
series, the same as in scripts/cip_configuration.py:

  single call     answered in one call without reasoning: the open models run
                  on the full benchmark, and Kimi-K2, GLM-5 and DeepSeek-V3.2
                  through OpenRouter
  reasoning       reasoned before answering: gpt-oss-120b and ether0 on the full
                  benchmark; Grok-4.6, Gemini-3.8-Flash and Claude Opus 5.5
                  through OpenRouter; the GPT-5.6-Luna agent without RDKit
  RDKit tool      the +Python+RDKit runs of the tool table and the GPT-5.6-Luna
                  agent with RDKit

Skill below -100 (a score far below a high shortcut solution) is drawn at -100.
A tool run is drawn hollow on a task where it ran RDKit on fewer than half of the
questions, from scripts/tool_analysis.py's per-task RDKit use (run it first with
the tool-table models and --out output/tools_table3); the Codex agent's use is
counted by scripts/codex_harness.py instead and its points are drawn filled.

  .venv/bin/python scripts/key_figure.py
Writes output/figures/key_figure.{pdf,png} and key_figure.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import trend_analysis as tr  # noqa: E402
from cip_configuration import API, REASONS, TABLE3_TOOLS, NO_REASONING, REASONING, TOOL  # noqa: E402

OUT = ROOT / "output" / "figures"
FULL_RESULTS = ROOT / "Branches/chirality/benchmark/results"
TOOL_USE = ROOT / "output" / "tools_table3" / "tool_results.json"
CLIP = -100.0
MIN_RDKIT_USE = 0.5

LABELS = {
    "grok_46": "Grok-4.6",
    "gemini_38_flash": "Gemini-3.8-Flash",
    "claude_opus_55_high": "Claude Opus 5.5",
    "codex_gpt_56_luna_low": "GPT-5.6-Luna (agent)",
    "codex_gpt_56_luna_low_rdkit": "GPT-5.6-Luna (agent) + RDKit",
    "gpt_oss_120b": "gpt-oss-120b",
}


def runs() -> list[dict]:
    """Every run of the figure: name, result-file limit and series."""
    full = sorted(p.name.removesuffix("_5000ppt.json") for p in FULL_RESULTS.glob("*_5000ppt.json"))
    out = [{"name": n, "limit": 5000, "kind": "reasoning" if n in REASONS else "single"} for n in full]
    out += [{"name": n, "limit": 100, "kind": "reasoning" if n in REASONS else "single"} for n in API]
    out += [{"name": "claude_opus_55_high", "limit": 100, "kind": "reasoning"},
            {"name": "codex_gpt_56_luna_low", "limit": 100, "kind": "reasoning"}]
    out += [{"name": f"{n}_tools_rdkit", "limit": 100, "kind": "tool"} for n in TABLE3_TOOLS]
    out += [{"name": "codex_gpt_56_luna_low_rdkit", "limit": 100, "kind": "tool"}]
    return out


def rdkit_use() -> dict[tuple[str, str], float]:
    """(run name, task) -> share of questions on which the run applied RDKit."""
    if not TOOL_USE.exists():
        raise SystemExit(f"{TOOL_USE} missing: run scripts/tool_analysis.py for the tool-table models")
    return {(r["name"], r["task"]): r["rdkit_use_rate"]
            for r in json.loads(TOOL_USE.read_text(encoding="utf-8"))
            if r["condition"] == "rdkit" and r.get("rdkit_use_rate") is not None}


def collect() -> dict:
    floors = {5000: tr.level0_floors(5000), 100: tr.level0_floors(100)}
    use = rdkit_use()
    rows = []
    for run in runs():
        data, missing = tr.load_task_data(run["name"], run["limit"])
        if not data:
            print(f"skipped {run['name']}: no validated results")
            continue
        skills = {task: 100 * tr.skill(data[task]["value"], floors[run["limit"]][task])
                  for task in tr.AGGREGATE_TASKS if task in data}
        if len(skills) == len(tr.AGGREGATE_TASKS):
            skills["mean"] = float(np.mean([skills[t] for t in tr.AGGREGATE_TASKS]))
        hollow = sorted(task for task in skills if task != "mean"
                        and use.get((run["name"], task), 1.0) < MIN_RDKIT_USE) if run["kind"] == "tool" else []
        rows.append({**run, "label": LABELS.get(run["name"], run["name"]), "skill": skills,
                     "missing": missing, "rdkit_rarely_used": hollow})
    return {"floors": floors, "runs": rows}


def plot(result: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    columns = list(tr.AGGREGATE_TASKS) + ["mean"]
    titles = {task: tr.TASKS[task][0] for task in tr.AGGREGATE_TASKS} | {"mean": "Mean"}
    kinds = [("single", NO_REASONING, "single call"), ("reasoning", REASONING, "reasoning"),
             ("tool", TOOL, "RDKit tool")]
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(tr.PRINT_WIDTH, 3.1))
    for ci, col in enumerate(columns):
        for ki, (kind, colour, _) in enumerate(kinds):
            members = [r for r in result["runs"] if r["kind"] == kind and col in r["skill"]]
            values = np.array([r["skill"][col] for r in members])
            rare = np.array([col in r["rdkit_rarely_used"] for r in members])
            if not len(values):
                continue
            x = ci + (ki - 1) * 0.27
            shown = np.maximum(values, CLIP)
            ax.boxplot(shown, positions=[x], widths=0.22, showfliers=False, whis=(0, 100),
                       medianprops={"color": colour, "linewidth": 1.4},
                       boxprops={"color": colour, "linewidth": 0.8},
                       whiskerprops={"color": colour, "linewidth": 0.6},
                       capprops={"color": colour, "linewidth": 0.6})
            jitter = rng.uniform(-0.07, 0.07, len(shown))
            ax.scatter(x + jitter[~rare], shown[~rare], s=8, color=colour, alpha=0.8,
                       linewidths=0, zorder=3)
            ax.scatter(x + jitter[rare], shown[rare], s=8, facecolors="white",
                       edgecolors=colour, linewidths=0.7, zorder=3)
    if "mean" in columns:
        ax.axvline(len(columns) - 1.5, color=tr.GRID, linewidth=0.8)
    ax.axhline(0, color=tr.INK, linewidth=0.9)
    ax.axhline(100, color=tr.INK_SOFT, linewidth=0.6, linestyle=":")
    ax.set_xticks(range(len(columns)), [titles[c] for c in columns], fontsize=7.5)
    ax.set_xlim(-0.6, len(columns) - 0.4)
    ax.set_ylim(CLIP - 6, 106)
    ax.set_ylabel("Skill above the shortcut solution (%)", fontsize=7.5, color=tr.INK_SOFT)
    tr._style(ax)
    handles = [Line2D([], [], marker="o", color=c, linestyle="none", markersize=4, label=l)
               for _, c, l in kinds]
    handles.append(Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=TOOL,
                          linestyle="none", markersize=4, label="RDKit run on < half the questions"))
    ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="lower left", ncol=4,
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"key_figure.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def main() -> int:
    result = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key_figure.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    plot(result)
    counts = {k: sum(r["kind"] == k for r in result["runs"]) for k in ("single", "reasoning", "tool")}
    print(f"runs: {counts}; written to {OUT}")
    for col in list(tr.AGGREGATE_TASKS) + ["mean"]:
        line = []
        for kind in ("single", "reasoning", "tool"):
            v = [r["skill"][col] for r in result["runs"] if r["kind"] == kind and col in r["skill"]]
            line.append(f"{kind} med {np.median(v):6.1f} max {max(v):6.1f} (n={len(v)})")
        print(f"{tr.TASKS[col][0] if col in tr.TASKS else 'mean':5s} " + " | ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
