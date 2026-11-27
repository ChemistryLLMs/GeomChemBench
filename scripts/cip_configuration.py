"""Does a model's R/S answer follow the configuration? One point per model run.

The main-text figure of the CIP result. For every run, on the CIP questions whose
key is R or S, accuracy is taken among the model's R and S answers twice: on the
questions whose centre is S (x) and on those whose centre is R (y).

  x + y = 100          the answer does not depend on the configuration; where a
                       point sits along that line is only how often the model
                       says R (top left: always R; bottom right: always S)
  top-right corner     every centre right
  bottom-left corner   every centre inverted

With R and S questions in equal numbers, accuracy on them is about (x + y) / 2,
so lines parallel to x + y = 100 are lines of equal accuracy.

Runs: every single call on the full benchmark (5,000 questions per task, 3,332 of
CIP with a centre), the API models of the main table and the Codex agent on the
first 100 questions per task (72 with a centre), and the +Python+RDKit runs of
main-text Table 3 on those 100. The shortcut solution of CIP (the most common label
for each shape of the stereo tag) is drawn as a star.

  .venv/bin/python scripts/cip_configuration.py
Writes output/trend/cip_configuration.{pdf,png,json}.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import trend_analysis as tr  # noqa: E402

RESULTS = ROOT / "Branches/chirality/benchmark/results"
BENCHMARK = ROOT / "Branches/chirality/benchmark/benchmark.json"
OUT = ROOT / "output" / "trend"
NO_REASONING, REASONING, TOOL = tr.CONTEXT, "#2a78d6", "#eb6834"
R, S = "A", "B"  # option letters of the CIP task

LABELS = {
    "chemdfm_r_14b": "ChemDFM-R-14B", "chemdfm_v2_14b": "ChemDFM-v2.0-14B", "chemllm_7b": "ChemLLM-7B",
    "deepseek_67b": "DeepSeek-LLM-67B", "ether0": "ether0", "glm4_32b": "GLM-4-32B",
    "gpt_oss_120b": "gpt-oss-120b", "granite42_30b": "Granite-4.2-30B",
    "internlm2_chat_7b": "InternLM2-Chat-7B", "intern_s1_mini": "Intern-S1-mini",
    "llasmol_mistral_7b": "LlaSMol-Mistral-7B", "mistral_7b_v01": "Mistral-7B-v0.1",
    "mistral_7b_v03": "Mistral-7B-v0.3", "mistral_small_24b": "Mistral-Small-24B",
    "mixtral_8x7b": "Mixtral-8x7B", "olmo31_32b": "OLMo-3.1-32B", "qwen15_72b": "Qwen1.5-72B",
    "qwen25_7b": "Qwen2.5-7B", "qwen25_14b": "Qwen2.5-14B", "qwen25_72b": "Qwen2.5-72B",
    "qwen2_72b": "Qwen2-72B", "qwen35_0_8b": "Qwen3.5-0.8B", "qwen35_2b": "Qwen3.5-2B",
    "qwen35_4b": "Qwen3.5-4B", "qwen35_9b": "Qwen3.5-9B", "qwen35_27b": "Qwen3.5-27B",
    "qwen35_35b_a3b": "Qwen3.5-35B-A3B", "qwen35_122b_a10b": "Qwen3.5-122B-A10B",
    "qwen36_27b": "Qwen3.6-27B", "qwen38_27b": "Qwen3.8-27B", "qwen3_235b": "Qwen3-235B",
    "qwen3_32b": "Qwen3-32B", "qwen3_8b": "Qwen3-8B", "yi_34b": "Yi-34B",
    "chemcraft_7b": "ChemCraft-7B", "grok_46": "Grok-4.6", "gemini_38_flash": "Gemini-3.8-Flash",
    "kimi_k2": "Kimi-K2", "glm_5": "GLM-5", "deepseek_v32": "DeepSeek-V3.2",
}
# Single-call runs whose model reasons before it answers (Methods, Supplementary S2, S13).
REASONS = {"gpt_oss_120b", "ether0", "grok_46", "gemini_38_flash"}
API = ["grok_46", "gemini_38_flash", "kimi_k2", "glm_5", "deepseek_v32"]
# The +Python+RDKit runs of main-text Table 3 (tool harness, first 100 questions per task).
TABLE3_TOOLS = ["qwen35_4b", "qwen35_9b", "qwen35_27b", "mistral_small_24b", "qwen25_14b", "qwen3_8b",
                "internlm2_chat_7b", "mistral_7b_v03", "qwen25_7b", "intern_s1_mini"]
# Labels set by hand where the automatic placement crowds them: offset in points, alignment.
PLACED = {
    "codex_gpt_56_luna_low+rdkit": (-5, 0, "right", "center"),
    "qwen35_27b+rdkit": (-5, 0, "right", "center"),
    "grok_46": (-5, 0, "right", "center"),
    "qwen35_4b+rdkit": (-5, 0, "right", "center"),
    "mistral_small_24b+rdkit": (0, -5, "center", "top"),
}
# Runs named on the figure; every other point is left unlabelled.
NAMED = {"grok_46", "claude_opus_55_high", "gpt_oss_120b", "gemini_38_flash", "ether0", "codex_gpt_56_luna_low",
         "qwen35_27b+rdkit", "qwen35_4b+rdkit", "mistral_small_24b+rdkit", "codex_gpt_56_luna_low+rdkit"}
# Runs drawn above the others: Claude Opus 5.5 falls on the point of Qwen3.5-27B + RDKit.
ON_TOP = {"claude_opus_55_high"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def r_shares(rows: list[dict]) -> dict:
    """Share of R among the R and S answers, for S centres and for R centres."""
    out = {}
    for key, side in ((S, "on_S"), (R, "on_R")):
        answers = [r["parsed"] for r in rows if r["ground_truth"] == key and r["parsed"] in (R, S)]
        k, n = sum(a == R for a in answers), len(answers)
        out[side] = {"share": k / n if n else float("nan"), "ci": wilson(k, n), "n": n,
                     "questions": sum(r["ground_truth"] == key for r in rows)}
    rows_rs = [r for r in rows if r["ground_truth"] in (R, S)]
    out["accuracy_rs"] = sum(r["parsed"] == r["ground_truth"] for r in rows_rs) / len(rows_rs)
    return out


def cip_rows(path: Path, limit: int | None) -> list[dict]:
    rows = [r for r in json.loads(path.read_text(encoding="utf-8"))["results"] if r["task"] == "chirality_rs"]
    if limit is not None:
        rows.sort(key=lambda r: int(r["sample_id"].rsplit(".", 1)[1]))
        rows = rows[:limit]
    return rows


def shortcut_run(limit: int | None = None) -> dict:
    """The CIP shortcut solution: the most common label for each shape of the stereo tag,
    fitted on all 5,000 questions, as in Branches/tier0_baselines.py."""
    samples = [s for s in json.loads(BENCHMARK.read_text(encoding="utf-8")) if s["task"] == "chirality_rs"]

    def shape(smiles):
        return "none" if "@" not in smiles else ("@@" if "@@" in smiles else "@")

    by_shape: dict[str, Counter] = defaultdict(Counter)
    for s in samples:
        by_shape[shape(s["raw_input"])][s["raw_output"]] += 1
    guess = {tag: counts.most_common(1)[0][0] for tag, counts in by_shape.items()}
    rows = [{"ground_truth": s["raw_output"], "parsed": guess[shape(s["raw_input"])]} for s in samples]
    return r_shares(rows)


def collect() -> list[dict]:
    runs = []
    for path in sorted(RESULTS.glob("*_5000ppt.json")):
        name = path.name.removesuffix("_5000ppt.json")
        rows = cip_rows(path, None)
        if len(rows) != 5000:
            continue
        runs.append({"run": name, "label": LABELS.get(name, name), "questions": 5000,
                     "kind": "reasoning" if name in REASONS else "single", **r_shares(rows)})
    for name in API:
        runs.append({"run": name, "label": LABELS[name], "questions": 100,
                     "kind": "reasoning" if name in REASONS else "single",
                     **r_shares(cip_rows(RESULTS / f"{name}_100ppt.json", 100))})
    runs.append({"run": "codex_gpt_56_luna_low", "label": "GPT-5.6-Luna (agent)", "questions": 100,
                 "kind": "reasoning", **r_shares(cip_rows(RESULTS / "codex_gpt_56_luna_low_100ppt.json", 100))})
    runs.append({"run": "claude_opus_55_high", "label": "Claude Opus 5.5", "questions": 100,
                 "kind": "reasoning", **r_shares(cip_rows(RESULTS / "claude_opus_55_high_100ppt.json", 100))})
    for name in TABLE3_TOOLS:
        path = RESULTS / f"{name}_tools_rdkit_100ppt.json"
        runs.append({"run": f"{name}+rdkit", "label": f"{LABELS.get(name, name)} + RDKit", "questions": 100,
                     "kind": "tool", **r_shares(cip_rows(path, 100))})
    runs.append({"run": "codex_gpt_56_luna_low+rdkit", "label": "GPT-5.6-Luna (agent) + RDKit",
                 "questions": 100, "kind": "tool",
                 **r_shares(cip_rows(RESULTS / "codex_gpt_56_luna_low_rdkit_100ppt.json", 100))})
    return runs


def _keep_clear(ax, artist, pending, step_pt: float = 5.0) -> None:
    """Mark the area of a fixed text as taken, so that the labels placed later avoid it."""
    import numpy as np

    fig = ax.figure
    box = artist.get_window_extent(fig.canvas.get_renderer())
    step = step_pt * fig.dpi / 72
    inverse = ax.transData.inverted()
    for px in np.arange(box.x0, box.x1 + step / 2, step):
        for py in np.arange(box.y0, box.y1 + step / 2, step):
            x, y = inverse.transform((px, py))
            pending.append((x, y, None))


def draw(runs: list[dict], shortcut: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    side = 0.6 * tr.PRINT_WIDTH
    fig, ax = plt.subplots(figsize=(side, side))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.1, top=0.98)
    draw_on(ax, runs, shortcut)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cip_configuration.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def draw_on(ax, runs: list[dict], shortcut: dict) -> None:
    """Draw the configuration plane on ``ax``; used alone (draw) and as panel a of
    scripts/cip_token_figure.py. Call after the figure layout is set."""
    from matplotlib.lines import Line2D

    fig = ax.figure
    tr._style(ax)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Right when the centre is S (%)", color=tr.INK_SOFT, fontsize=7)
    ax.set_ylabel("Right when the centre is R (%)", color=tr.INK_SOFT, fontsize=7)
    fig.canvas.draw()

    pending: list[tuple] = []
    fixed = []
    # Lines of equal accuracy on the R/S questions, x + y = 2 acc: 50% (the answer does
    # not follow the configuration) and 75%.
    chance_style, line75_style = "-", (0, (1.5, 2))
    ax.plot([0, 100], [100, 0], color=tr.INK_SOFT, linewidth=0.9, linestyle=chance_style, zorder=1)
    ax.plot([50, 100], [100, 50], color=tr.INK_SOFT, linewidth=0.6, linestyle=line75_style, zorder=1)
    corner = dict(fontsize=6.2, color=tr.INK_SOFT)
    fixed.append(ax.text(99.5, 52, "75%", ha="right", va="bottom", **corner))
    fixed.append(ax.text(2.5, 101.5, "always R", ha="left", va="top", **corner))
    fixed.append(ax.text(101.5, 17, "always S", ha="right", va="bottom", **corner))

    colour = {"single": NO_REASONING, "reasoning": REASONING, "tool": TOOL}
    order = {"single": 0, "reasoning": 1, "tool": 2}
    for run in sorted(runs, key=lambda r: (r["run"] in ON_TOP, order[r["kind"]])):
        x, y = 100 * (1 - run["on_S"]["share"]), 100 * run["on_R"]["share"]
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        c = colour[run["kind"]]
        full = run["questions"] == 5000
        if not full:
            (sl, sh), (rl, rh) = run["on_S"]["ci"], run["on_R"]["ci"]
            xl, xh = 100 * (1 - sh), 100 * (1 - sl)
            ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - 100 * rl], [100 * rh - y]],
                        fmt="none", ecolor=c, elinewidth=0.5, alpha=0.35, capsize=0, zorder=2)
        ax.plot(x, y, marker="o" if full else "s", markersize=5 if full else 4.4, linestyle="none",
                markerfacecolor=c, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        if run["run"] in PLACED:
            dx, dy, ha, va = PLACED[run["run"]]
            fixed.append(ax.annotate(run["label"], (x, y), xytext=(dx, dy), textcoords="offset points",
                                     ha=ha, va=va, fontsize=6.2, color=tr.INK_SOFT, zorder=4))
            pending.append((x, y, None))
        else:
            pending.append((x, y, run["label"] if run["run"] in NAMED else None))

    sx, sy = 100 * (1 - shortcut["on_S"]["share"]), 100 * shortcut["on_R"]["share"]
    ax.plot(sx, sy, marker="*", markersize=12, color=tr.INK, markeredgecolor="white",
            markeredgewidth=0.6, linestyle="none", zorder=2.5)
    pending.append((sx, sy, "shortcut solution"))

    handles = [
        (Line2D([], [], color=tr.INK_SOFT, linewidth=0.9, linestyle=chance_style),
         "50% right: ignores the configuration"),
        (Line2D([], [], color=tr.INK_SOFT, linewidth=0.6, linestyle=line75_style), "75% right"),
        (Line2D([], [], marker="o", color=NO_REASONING, linestyle="none", markersize=5,
                markeredgecolor="white"), "single call, no reasoning"),
        (Line2D([], [], marker="o", color=REASONING, linestyle="none", markersize=5,
                markeredgecolor="white"), "reasons before answering"),
        (Line2D([], [], marker="o", color=TOOL, linestyle="none", markersize=5,
                markeredgecolor="white"), "Python tool with RDKit"),
        (Line2D([], [], marker="o", color=tr.INK_SOFT, markerfacecolor="white", linestyle="none",
                markersize=5), "5,000 questions per task"),
        (Line2D([], [], marker="s", color=tr.INK_SOFT, markerfacecolor="white", linestyle="none",
                markersize=4.4), "first 100 per task"),
    ]
    legend = ax.legend([h for h, _ in handles], [t for _, t in handles], loc="lower left",
                       bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=6.2, handletextpad=0.3,
                       borderaxespad=0.2, labelcolor=tr.INK_SOFT)
    fig.canvas.draw()
    for artist in fixed + [legend]:
        _keep_clear(ax, artist, pending)
    tr._place_labels(ax, pending, fontsize=6.2)


def main() -> None:
    runs = collect()
    shortcut = shortcut_run()
    (OUT / "cip_configuration.json").write_text(
        json.dumps({"runs": runs, "shortcut_solution": shortcut}, indent=1), encoding="utf-8")
    for run in runs:
        print(f"{run['label']:36s} {run['kind']:9s} n={run['questions']:5d}  R|S {100*run['on_S']['share']:5.1f}"
              f"  R|R {100*run['on_R']['share']:5.1f}  acc(R/S) {100*run['accuracy_rs']:5.1f}")
    print("shortcut", {k: shortcut[k] for k in ("accuracy_rs",)}, 100 * shortcut["on_S"]["share"],
          100 * shortcut["on_R"]["share"])
    draw(runs, shortcut)


if __name__ == "__main__":
    main()
