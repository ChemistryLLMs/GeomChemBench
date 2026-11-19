"""Is the stereo tag read as a token or as a configuration? Main-text figure, two panels.

a  The configuration plane of scripts/cip_configuration.py: for every run, right
   answers on S centres against right answers on R centres, among its R and S answers.
b  The rewriting experiment (Supplementary Section S16): each molecule asked in five
   SMILES, the configuration unchanged. For each run, how far its answer follows the
   tag (share of R answers on the @ variants minus that on the @@ variants, x) and how
   far it follows the configuration (share of R answers on R centres minus that on S
   centres, y), in points, with 95% bootstrap intervals over molecules. A model that
   ties the tag to a letter lies on the x axis; one that reads the configuration lies
   on the y axis, above zero if it reads it right and below if it inverts it.

Reads Branches/chirality/benchmark/results/cip_rewrite_analysis.json (single calls,
200 molecules) and cip_rewrite_analysis_40.json (models that reason, 40 molecules),
written by scripts/cip_rewrite.py analyse, and the runs of scripts/cip_configuration.py.

  .venv/bin/python scripts/cip_token_figure.py
Writes output/trend/cip_token.{pdf,png,json}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cip_configuration as cc  # noqa: E402
import trend_analysis as tr  # noqa: E402

RESULTS = ROOT / "Branches/chirality/benchmark/results"
OUT = ROOT / "output" / "trend"

# The runs of Supplementary Table S13 (tab:s_rewrite), in its order.
SINGLE = {"qwen25_7b": "Qwen2.5-7B", "qwen35_9b": "Qwen3.5-9B", "qwen35_27b": "Qwen3.5-27B"}
# Labels as in panel a: "(agent)" is the Codex harness of Supplementary Section S9, at low
# effort unless "high" is given; the others ran through OpenRouter, at the default effort
# unless "high" is given.
REASONING = {
    "codex_gpt_56_luna_low": "GPT-5.6-Luna (agent)",
    "gpt_56_luna": "GPT-5.6-Luna",
    "gpt_56_luna_high": "GPT-5.6-Luna, high",
    "codex_gpt_56_sol_low": "GPT-5.6-Sol (agent)",
    "codex_gpt_56_sol_high": "GPT-5.6-Sol (agent), high",
    "grok_46_raw": "Grok-4.6",
}
# Label offsets in points and alignment, set by hand: the three Luna runs lie close together.
PLACED = {
    "qwen25_7b": (5, -4, "left", "top"),
    "qwen35_9b": (0, -6, "center", "top"),
    "qwen35_27b": (0, -6, "center", "top"),
    "grok_46_raw": (6, 0, "left", "center"),
    "codex_gpt_56_sol_high": (6, 0, "left", "center"),
    "codex_gpt_56_sol_low": (6, 0, "left", "center"),
    "codex_gpt_56_luna_low": (6, 3, "left", "center"),
    "gpt_56_luna_high": (5, -3, "left", "top"),
    "gpt_56_luna": (-6, 0, "right", "center"),
}


def rewrite_runs() -> list[dict]:
    single = json.loads((RESULTS / "cip_rewrite_analysis.json").read_text(encoding="utf-8"))
    reasoning = json.loads((RESULTS / "cip_rewrite_analysis_40.json").read_text(encoding="utf-8"))
    runs = []
    for source, names, kind in ((single, SINGLE, "single"), (reasoning, REASONING, "reasoning")):
        for name, label in names.items():
            r = source[name]
            runs.append({"run": name, "label": label, "kind": kind, "molecules": r["molecules"],
                         "token": [100 * v for v in r["token_effect"][:3]], "token_p": r["token_effect"][3],
                         "config": [100 * v for v in r["label_effect"][:3]], "config_p": r["label_effect"][3]})
    return runs


def draw_tokens(ax, runs: list[dict]) -> None:
    from matplotlib.lines import Line2D

    tr._style(ax)
    ax.set_xlim(-55, 55)
    ax.set_ylim(-60, 103)
    ax.set_xticks(range(-50, 51, 25))
    ax.set_yticks(range(-50, 101, 25))
    ax.axhline(0, color=tr.INK_SOFT, linewidth=0.7, zorder=1)
    ax.axvline(0, color=tr.INK_SOFT, linewidth=0.7, zorder=1)
    ax.set_xlabel("Follows the tag: R answers, @ minus @@ (points)", color=tr.INK_SOFT, fontsize=7)
    ax.set_ylabel("Follows the configuration: R answers,\nR minus S centres (points)", color=tr.INK_SOFT,
                  fontsize=7)
    note = dict(fontsize=6.2, color=tr.INK_SOFT)
    ax.text(-53, 99, "reads the configuration", ha="left", va="top", **note)
    ax.text(-53, -57, "inverts it", ha="left", va="bottom", **note)
    ax.text(53, 3, "ties the tag\nto a letter", ha="right", va="bottom", **note)
    ax.text(-53, 3, "ties the tag\nto a letter", ha="left", va="bottom", **note)

    colour = {"single": cc.NO_REASONING, "reasoning": cc.REASONING}
    for run in runs:
        x, xl, xh = run["token"]
        y, yl, yh = run["config"]
        c = colour[run["kind"]]
        ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt="none", ecolor=c,
                    elinewidth=0.6, alpha=0.45, capsize=0, zorder=2)
        ax.plot(x, y, marker="o", markersize=5, linestyle="none", markerfacecolor=c,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        dx, dy, ha, va = PLACED[run["run"]]
        ax.annotate(run["label"], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=6.2, color=tr.INK_SOFT, zorder=4)

    handles = [
        (Line2D([], [], marker="o", color=cc.NO_REASONING, linestyle="none", markersize=5,
                markeredgecolor="white"), "single call, no reasoning (200 molecules)"),
        (Line2D([], [], marker="o", color=cc.REASONING, linestyle="none", markersize=5,
                markeredgecolor="white"), "reasons before answering (40 molecules)"),
    ]
    ax.legend([h for h, _ in handles], [t for _, t in handles], loc="upper right",
              bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=6.2, handletextpad=0.3,
              borderaxespad=0.2, labelcolor=tr.INK_SOFT)


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    runs = rewrite_runs()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(tr.PRINT_WIDTH, 0.62 * tr.PRINT_WIDTH),
                                     gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.1, top=0.95, wspace=0.27)
    fig.canvas.draw()
    cc.draw_on(ax_a, cc.collect(), cc.shortcut_run())
    draw_tokens(ax_b, runs)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        box = ax.get_position()
        fig.text(box.x0 - 0.055, 0.985, letter, fontsize=9, fontweight="bold", color=tr.INK,
                 ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cip_token.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    (OUT / "cip_token.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    for r in runs:
        print(f"{r['label']:26s} n={r['molecules']:3d}  tag {r['token'][0]:+6.1f} [{r['token'][1]:+.1f}, "
              f"{r['token'][2]:+.1f}] p={r['token_p']:.3f}   config {r['config'][0]:+6.1f} "
              f"[{r['config'][1]:+.1f}, {r['config'][2]:+.1f}] p={r['config_p']:.3f}")
    print(f"Written to {OUT}/cip_token.{{pdf,png,json}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
