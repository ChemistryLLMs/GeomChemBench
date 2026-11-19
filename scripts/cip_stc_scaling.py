"""R/S assignment and stereocentre counting against model size and release date.

The main-text figure of the scaling result. The skill aggregate of
scripts/trend_analysis.py rises with both size and date, but most of that rise is
on tasks a model can answer by recognising something in the string. This figure
shows the two stereochemical tasks whose answer has to be derived:

  CIP, R/S questions only   the 3,332 CIP questions whose key is R or S. A model
                            that recognises a stereocentre and then guesses
                            scores 50% here; the questions without a centre,
                            which every model answers almost perfectly, are left
                            out so that they cannot lift the score.
  StC                       stereocentre counting, as in the benchmark.

Columns: the Qwen3.5 dense models against log10(parameters) (MoE models plotted
apart), and the date series against the release year (other open models in
grey). Fits are least squares with t-based 95% CIs, as in trend_analysis.py.

Reads output/trend/trend_results.json (run scripts/trend_analysis.py first) and
the 5,000-question chirality results of every model.

  .venv/bin/python scripts/cip_stc_scaling.py
Writes output/trend/cip_stc_scaling.{pdf,png} and cip_stc_scaling.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import trend_analysis as tr  # noqa: E402

OUT = ROOT / "output" / "trend"
CHIRALITY = ROOT / "Branches/chirality/benchmark"


def rs_keys() -> dict[str, str]:
    """sample_id -> key letter of every CIP question whose key is R (A) or S (B)."""
    artifact = json.loads((CHIRALITY / "benchmark.json").read_text(encoding="utf-8"))
    return {s["sample_id"]: s["raw_output"] for s in artifact
            if s["task"] == "chirality_rs" and s["raw_output"] in ("A", "B")}


def level0_rs(keys: dict[str, str]) -> float:
    """The CIP Level-0 rule (majority label per stereo-tag shape, fitted on all
    5,000 questions) scored on the R/S questions alone."""
    import tier0_baselines as t0
    artifact = json.loads((CHIRALITY / "benchmark.json").read_text(encoding="utf-8"))
    samples = [s for s in artifact if s["task"] == "chirality_rs"]
    from collections import Counter, defaultdict
    by_tag: dict[str, Counter] = defaultdict(Counter)

    def shape(smiles):
        return "none" if "@" not in smiles else ("@@" if "@@" in smiles else "@")

    for s in samples:
        by_tag[shape(s["raw_input"])][s["raw_output"]] += 1
    guess = {tag: counts.most_common(1)[0][0] for tag, counts in by_tag.items()}
    hits = [guess[shape(s["raw_input"])] == s["raw_output"] for s in samples if s["sample_id"] in keys]
    del t0
    return float(np.mean(hits))


def rs_accuracy(name: str, keys: dict[str, str], n_boot: int = 1000, seed: int = 0) -> dict | None:
    path = CHIRALITY / f"results/{name}_5000ppt.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    scores = sorted(((r["sample_id"], float((r.get("score") or {}).get("correct", 0.0)))
                     for r in rows if r["task"] == "chirality_rs" and r["sample_id"] in keys))
    values = np.array([v for _, v in scores])
    if len(values) != len(keys):
        return None
    rng = np.random.default_rng([seed, len(values)])
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return {"value": float(values.mean()), "ci95": tr.percentile_ci(draws), "n": int(len(values))}


def fit(models: list[dict], x, metric) -> dict | None:
    xs = np.array([x(m) for m in models])
    ys = np.array([metric(m) for m in models])
    record = tr.regress(ys, {"slope": xs})
    if record is None:
        return None
    return {"slope": record["coef"]["slope"], "intercept": record["coef"]["intercept"],
            "r2": record["r2"], "dof": record["dof"], "cov": record["cov"], "n": record["n"],
            "models": [m["name_safe"] for m in models]}


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    result = json.loads((OUT / "trend_results.json").read_text(encoding="utf-8"))
    models = [m for m in result["models"] if "chirality_rs" in m["tasks"] and "chirality_count" in m["tasks"]]
    keys = rs_keys()
    for m in models:
        m["rs"] = rs_accuracy(m["name_safe"], keys)
    models = [m for m in models if m["rs"]]
    floors = {"rs": level0_rs(keys), "stc": result["level0"]["chirality_count"]}
    metric = {"rs": lambda m: m["rs"], "stc": lambda m: m["tasks"]["chirality_count"]}
    titles = {"rs": "CIP, questions with a stereocentre", "stc": "StC, stereocentre counting"}

    size_fit = sorted((m for m in models if tr.is_dense_size(m)), key=lambda m: m["size_params_b"])
    size_moe = [m for m in models if tr.is_moe_size(m)]
    date_fit = sorted((m for m in models if tr.is_date(m)), key=lambda m: m["year"])
    date_other = [m for m in models if not tr.is_date(m) and "size" not in m["series"]]

    fits: dict = {}
    fig, axes = plt.subplots(2, 2, figsize=(tr.PRINT_WIDTH, 5.0), sharey="row", sharex="col")
    for row, task in enumerate(("rs", "stc")):
        for col, series in enumerate(("size", "date")):
            ax = axes[row][col]
            tr._style(ax, labelsize=7)
            fitted = size_fit if series == "size" else date_fit
            x = (lambda m: tr.size_x(m)) if series == "size" else (lambda m: m["year"])
            f = fit(fitted, x, lambda m: metric[task](m)["value"])
            fits[f"{task}_{series}"] = f
            lo_x, hi_x = min(x(m) for m in fitted) - 0.1, max(x(m) for m in fitted) + 0.1
            xs = np.linspace(lo_x, hi_x, 50)
            tr._fit_line(ax, f, xs, 10 ** xs if series == "size" else xs, 100, linewidth=1.3)
            for m in fitted:
                e = metric[task](m)
                tr._point(ax, m["size_params_b"] if series == "size" else m["year"],
                          100 * e["value"], [100 * c for c in e["ci95"]], tr.FITTED, markersize=4)
            for m in (size_moe if series == "size" else date_other):
                e = metric[task](m)
                y, ci = 100 * e["value"], [100 * c for c in e["ci95"]]
                if series == "size":
                    ax.plot([m["active_params_b"], m["size_params_b"]], [y, y], color=tr.MOE,
                            linewidth=0.7, linestyle=":", zorder=1)
                    tr._point(ax, m["size_params_b"], y, ci, tr.MOE, marker="D", markersize=4)
                    tr._point(ax, m["active_params_b"], y, ci, tr.MOE, marker="D", hollow=True, markersize=4)
                else:
                    tr._point(ax, m["year"], y, ci, tr.CONTEXT, marker="s" if m["reasoning"] else "o",
                              hollow=m["reasoning"], markersize=4)
            # On the R/S questions the Level-0 rule (a fixed label per tag shape)
            # scores 50.4%, no better than guessing R or S; the label gives its
            # value rather than calling the rule random.
            ax.axhline(100 * floors[task], color=tr.INK_SOFT, linewidth=0.8, linestyle="--")
            text = f"shortcut solution ({100 * floors[task]:.1f}%)" if task == "rs" else "shortcut solution"
            ax.annotate(text, (1, 100 * floors[task]), xycoords=("axes fraction", "data"),
                        xytext=(-2, 1.5), textcoords="offset points", ha="right", va="bottom",
                        fontsize=6, color=tr.INK_SOFT)
            if task == "rs":
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(0, 70)
            if col == 0:
                ax.set_ylabel(f"{titles[task]}\naccuracy (%)", color=tr.INK_SOFT, fontsize=7)
            if f:
                s = f["slope"]
                unit = "per 10× params" if series == "size" else "per year"
                ax.text(0.02 if task == "stc" else 0.98, 0.96,
                        f"{100 * s['estimate']:+.1f} {unit} [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]",
                        transform=ax.transAxes, ha="left" if task == "stc" else "right", va="top",
                        fontsize=6.3, color=tr.FITTED)
            if series == "size":
                tr._size_axis(ax, fontsize=7, ticks=(1, 3, 10, 30, 100))
            else:
                tr._date_axis(ax, fontsize=7)
            if row == 0:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            if row == 0:
                ax.set_title("Qwen3.5, by size" if series == "size" else "Open models, by release date",
                             fontsize=8, color=tr.INK, loc="left")
    handles = tr._legend_handles("aggregate") + [
        (Line2D([], [], color=tr.INK_SOFT, linewidth=0.8, linestyle="--"), "shortcut solution"),
    ]
    fig.legend([h for h, _ in handles], [lab for _, lab in handles], loc="lower center", ncol=4,
               frameon=False, fontsize=6.5, handler_map={tuple: HandlerTuple(ndivide=1)},
               handlelength=2.0, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.8, w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cip_stc_scaling.{ext}", dpi=200, facecolor="white")
    plt.close(fig)

    summary = {
        "level0": floors,
        "fits": {k: (None if v is None else {"slope": v["slope"], "r2": v["r2"], "n": v["n"], "models": v["models"]})
                 for k, v in fits.items()},
        "models": {m["name_safe"]: {"label": m["label"], "rs": m["rs"], "stc": m["tasks"]["chirality_count"]["value"],
                                    "series": m["series"], "reasoning": m["reasoning"]} for m in models},
    }
    (OUT / "cip_stc_scaling.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for k, v in summary["fits"].items():
        if v:
            s = v["slope"]
            print(f"{k:10s} {100 * s['estimate']:+.1f} [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}] "
                  f"p={s['p']:.3f} R2={v['r2']:.2f} n={v['n']}")
    print("Level-0 on R/S questions", round(100 * floors["rs"], 1), "StC", round(100 * floors["stc"], 1))
    for name, m in sorted(summary["models"].items(), key=lambda kv: -kv[1]["rs"]["value"]):
        print(f"{m['label']:22s} R/S {100 * m['rs']['value']:5.1f}  StC {100 * m['stc']:5.1f}")
    print(f"Written to {OUT}/cip_stc_scaling.{{pdf,png,json}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
