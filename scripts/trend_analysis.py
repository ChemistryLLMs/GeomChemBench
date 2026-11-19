#!/usr/bin/env python3
"""Accuracy against model size and against release date, for the trend series.

What each model is -- parameters, release date, series -- comes from
cluster/trend_models.yaml; how it scored comes from its result files, read
through run_sweep.load_summary, so a run counts here only if it passes the
checks the summary table applies (complete coverage, no API errors, the current
benchmark's fingerprints, a summary that agrees with its rows). Nothing is
re-scored: the point estimate per task is the runner's summary figure, and the
per-question scores the bootstrap resamples are the runner's own.

Per task the main metric: accuracy; Jaccard for tautomer set prediction (TSP);
Kendall tau for charge ranking (CR). Per model, the mean over tasks of a skill
score, in two normalisations:

  Level-0  (x - L0) / (1 - L0)        share of the headroom above a rule that
                                      does no chemistry (Branches/tier0_baselines.py),
                                      measured on the same questions as the runs
                                      (the first N per task under --limit N)
  chance   (x - c) / (1 - c)          share of the headroom above guessing

Enantiomer generation (EG) and stereo-relationship classification (SRel) are
left out of both: string rules on the stereo tokens solve them (Level-0 100%
and 95.6%), so they have little headroom to share.

Fits, each in both normalisations:
  size   Qwen3.5 dense models against log10(parameters); the MoE models are
         plotted apart, at their total and their active parameter count
  date   the date series against the decimal release year
  joint  score ~ log10(params) + year over every non-reasoning model of either
         series, to tell size from date (total parameters; a variant uses
         active ones for MoE). Context points (series: [] in the registry --
         Qwen3-235B in FP8, gpt-oss) are plotted, never fitted.
Parameters on the size axis are the language model's: for the multimodal
Qwen3.5/3.6/3.8 checkpoints the registry's text_params_b, without the vision
tower; params_b, the total, is reported beside it.
with an OLS slope and its t-based 95% CI, R^2, Spearman rho with its p-value
(exact, over every ordering, for up to EXACT_SPEARMAN_N models),
and a second slope CI from a bootstrap over models. Per-model error bars come
from a bootstrap over questions, resampled within each task and paired across
models (the same resampled questions for every model).

Works with whatever has finished: a model without complete results is skipped
with a warning, and a fit with too few models is reported as skipped.

Usage:
  .venv/bin/python scripts/trend_analysis.py                  # full runs, 5000 per task
  .venv/bin/python scripts/trend_analysis.py --boot 200       # faster bootstrap
  .venv/bin/python scripts/trend_analysis.py --limit 100 --out output/trend_100ppt

Writes to output/trend/: trend_models.csv and trend_results.json (per-model
table, fits), trend_aggregate / trend_per_task_size / trend_per_task_date as
PDF and PNG, and trend_models.tex / trend_fits.tex / trend_per_task_fits.tex
(LaTeX table snippets).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "Branches"))
sys.path.insert(0, str(ROOT / "cluster"))
import run_sweep as sweep  # noqa: E402
import trend_config  # noqa: E402

# task -> (abbreviation in the paper, summary field the runner reports).
TASKS = {
    "tautomer_detection": ("TPR", "accuracy"),
    "tautomer_multi_detection": ("TS", "accuracy"),
    "tautomer_enumeration": ("TSP", "avg_jaccard"),
    "chirality_enantiomer": ("SRel", "accuracy"),
    "chirality_rs": ("CIP", "accuracy"),
    "chirality_convert": ("EG", "accuracy"),
    "chirality_count": ("StC", "accuracy"),
    "charge_sign": ("ACS", "accuracy"),
    "charge_comparison": ("MNA", "accuracy"),
    "charge_ranking": ("CR", "mean_kendall_tau"),
    "charge_acidic": ("AP", "accuracy"),
}
# Solved, or nearly, by a string operation on the stereo tokens: swapping '@'
# and '@@' gives the enantiomer (EG, Level-0 100%), and flipping the tags of one
# canonical string and comparing it with the other gives the pair relation
# (SRel, Level-0 95.6%). Skill above a floor that high says little.
EXCLUDED = {"chirality_convert", "chirality_enantiomer"}
AGGREGATE_TASKS = [task for task in TASKS if task not in EXCLUDED]
# Uniform guessing over the options each prompt offers (Table 1's chance row).
# TSP and StC ask for an open answer -- a set of SMILES, a count -- with nothing
# to pick from, so chance is taken as 0 there and the score enters unchanged.
CHANCE = {
    "tautomer_detection": 1 / 2,
    "tautomer_multi_detection": 1 / 4,
    "tautomer_enumeration": 0.0,
    "chirality_enantiomer": 1 / 3,
    "chirality_rs": 1 / 3,
    "chirality_count": 0.0,
    "charge_sign": 1 / 2,
    "charge_comparison": 1 / 4,
    "charge_ranking": 0.0,
    "charge_acidic": 1 / 4,
}
OPEN_ANSWER = {"tautomer_enumeration", "chirality_count"}  # no chance line drawn
NORMALISATIONS = ("level0", "chance")
NORM_LABEL = {"level0": "shortcut", "chance": "chance"}
NORM_PHRASE = {"level0": "the shortcut solution", "chance": "chance"}


def score_key(task: str) -> str:
    """The per-question score field the runner's summary figure averages."""
    return sweep._SUMMARY_MEANS[TASKS[task][1]]


def decimal_year(iso: str) -> float:
    day = dt.date.fromisoformat(iso)
    length = 366 if day.year % 4 == 0 and (day.year % 100 or day.year % 400 == 0) else 365
    return day.year + (day.timetuple().tm_yday - 1) / length


def skill(value, floor: float):
    """Share of the headroom above ``floor`` a score reaches (1 = perfect)."""
    return (value - floor) / (1.0 - floor)


def aggregate(task_values: dict, floors: dict[str, float]):
    """Mean skill over the aggregate tasks; works on scalars and bootstrap arrays."""
    return sum(skill(task_values[task], floors[task]) for task in AGGREGATE_TASKS) / len(
        AGGREGATE_TASKS
    )


def level0_floors(limit: int) -> dict[str, float]:
    """Level-0 per task, measured by the rules in tier0_baselines, not retyped.

    On the questions the runs answered: the first ``limit`` of each task, as
    the runners select them. At 5000 per task that is the whole artifact and
    the figures are tier0_baselines' own; a 100-per-task analysis compared
    against the whole-artifact floor would mix two samples.
    """
    import tier0_baselines
    from benchmark_runner import select_samples

    floors: dict[str, float] = {}
    for path in tier0_baselines.BENCHMARKS.values():
        samples = select_samples(json.loads(Path(path).read_text(encoding="utf-8")), None, limit, None)
        by_task: dict[str, list[dict]] = {}
        for sample in samples:
            by_task.setdefault(sample["task"], []).append(sample)
        for task, items in by_task.items():
            if task in tier0_baselines.RULES:
                floors[task] = float(tier0_baselines.RULES[task](items)[0])
    missing = [task for task in AGGREGATE_TASKS if task not in floors]
    if missing:
        raise SystemExit(f"Level-0 could not be measured for {', '.join(missing)}")
    return floors


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def regress(y: np.ndarray, columns: dict[str, np.ndarray]) -> dict | None:
    """OLS of y on an intercept and ``columns``, with t-based 95% CIs.

    None when the design cannot be fitted with at least one residual degree of
    freedom -- two points fix a line exactly and leave no uncertainty to report.
    """
    y = np.asarray(y, dtype=float)
    names = ["intercept", *columns]
    X = np.column_stack([np.ones(len(y)), *(np.asarray(c, dtype=float) for c in columns.values())])
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t95 = stats.t.ppf(0.975, dof)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    coef = {}
    for name, b, s in zip(names, beta, se):
        p = float(2 * stats.t.sf(abs(b / s), dof)) if s > 0 else 0.0
        coef[name] = {"estimate": float(b), "se": float(s),
                      "ci95": [float(b - t95 * s), float(b + t95 * s)], "p": p}
    return {
        "n": n,
        "dof": dof,
        "r2": 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan"),
        "coef": coef,
        "cov": cov.tolist(),
    }


# Up to this many models the p of Spearman's rho is counted over every ordering
# of one variable (8! = 40,320); the t approximation scipy uses fails for a
# handful of models -- rho = 1 among five gives p ~ 1e-24, where the exact
# two-sided p is 2/120.
EXACT_SPEARMAN_N = 8


def spearman(x, y) -> dict | None:
    if len(x) < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant input: rho is nan, said so below
        rho, p = stats.spearmanr(x, y)
    if len(x) <= EXACT_SPEARMAN_N and math.isfinite(rho):
        rx = stats.rankdata(x) - (len(x) + 1) / 2
        orders = np.array(list(itertools.permutations(stats.rankdata(y) - (len(x) + 1) / 2)))
        null = orders @ rx / np.sqrt((rx @ rx) * (orders[0] @ orders[0]))
        p = float(np.mean(np.abs(null) >= abs(rho) - 1e-9))
    return {"rho": float(rho), "p": float(p)}


def model_bootstrap(y, columns: dict[str, np.ndarray], n_boot: int, seed: int) -> dict:
    """Percentile 95% CIs of every coefficient, resampling models with replacement.

    Resamples whose design is degenerate -- every draw at one x -- are dropped,
    and how many survived is reported, because with a handful of models that
    count is part of what the interval means.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    cols = {name: np.asarray(c, dtype=float) for name, c in columns.items()}
    X = np.column_stack([np.ones(len(y)), *cols.values()])
    draws = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y), len(y))
        Xb = X[index]
        if np.linalg.matrix_rank(Xb) < X.shape[1]:
            continue
        draws.append(np.linalg.lstsq(Xb, y[index], rcond=None)[0][1:])
    if not draws:
        return {"n_valid": 0}
    draws = np.array(draws)
    out = {"n_valid": len(draws)}
    for j, name in enumerate(cols):
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        out[name] = [float(lo), float(hi)]
    return out


def vendor_bootstrap(models: list[dict], xs: np.ndarray, ys: np.ndarray, n_boot: int,
                     seed: int) -> dict:
    """Percentile 95% CI of the slope, resampling developers rather than models.

    Half of the date series comes from one developer, and models of one
    developer share data and recipes, so they are not independent draws: the
    model bootstrap treats them as if they were. Here each draw takes the
    developers with replacement and every model of a drawn developer with it.
    """
    rng = np.random.default_rng(seed)
    vendors = sorted({m["vendor"] for m in models})
    members = {v: [i for i, m in enumerate(models) if m["vendor"] == v] for v in vendors}
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    draws = []
    for _ in range(n_boot):
        index = [i for v in rng.choice(vendors, len(vendors)) for i in members[v]]
        if len(set(xs[index])) < 2:
            continue
        draws.append(np.polyfit(xs[index], ys[index], 1)[0])
    if not draws:
        return {"n_vendors": len(vendors), "n_valid": 0}
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"n_vendors": len(vendors), "n_valid": len(draws), "slope": [float(lo), float(hi)]}


def question_bootstrap(values: np.ndarray, task: str, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap means of one task's per-question scores.

    The generator is seeded by task and question count, not by model, so every
    model is resampled on the same questions: differences between models then
    carry no resampling noise of their own.
    """
    rng = np.random.default_rng([seed, list(TASKS).index(task), len(values)])
    index = rng.integers(0, len(values), size=(n_boot, len(values)))
    return values[index].mean(axis=1)


def percentile_ci(draws: np.ndarray) -> list[float]:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def load_task_data(name: str, limit: int) -> tuple[dict, list[str]]:
    """Per task: the validated summary figure and the per-question scores.

    Returns ``(tasks, missing)``: a sub-benchmark whose file is absent or fails
    run_sweep's checks contributes no task and is named in ``missing``.
    """
    tasks: dict[str, dict] = {}
    missing: list[str] = []
    for bench, bench_dir in sweep.BENCHMARKS.items():
        path = bench_dir / f"results/{name}_{limit}ppt.json"
        summary = sweep.load_summary(bench, name, limit) if path.exists() else {}
        if not summary:
            missing.append(bench)
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["results"]
        for task, (_, field) in TASKS.items():
            if sweep.bench_of(task) != bench or task not in summary:
                continue
            key = score_key(task)
            # Ordered by question, so index i is the same question for every
            # model and the paired bootstrap pairs what it claims to.
            scored = sorted(
                (row for row in rows if row["task"] == task and key in (row.get("score") or {})),
                key=lambda row: row["sample_id"],
            )
            tasks[task] = {
                "value": float(summary[task][field]),
                "values": np.array([float(row["score"][key]) for row in scored]),
            }
    return tasks, missing


def summarise_model(entry: dict, tasks: dict, level0: dict, n_boot: int, seed: int) -> dict:
    """Point estimates and question-bootstrap CIs for one model."""
    record = {
        key: entry[key]
        for key in ("name_safe", "label", "vendor", "hf_id", "series", "params_b",
                    "text_params_b", "active_params_b", "release_date", "reasoning")
    }
    # The size axis: the language model's parameters, without a vision tower.
    record["size_params_b"] = entry["text_params_b"] or entry["params_b"]
    record["year"] = decimal_year(entry["release_date"])
    record["tasks"] = {}
    boot: dict[str, np.ndarray] = {}
    for task, data in tasks.items():
        boot[task] = question_bootstrap(data["values"], task, n_boot, seed)
        record["tasks"][task] = {
            "label": TASKS[task][0],
            "value": data["value"],
            "ci95": percentile_ci(boot[task]),
            "n": len(data["values"]),
        }
    record["complete"] = all(task in tasks for task in AGGREGATE_TASKS)
    record["aggregate"] = {}
    record["_boot"] = {}
    if record["complete"]:
        points = {task: tasks[task]["value"] for task in AGGREGATE_TASKS}
        for norm, floors in (("level0", level0), ("chance", CHANCE)):
            draws = aggregate(boot, floors)
            record["aggregate"][norm] = {
                "value": float(aggregate(points, floors)),
                "ci95": percentile_ci(draws),
            }
            record["_boot"][norm] = draws
    return record


def _fit_record(models: list[dict], xs: np.ndarray, ys: np.ndarray, n_boot: int, seed: int,
                **meta) -> dict:
    fit = regress(ys, {"slope": xs})
    record = {**meta, "models": [m["name_safe"] for m in models], "n": len(models)}
    if fit is None:
        return {**record, "skipped": f"needs at least 3 models with distinct x, has {len(models)}"}
    record.update(
        slope=fit["coef"]["slope"],
        intercept=fit["coef"]["intercept"],
        r2=fit["r2"],
        dof=fit["dof"],
        cov=fit["cov"],
        slope_ci95_model_bootstrap=model_bootstrap(ys, {"slope": xs}, n_boot, seed).get("slope"),
        spearman=spearman(xs, ys),
    )
    return record


def size_x(model: dict, which: str = "total") -> float:
    active = which == "active" and model["active_params_b"]
    return math.log10(model["active_params_b"] if active else model["size_params_b"])


def is_dense_size(model: dict) -> bool:
    return "size" in model["series"] and not model["active_params_b"] and not model["reasoning"]


def is_moe_size(model: dict) -> bool:
    return "size" in model["series"] and bool(model["active_params_b"])


def is_date(model: dict) -> bool:
    return "date" in model["series"] and not model["reasoning"]


def fit_all(models: list[dict], n_boot: int, seed: int) -> dict:
    """Every fit, in both normalisations, over the models with an aggregate."""
    scored = [m for m in models if m["complete"]]
    fits: dict = {"size": {}, "date": {}, "date_by_vendor": {}, "moe_vs_dense": {}, "joint": {},
                  "joint_active": {}, "per_task": {"size": {}, "date": {}}}
    dense = sorted((m for m in scored if is_dense_size(m)), key=lambda m: m["size_params_b"])
    dated = sorted((m for m in scored if is_date(m)), key=lambda m: m["year"])
    # Members of a series only: a context point is plotted, not fitted, and a
    # model of the fine-tune pairs only (scripts/ft_analysis.py) is neither.
    plain = [m for m in scored if set(m["series"]) & trend_config.TREND_SERIES and not m["reasoning"]]

    for norm in NORMALISATIONS:
        def y_of(group):
            return np.array([m["aggregate"][norm]["value"] for m in group])

        fits["size"][norm] = _fit_record(
            dense, np.array([size_x(m) for m in dense]), y_of(dense), n_boot, seed,
            x="log10(params_b)", normalisation=norm,
        )
        fits["date"][norm] = _fit_record(
            dated, np.array([m["year"] for m in dated]), y_of(dated), n_boot, seed,
            x="decimal release year", normalisation=norm,
        )
        if "slope" in fits["date"][norm]:
            fits["date"][norm]["slope_ci95_vendor_bootstrap"] = vendor_bootstrap(
                dated, np.array([m["year"] for m in dated]), y_of(dated), n_boot, seed
            ).get("slope")
        # Seven of the fourteen are Qwen: is the trend one developer's?
        fits["date_by_vendor"][norm] = {}
        for part, keep in (("qwen", lambda m: m["vendor"] == "Qwen"),
                           ("other", lambda m: m["vendor"] != "Qwen")):
            group = [m for m in dated if keep(m)]
            fits["date_by_vendor"][norm][part] = _fit_record(
                group, np.array([m["year"] for m in group]), y_of(group), n_boot, seed,
                x="decimal release year", normalisation=norm, vendors=part,
            )

        # Does an MoE model score like a dense model of its total size, or of
        # its active size? The dense fit, read at both.
        size_fit = fits["size"][norm]
        rows = []
        for m in (m for m in scored if is_moe_size(m)):
            row = {"name_safe": m["name_safe"], "value": m["aggregate"][norm]["value"]}
            if "slope" in size_fit:
                a, b = size_fit["intercept"]["estimate"], size_fit["slope"]["estimate"]
                row["dense_fit_at_total"] = a + b * size_x(m, "total")
                row["dense_fit_at_active"] = a + b * size_x(m, "active")
            rows.append(row)
        fits["moe_vs_dense"][norm] = rows

        for key, which in (("joint", "total"), ("joint_active", "active")):
            y = y_of(plain)
            columns = {
                "log10_params": np.array([size_x(m, which) for m in plain]),
                "year": np.array([m["year"] for m in plain]),
            }
            fit = regress(y, columns)
            record = {"normalisation": norm, "params": which,
                      "models": [m["name_safe"] for m in plain], "n": len(plain)}
            if fit is None:
                record["skipped"] = f"needs at least 4 models spread in size and date, has {len(plain)}"
            else:
                record.update(coef=fit["coef"], r2=fit["r2"], dof=fit["dof"],
                              model_bootstrap=model_bootstrap(y, columns, n_boot, seed))
            fits[key][norm] = record

    # Per task, on the raw metric: which tasks move with size or date at all.
    for series, group, x_of in (("size", dense, size_x), ("date", dated, lambda m: m["year"])):
        for task in TASKS:
            have = [m for m in group if task in m["tasks"]]
            fits["per_task"][series][task] = _fit_record(
                have, np.array([x_of(m) for m in have]),
                np.array([m["tasks"][task]["value"] for m in have]), n_boot, seed,
                x="log10(params_b)" if series == "size" else "decimal release year",
                metric=TASKS[task][1],
            )
    return fits


def analyse(entries: dict[str, dict], task_data: dict[str, dict], level0: dict,
            n_boot: int = 1000, seed: int = 0) -> dict:
    """The whole analysis on data already loaded; ``task_data`` maps name -> tasks."""
    models = [summarise_model(entries[name], tasks, level0, n_boot, seed)
              for name, tasks in task_data.items() if tasks]
    return {
        "n_boot": n_boot,
        "seed": seed,
        "excluded_tasks": sorted(EXCLUDED),
        "level0": {task: level0[task] for task in TASKS if task in level0},
        "chance": CHANCE,
        "models": models,
        "fits": fit_all(models, n_boot, seed),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def _plain(obj):
    """JSON-ready copy: bootstrap arrays dropped, NaN written as null."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return _plain(obj.item())
    return obj


def write_table(result: dict, out_dir: Path) -> None:
    fields = ["name_safe", "label", "vendor", "hf_id", "series", "params_b", "text_params_b",
              "size_params_b", "active_params_b", "release_date", "year", "reasoning"]
    header = fields + [f"{TASKS[t][0]}{s}" for t in TASKS for s in ("", "_lo", "_hi")]
    header += [f"skill_{n}{s}" for n in NORMALISATIONS for s in ("", "_lo", "_hi")]
    with open(out_dir / "trend_models.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for m in result["models"]:
            row = [";".join(m[f]) if f == "series" else m[f] for f in fields]
            row[fields.index("year")] = round(m["year"], 4)
            for task in TASKS:
                t = m["tasks"].get(task)
                row += [round(v, 6) for v in (t["value"], *t["ci95"])] if t else ["", "", ""]
            for norm in NORMALISATIONS:
                a = m["aggregate"].get(norm)
                row += [round(v, 6) for v in (a["value"], *a["ci95"])] if a else ["", "", ""]
            writer.writerow(row)
    (out_dir / "trend_results.json").write_text(
        json.dumps(_plain(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _tex(text: str) -> str:
    for char in "&%#_":
        text = text.replace(char, "\\" + char)
    return text


def _minus(snippet: str) -> str:
    """A typeset minus for every negative number of a table snippet, not a hyphen."""
    return "\n".join(line if line.startswith("%") else re.sub(r"(?<![\w$])-(?=\d)", "$-$", line)
                     for line in snippet.split("\n"))


def _pct_ci(entry: dict | None) -> str:
    if not entry:
        return "---"
    lo, hi = entry["ci95"]
    return f"{100 * entry['value']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def latex_tables(result: dict) -> tuple[str, str]:
    """Two booktabs snippets: the models, and the fits."""
    lines = [
        "% Generated by scripts/trend_analysis.py; do not edit by hand.",
        "% Skill: mean over nine tasks (EG and SRel excluded) of the share of the headroom",
        "% above the shortcut solution or above chance, in %, with a 95% question-bootstrap CI.",
        "% Parameters in billions as on the size axis: the language model's, without the",
        "% vision tower of the multimodal Qwen models; (active) for MoE. $^\\ddagger$ reasons.",
        "\\begin{tabular}{llrlll}",
        "\\toprule",
        "Model & Series & Params (B) & Released & Skill vs shortcut (\\%) & Skill vs chance (\\%) \\\\",
        "\\midrule",
    ]
    order = sorted(result["models"], key=lambda m: ("size" not in m["series"], m["year"], m["size_params_b"]))
    for m in order:
        params = f"{m['size_params_b']:.1f}"
        if m["active_params_b"]:
            params += f" ({m['active_params_b']:.1f})"
        name = _tex(m["label"]) + ("$^\\ddagger$" if m["reasoning"] else "")
        series = ", ".join(x for x in m["series"] if x in trend_config.TREND_SERIES) or "context"
        lines.append(
            f"{name} & {series} & {params} & {m['release_date']} & "
            f"{_pct_ci(m['aggregate'].get('level0'))} & {_pct_ci(m['aggregate'].get('chance'))} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]

    fits = result["fits"]
    rows = [
        "% Generated by scripts/trend_analysis.py; do not edit by hand.",
        "% Slopes in percentage points of headroom per tenfold parameters (size) or per",
        "% year (date); t-based 95% CI, then the CIs of a bootstrap over models and of one",
        "% over developers (date fit only).",
        "\\begin{tabular}{llrlllrl}",
        "\\toprule",
        "Fit & Normalisation & $n$ & Slope [95\\% CI] & Model bootstrap & Developer bootstrap & $R^2$ & Spearman $\\rho$ ($p$) \\\\",
        "\\midrule",
    ]
    def interval(ci):
        return f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "---"

    fit_rows = [("size (per $10\\times$ params)", fits["size"]), ("date (per year)", fits["date"])]
    fit_rows += [(f"date, {label} (per year)", {norm: fits["date_by_vendor"][norm][part]
                                                 for norm in NORMALISATIONS})
                 for part, label in (("qwen", "Qwen only"), ("other", "other developers"))
                 if fits.get("date_by_vendor")]
    for label, by_norm in fit_rows:
        for norm in NORMALISATIONS:
            f = by_norm[norm]
            if "slope" not in f:
                rows.append(f"{label} & {NORM_LABEL[norm]} & {f['n']} & \\multicolumn{{5}}{{l}}{{too few models}} \\\\")
                continue
            s, rho = f["slope"], f["spearman"]
            rho_text = f"{rho['rho']:+.2f} ({rho['p']:.2g})" if rho and math.isfinite(rho["rho"]) else "---"
            rows.append(
                f"{label} & {NORM_LABEL[norm]} & {f['n']} & "
                f"{100 * s['estimate']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}] & "
                f"{interval(f['slope_ci95_model_bootstrap'])} & "
                f"{interval(f.get('slope_ci95_vendor_bootstrap'))} & {f['r2']:.2f} & {rho_text} \\\\"
            )
    for norm in NORMALISATIONS:
        f = fits["joint"][norm]
        if "coef" not in f:
            rows.append(f"joint & {NORM_LABEL[norm]} & {f['n']} & \\multicolumn{{5}}{{l}}{{too few models}} \\\\")
            continue
        for term, label in (("log10_params", "joint: per $10\\times$ params"), ("year", "joint: per year")):
            c = f["coef"][term]
            boot = f["model_bootstrap"].get(term)
            boot_text = f"[{100 * boot[0]:+.1f}, {100 * boot[1]:+.1f}]" if boot else "---"
            rows.append(
                f"{label} & {NORM_LABEL[norm]} & {f['n']} & "
                f"{100 * c['estimate']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] & "
                f"{boot_text} & --- & {f['r2']:.2f} & --- \\\\"
            )
    rows += ["\\bottomrule", "\\end{tabular}", ""]
    return _minus("\n".join(lines)), _minus("\n".join(rows))


def latex_per_task(result: dict) -> str:
    """Booktabs snippet: per task, the size and the date slope on the raw metric."""
    rows = [
        "% Generated by scripts/trend_analysis.py; do not edit by hand.",
        "% Slopes of the raw metric (accuracy in points; Jaccard and Kendall tau times 100)",
        "% per tenfold parameters (size) or per year (date), with t-based 95% CIs.",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Task & Metric & Size: slope [95\\% CI] & $R^2$ & Date: slope [95\\% CI] & $R^2$ \\\\",
        "\\midrule",
    ]
    metric = {"accuracy": "acc", "avg_jaccard": "Jaccard", "mean_kendall_tau": "$\\tau$"}
    for task, (abbrev, field) in TASKS.items():
        cells = []
        for series in ("size", "date"):
            f = result["fits"]["per_task"][series].get(task, {})
            if "slope" not in f:
                cells += ["---", "---"]
                continue
            s = f["slope"]
            cells += [f"{100 * s['estimate']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]",
                      f"{f['r2']:.2f}"]
        name = f"\\t{abbrev}{{}}" + ("$^*$" if task in EXCLUDED else "")
        rows.append(f"{name} & {metric[field]} & {' & '.join(cells)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}", ""]
    return _minus("\n".join(rows))


# Figures, laid out at their printed width (the text width of the Scientific
# Reports template), so every font size below is the printed one. One hue for
# the fitted series, the same in every trend figure and in Fig. 5 of the paper
# (scripts/ft_tool_figures.py); gray for every model that is not fitted, its
# marker saying why: a circle for a model outside the series, a hollow square
# for one that reasons, diamonds for the Qwen3.5 mixture-of-experts models at
# their total (filled) and active (hollow) parameter counts. Identity never
# rests on colour alone: markers differ and every model is labelled by name.
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FITTED, CONTEXT = "#2a78d6", "#8a8985"
MOE = CONTEXT
PRINT_WIDTH = 17.59 / 2.54  # inches
# The range a metric can take: axes, and the bands drawn on them, stop there.
LIMITS = {"accuracy": (0.0, 100.0), "avg_jaccard": (0.0, 1.0), "mean_kendall_tau": (-1.0, 1.0)}
SKILL_LIMITS = (-100.0, 100.0)


def _style(ax, labelsize=7):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=labelsize, length=2.5, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _size_axis(ax, fontsize=7.5, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100, 200)):
    import matplotlib.ticker as mticker

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.FixedLocator(list(ticks)))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.5, 200)
    ax.set_xlabel("Parameters (billions, log scale)", color=INK_SOFT, fontsize=fontsize)


def _date_axis(ax, label="Release date", fontsize=7.5):
    import matplotlib.ticker as mticker

    ax.set_xlim(2023.5, 2027.0)
    ax.xaxis.set_major_locator(mticker.FixedLocator([2024, 2025, 2026, 2027]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xlabel(label, color=INK_SOFT, fontsize=fontsize)


def _fit_curve(fit, xs_fit):
    """Centre and half-width of the 95% band of a least-squares line, or None."""
    if not fit or "slope" not in fit:
        return None
    a, b = fit["intercept"]["estimate"], fit["slope"]["estimate"]
    cov = np.array(fit["cov"])
    design = np.column_stack([np.ones_like(xs_fit), xs_fit])
    half = stats.t.ppf(0.975, fit["dof"]) * np.sqrt(np.einsum("ij,jk,ik->i", design, cov, design))
    return a + b * xs_fit, half


def _fit_line(ax, fit, xs_fit, xs_plot, scale, colour=FITTED, linewidth=1.5):
    """Fitted line with its 95% confidence band; returns the plotted centre values."""
    curve = _fit_curve(fit, xs_fit)
    if curve is None:
        return []
    centre, half = curve
    ax.fill_between(xs_plot, scale * (centre - half), scale * (centre + half),
                    color=colour, alpha=0.13, linewidth=0)
    ax.plot(xs_plot, scale * centre, color=colour, linewidth=linewidth)
    return list(scale * centre)


def _point(ax, x, y, ci, color, hollow=False, marker="o", label=None, pending=None, markersize=5):
    ax.errorbar(x, y, yerr=[[y - ci[0]], [ci[1] - y]], fmt="none", ecolor=color,
                elinewidth=0.8, capsize=0, alpha=0.8, zorder=2)
    ax.plot(x, y, marker=marker, markersize=markersize, linestyle="none", zorder=3,
            markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white",
            markeredgewidth=1.0 if hollow else 0.7)
    if pending is not None:
        pending.append((x, y, label))


def _set_ylim(ax, values, limits, pad=0.08):
    """Fit the y axis to what is plotted, never past the range the metric can take."""
    values = [v for v in values if v is not None and math.isfinite(v)]
    lo, hi = min(values), max(values)
    span = (hi - lo) or abs(hi) or 1.0
    ax.set_ylim(max(lo - pad * span, limits[0]), min(hi + pad * span, limits[1]))


# Where a label may sit around its point, in order of preference.
LABEL_SPOTS = [
    (5, 3, "left", "bottom"), (5, -3, "left", "top"), (-5, 3, "right", "bottom"),
    (-5, -3, "right", "top"), (0, 7, "center", "bottom"), (0, -7, "center", "top"),
    (9, 0, "left", "center"), (-9, 0, "right", "center"),
]
# Tried only when every spot above is taken; a thin line then ties the label to its point.
FAR_SPOTS = [
    (0, 16, "center", "bottom"), (0, -16, "center", "top"), (16, 11, "left", "bottom"),
    (16, -11, "left", "top"), (-16, 11, "right", "bottom"), (-16, -11, "right", "top"),
    (22, 0, "left", "center"), (-22, 0, "right", "center"),
]


def _place_labels(ax, points, lines=(), fontsize=6.5) -> None:
    """Name every point, each label in the first spot that covers no marker and
    no other label and lies clearly nearer its own point than any other (or,
    failing that, the spot that does worst least). A farther spot, tied to its
    point by a thin line, is used when every near one is largely covered.

    Run after the layout is final: the test is done in display coordinates.
    ``points`` holds (x, y, label); a None label marks a point to keep clear.
    ``lines`` holds segments (x0, y0, x1, y1), such as arrows, that labels keep
    a little off.
    """
    import matplotlib.patheffects as patheffects
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    radius = 4 * ax.figure.dpi / 72
    centres = [ax.transData.transform((x, y)) for x, y, _ in points]
    taken = [Bbox.from_extents(cx - radius, cy - radius, cx + radius, cy + radius) for cx, cy in centres]
    # A segment is kept clear as a row of small boxes, about one per clearance.
    clearance = 2 * ax.figure.dpi / 72
    along = []
    for x0, y0, x1, y1 in lines:
        (ax0, ay0), (ax1, ay1) = ax.transData.transform([(x0, y0), (x1, y1)])
        for t in np.linspace(0, 1, max(2, int(math.hypot(ax1 - ax0, ay1 - ay0) / clearance) + 1)):
            px, py = ax0 + t * (ax1 - ax0), ay0 + t * (ay1 - ay0)
            along.append(Bbox.from_extents(px - clearance, py - clearance, px + clearance, py + clearance))
    frame = ax.get_window_extent(renderer)

    def cost(box):
        overlap = sum(
            max(0, min(box.x1, b.x1) - max(box.x0, b.x0)) * max(0, min(box.y1, b.y1) - max(box.y0, b.y0))
            for b in taken + along
        )
        outside = box.width * box.height - (
            max(0, min(box.x1, frame.x1) - max(box.x0, frame.x0))
            * max(0, min(box.y1, frame.y1) - max(box.y0, frame.y0))
        )
        return overlap + outside

    named = [c for (_, _, label), c in zip(points, centres) if label]

    def gap(box, c):
        return math.hypot(max(box.x0 - c[0], 0, c[0] - box.x1), max(box.y0 - c[1], 0, c[1] - box.y1))

    def leader_crosses(box, c):
        """Whether a line from point c to box would pass over another marker or label."""
        end = (min(max(c[0], box.x0), box.x1), min(max(c[1], box.y0), box.y1))
        for t in np.linspace(0.1, 0.9, 9):
            px, py = c[0] + t * (end[0] - c[0]), c[1] + t * (end[1] - c[1])
            if any(b.x0 <= px <= b.x1 and b.y0 <= py <= b.y1
                   and not (b.x0 <= c[0] <= b.x1 and b.y0 <= c[1] <= b.y1) for b in taken):
                return True
        return False

    def put(label, x, y, spot, leader=None):
        dx, dy, ha, va = spot
        return ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                           ha=ha, va=va, fontsize=fontsize, color=INK_SOFT, zorder=4, arrowprops=leader,
                           path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])

    for (x, y, label), own in sorted(zip(points, centres), key=lambda item: item[1][0]):
        if not label:
            continue
        best, best_cost, best_spot = None, None, None
        for spot in LABEL_SPOTS + FAR_SPOTS:
            text = put(label, x, y, spot)
            box = text.get_window_extent(renderer)
            # A far spot must beat a near one by a twentieth of the label's
            # area, and by a tenth more if its leader runs over a marker or
            # label. A near label that another point comes about as close to
            # costs up to a tenth, the more the nearer that point.
            area = box.width * box.height
            spot_cost = cost(box)
            if spot in FAR_SPOTS:
                spot_cost += 0.05 * area + (0.1 * area if leader_crosses(box, own) else 0)
            else:
                rival = min((gap(box, c) for c in named if c is not own), default=math.inf)
                spot_cost += 0.1 * area * max(0.0, 1 - rival / (1.2 * gap(box, own)))
            if best_cost is None or spot_cost < best_cost:
                if best is not None:
                    best.remove()
                best, best_cost, best_spot = text, spot_cost, spot
            else:
                text.remove()
            if spot_cost == 0:
                break
        taken.append(best.get_window_extent(renderer))
        if best_spot in FAR_SPOTS:
            # The leader is drawn only now: an annotation's extent would include it.
            best.remove()
            put(label, x, y, best_spot, dict(arrowstyle="-", color=INK_SOFT, linewidth=0.5,
                                             shrinkA=1, shrinkB=4))


def _fit_note(ax, fit, unit, title):
    """Panel title, with the fit summarised on the two lines beneath it."""
    if not fit or "slope" not in fit:
        n = fit["n"] if fit else 0
        text = f"no fit: {n} model{'s' if n != 1 else ''} so far"
    else:
        s = fit["slope"]
        text = (f"{100 * s['estimate']:+.1f} pp {unit}, 95% CI "
                f"[{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]\n"
                f"R² {fit['r2']:.2f}, n = {fit['n']}")
        rho = fit.get("spearman")
        if rho and math.isfinite(rho["rho"]):
            text += f"; Spearman ρ {rho['rho']:+.2f} (p {rho['p']:.2g})"
    ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=22)
    ax.text(0, 1.015, text, transform=ax.transAxes, va="bottom", ha="left", fontsize=6.5,
            color=INK_SOFT, linespacing=1.25)


def _zero_line(ax):
    """The floor itself, where the data come near it; never forced into view."""
    low, high = ax.get_ylim()
    if low <= 0 <= high:
        ax.axhline(0, color=INK_SOFT, linewidth=0.7, zorder=1)


def _legend_handles(kind: str) -> list:
    """Legend entries, each with its own swatch: 'size', 'date' or 'aggregate' (both)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fit = (Patch(color=FITTED, alpha=0.13, linewidth=0), Line2D([], [], color=FITTED, linewidth=1.5))
    dot = dict(linestyle="none", markersize=5)
    handles = [(fit, "least-squares fit, 95% CI"),
               (Line2D([], [], marker="o", color=FITTED, markeredgecolor="white", **dot), "in the fit")]
    if kind in ("size", "aggregate"):
        handles += [(Line2D([], [], marker="D", color=MOE, markeredgecolor="white", **dot),
                     "Qwen3.5 MoE, total params"),
                    (Line2D([], [], marker="D", color=MOE, markerfacecolor="white", **dot),
                     "Qwen3.5 MoE, active params")]
    if kind in ("date", "aggregate"):
        handles += [(Line2D([], [], marker="o", color=CONTEXT, markeredgecolor="white", **dot),
                     "not fitted"),
                    (Line2D([], [], marker="s", color=CONTEXT, markerfacecolor="white", **dot),
                     "reasons, not fitted")]
    return handles


def plot_aggregate(result: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple

    models = [m for m in result["models"] if m["complete"]]
    fig, axes = plt.subplots(2, 2, figsize=(PRINT_WIDTH, 7.4), sharey="row")
    pending: dict = {}
    for row, norm in enumerate(NORMALISATIONS):
        ax_size, ax_date = axes[row]
        for ax in (ax_size, ax_date):
            _style(ax)
        ax_size.set_ylabel(f"Skill above {NORM_PHRASE[norm]}\n(% of headroom, EG and SRel excluded)",
                           color=INK_SOFT, fontsize=7.5)
        shown: list[float] = []

        def agg(m):
            a = m["aggregate"][norm]
            return 100 * a["value"], [100 * a["ci95"][0], 100 * a["ci95"][1]]

        # Size: Qwen3.5 only.
        on_size = pending.setdefault(ax_size, [])
        dense = [m for m in models if is_dense_size(m)]
        if dense:
            xs = np.linspace(min(size_x(m) for m in dense) - 0.1, max(size_x(m) for m in dense) + 0.1, 100)
            shown += _fit_line(ax_size, result["fits"]["size"][norm], xs, 10 ** xs, 100)
        for m in dense:
            y, ci = agg(m)
            shown += [y, *ci]
            _point(ax_size, m["size_params_b"], y, ci, FITTED, label=m["label"], pending=on_size)
        for m in (m for m in models if is_moe_size(m)):
            y, ci = agg(m)
            shown += [y, *ci]
            ax_size.plot([m["active_params_b"], m["size_params_b"]], [y, y], color=MOE,
                         linewidth=0.8, linestyle=":", zorder=1)
            _point(ax_size, m["size_params_b"], y, ci, MOE, marker="D", label=m["label"], pending=on_size)
            _point(ax_size, m["active_params_b"], y, ci, MOE, marker="D", hollow=True, pending=on_size)
        _size_axis(ax_size)
        _fit_note(ax_size, result["fits"]["size"][norm], "per 10× params", "Size: Qwen3.5")

        # Date: the date series, with the models outside it as context.
        on_date = pending.setdefault(ax_date, [])
        dated = [m for m in models if is_date(m)]
        context = [m for m in models if not is_date(m) and "size" not in m["series"]]
        if dated:
            years = [m["year"] for m in dated]
            xs = np.linspace(min(years) - 0.1, max(years) + 0.1, 100)
            shown += _fit_line(ax_date, result["fits"]["date"][norm], xs, xs, 100)
        for m in dated:
            y, ci = agg(m)
            shown += [y, *ci]
            _point(ax_date, m["year"], y, ci, FITTED, label=m["label"], pending=on_date)
        for m in context:
            y, ci = agg(m)
            shown += [y, *ci]
            _point(ax_date, m["year"], y, ci, CONTEXT, hollow=m["reasoning"],
                   marker="s" if m["reasoning"] else "o", label=m["label"], pending=on_date)
        _date_axis(ax_date, "Release date (Hugging Face repo creation)")
        _fit_note(ax_date, result["fits"]["date"][norm], "per year", "Release date")
        _set_ylim(ax_size, shown, SKILL_LIMITS)
        _zero_line(ax_size)
        _zero_line(ax_date)

    handles = _legend_handles("aggregate")
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="lower center", ncol=3,
               frameon=False, fontsize=6.8, handler_map={tuple: HandlerTuple(ndivide=1)},
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6, w_pad=1.2)
    for ax, points in pending.items():
        _place_labels(ax, points, fontsize=6.2)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"trend_aggregate.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def plot_per_task(result: dict, series: str, out_dir: Path) -> None:
    """Small multiples of the raw metric per task, with the Level-0 and chance lines."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    models = result["models"]
    fig, axes = plt.subplots(4, 3, figsize=(PRINT_WIDTH, 8.4))
    flat = axes.ravel()
    for ax, task in zip(flat, TASKS):
        _style(ax, labelsize=6.5)
        label, field = TASKS[task]
        scale = 1 if field != "accuracy" else 100
        unit = {"avg_jaccard": "Jaccard", "mean_kendall_tau": "Kendall τ"}.get(field, "Accuracy (%)")
        title = f"{label}" + (" (not in the aggregate)" if task in EXCLUDED else "")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_ylabel(unit, color=INK_SOFT, fontsize=7)
        shown: list[float] = []

        if series == "size":
            fitted = sorted((m for m in models if is_dense_size(m) and task in m["tasks"]),
                            key=lambda m: m["size_params_b"])
            x_of = lambda m: m["size_params_b"]  # noqa: E731
            others = [m for m in models if is_moe_size(m) and task in m["tasks"]]
            xs = (np.linspace(min(size_x(m) for m in fitted) - 0.1, max(size_x(m) for m in fitted) + 0.1, 50)
                  if fitted else None)
            xs_plot = 10 ** xs if xs is not None else None
        else:
            fitted = sorted((m for m in models if is_date(m) and task in m["tasks"]), key=lambda m: m["year"])
            x_of = lambda m: m["year"]  # noqa: E731
            others = [m for m in models if not is_date(m) and "size" not in m["series"] and task in m["tasks"]]
            xs = (np.linspace(min(m["year"] for m in fitted) - 0.1, max(m["year"] for m in fitted) + 0.1, 50)
                  if fitted else None)
            xs_plot = xs
        if xs is not None:
            shown += _fit_line(ax, result["fits"]["per_task"][series][task], xs, xs_plot, scale, linewidth=1.3)
        for m in fitted:
            t = m["tasks"][task]
            y, ci = scale * t["value"], [scale * c for c in t["ci95"]]
            shown += [y, *ci]
            _point(ax, x_of(m), y, ci, FITTED, markersize=4)
        for m in others:
            t = m["tasks"][task]
            y, ci = scale * t["value"], [scale * c for c in t["ci95"]]
            shown += [y, *ci]
            if series == "size":
                ax.plot([m["active_params_b"], m["size_params_b"]], [y, y], color=MOE,
                        linewidth=0.7, linestyle=":", zorder=1)
                _point(ax, m["size_params_b"], y, ci, MOE, marker="D", markersize=4)
                _point(ax, m["active_params_b"], y, ci, MOE, marker="D", hollow=True, markersize=4)
            else:
                _point(ax, m["year"], y, ci, CONTEXT, marker="s" if m["reasoning"] else "o",
                       hollow=m["reasoning"], markersize=4)

        floor = result["level0"].get(task)
        chance = CHANCE.get(task) if task not in OPEN_ANSWER else None
        if floor is not None:
            shown.append(scale * floor)
        if chance is not None:
            shown.append(scale * chance)
        _set_ylim(ax, shown, LIMITS[field])
        low, high = ax.get_ylim()

        def mark(y, text, where, style):
            # Above its line, or below it where the line runs along the top of the panel.
            below = y > high - 0.08 * (high - low)
            ax.axhline(y, color=INK_SOFT, linewidth=0.8, linestyle=style)
            ax.annotate(text, (where, y), xycoords=("axes fraction", "data"),
                        xytext=(-2 if where else 2, -1.5 if below else 1.5), textcoords="offset points",
                        ha="right" if where else "left", va="top" if below else "bottom",
                        fontsize=6, color=INK_SOFT)

        if floor is not None:
            mark(scale * floor, "shortcut solution", 1, "--")
        if chance is not None:
            mark(scale * chance, "chance", 0, ":")
        if series == "size":
            _size_axis(ax, fontsize=7, ticks=(1, 3, 10, 30, 100))
        else:
            _date_axis(ax, fontsize=7)
    legend_ax = flat[-1]
    legend_ax.axis("off")
    handles = _legend_handles(series) + [
        (Line2D([], [], color=INK_SOFT, linewidth=0.8, linestyle="--"), "shortcut solution"),
        (Line2D([], [], color=INK_SOFT, linewidth=0.8, linestyle=":"), "chance"),
    ]
    legend_ax.legend([h for h, _ in handles], [l for _, l in handles], loc="upper left", frameon=False,
                     fontsize=6.8, handler_map={tuple: HandlerTuple(ndivide=1)}, handlelength=2.2,
                     borderaxespad=0)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"trend_per_task_{series}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def report(result: dict) -> None:
    print(f"\n{'model':<20} {'params':>8} {'released':>11}   skill vs Level-0         skill vs chance")
    for m in sorted(result["models"], key=lambda m: m["year"]):
        cells = [_pct_ci(m["aggregate"].get(norm)) for norm in NORMALISATIONS]
        print(f"{m['name_safe']:<20} {m['size_params_b']:>8.1f} {m['release_date']:>11}   "
              f"{cells[0]:<24} {cells[1]}")
    for series in ("size", "date"):
        for norm in NORMALISATIONS:
            f = result["fits"][series][norm]
            if "slope" in f:
                s = f["slope"]
                print(f"{series:>5} fit ({NORM_LABEL[norm]}): slope {100 * s['estimate']:+.2f} pp "
                      f"[{100 * s['ci95'][0]:+.2f}, {100 * s['ci95'][1]:+.2f}], R² {f['r2']:.2f}, n={f['n']}")
            else:
                print(f"{series:>5} fit ({NORM_LABEL[norm]}): skipped ({f['skipped']})")
    for norm in NORMALISATIONS:
        f = result["fits"]["joint"][norm]
        if "coef" in f:
            terms = ", ".join(f"{k} {100 * v['estimate']:+.2f} pp [{100 * v['ci95'][0]:+.2f}, "
                              f"{100 * v['ci95'][1]:+.2f}]" for k, v in f["coef"].items() if k != "intercept")
            print(f"joint fit ({NORM_LABEL[norm]}): {terms}, R² {f['r2']:.2f}, n={f['n']}")
        else:
            print(f"joint fit ({NORM_LABEL[norm]}): skipped ({f['skipped']})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=5000, help="questions per task of the runs (default 5000)")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", help="registry names to include (default: all)")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "trend")
    parser.add_argument("--replot", action="store_true",
                        help="redraw the figures from <out>/trend_results.json, without re-running the analysis")
    args = parser.parse_args()
    if args.replot:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["pdf.fonttype"] = 42
        result = json.loads((args.out / "trend_results.json").read_text(encoding="utf-8"))
        plot_aggregate(result, args.out)
        plot_per_task(result, "size", args.out)
        plot_per_task(result, "date", args.out)
        print(f"Redrawn in {args.out}")
        return 0

    entries = trend_config.load_registry()
    # The fine-tune pairs' own models (series ft_pair only) are scripts/ft_analysis.py's.
    names = args.models or [name for name, entry in entries.items() if trend_config.in_trend(entry)]
    unknown = [name for name in names if name not in entries]
    if unknown:
        print(f"not in cluster/trend_models.yaml: {', '.join(unknown)}")
        return 1

    task_data: dict[str, dict] = {}
    skipped: dict[str, list[str]] = {}
    for name in names:
        tasks, missing = load_task_data(name, args.limit)
        if missing:
            skipped[name] = missing
        if tasks:
            task_data[name] = tasks
            if missing:
                print(f"warning: {name}: no complete {args.limit}ppt results for "
                      f"{', '.join(missing)} -- left out of the aggregate and the fits")
    not_run = [name for name in skipped if name not in task_data]
    if not_run:
        print(f"warning: no complete {args.limit}ppt results yet for {len(not_run)} models, "
              f"skipped: {', '.join(not_run)}")
    if not task_data:
        print("No model has results yet; nothing to analyse.")
        return 1

    print("Measuring Level-0 (Branches/tier0_baselines.py) ...")
    result = analyse(entries, task_data, level0_floors(args.limit), args.boot, args.seed)
    result["limit"] = args.limit
    result["skipped"] = skipped

    args.out.mkdir(parents=True, exist_ok=True)
    write_table(result, args.out)
    models_tex, fits_tex = latex_tables(result)
    (args.out / "trend_models.tex").write_text(models_tex, encoding="utf-8")
    (args.out / "trend_fits.tex").write_text(fits_tex, encoding="utf-8")
    (args.out / "trend_per_task_fits.tex").write_text(latex_per_task(result), encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    # TrueType, not Type 3, fonts in the PDFs: journals ask for them.
    matplotlib.rcParams["pdf.fonttype"] = 42
    plot_aggregate(result, args.out)
    plot_per_task(result, "size", args.out)
    plot_per_task(result, "date", args.out)
    report(result)
    print(f"\nWritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
