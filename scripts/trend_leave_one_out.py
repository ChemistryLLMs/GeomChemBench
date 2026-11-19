"""The size and date fits of the skill aggregate with each task left out in turn.

The aggregate of scripts/trend_analysis.py is the mean skill above Level-0 over
nine tasks. A task with a high floor can move it a long way (skill falls far
below zero there), so this checks that no single task carries the trend: the
same least-squares fits (dense Qwen3.5 against log10 parameters, the date series
against the release year) on the mean over the other eight.

Reads output/trend/trend_results.json (run scripts/trend_analysis.py first).

  .venv/bin/python scripts/trend_leave_one_out.py
Writes output/trend/trend_leave_one_task_out.json.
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
SHORT = {"tautomer_detection": "TPR", "tautomer_multi_detection": "TS", "tautomer_enumeration": "TSP",
         "chirality_rs": "CIP", "chirality_count": "StC", "charge_sign": "ACS",
         "charge_comparison": "MNA", "charge_ranking": "CR", "charge_acidic": "AP"}


def value(model: dict, task: str) -> float:
    entry = model["tasks"][task]
    return entry["value"] if isinstance(entry, dict) else entry


def aggregate(model: dict, tasks: list[str], floors: dict) -> float:
    return float(np.mean([tr.skill(value(model, t), floors[t]) for t in tasks]))


def slope(models: list[dict], x, tasks: list[str], floors: dict) -> dict:
    record = tr.regress(np.array([aggregate(m, tasks, floors) for m in models]),
                        {"slope": np.array([x(m) for m in models])})
    s = record["coef"]["slope"]
    return {"estimate": 100 * s["estimate"], "ci95": [100 * c for c in s["ci95"]], "n": record["n"]}


def main() -> int:
    result = json.loads((OUT / "trend_results.json").read_text(encoding="utf-8"))
    floors, models = result["level0"], result["models"]
    size = sorted((m for m in models if tr.is_dense_size(m)), key=lambda m: m["size_params_b"])
    date = sorted((m for m in models if tr.is_date(m)), key=lambda m: m["year"])
    tasks = list(tr.AGGREGATE_TASKS)
    rows = {"none": tasks} | {SHORT[t]: [u for u in tasks if u != t] for t in tasks}
    out = {}
    for left_out, keep in rows.items():
        out[left_out] = {"size": slope(size, tr.size_x, keep, floors),
                         "date": slope(date, lambda m: m["year"], keep, floors)}
        s, d = out[left_out]["size"], out[left_out]["date"]
        print(f"{'left out ' + left_out:14s} size {s['estimate']:+5.1f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}]"
              f"  date {d['estimate']:+5.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]")
    (OUT / "trend_leave_one_task_out.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Written to {OUT}/trend_leave_one_task_out.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
