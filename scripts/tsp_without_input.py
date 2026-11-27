"""TSP scored with the input molecule removed from the predicted and the true set (SI S11).

Every ground-truth set holds the input, which Level-0 answers with; this keeps only the
tautomers a model had to generate.  .venv/bin/python scripts/tsp_without_input.py
-> output/tsp_without_input.json
"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Branches/tautomers/benchmark"))
from run_benchmark import _canonicalize, _canonical_set
R = ROOT / "Branches/tautomers/benchmark/results"
bench = {s["sample_id"]: s for s in json.loads((ROOT / "Branches/tautomers/benchmark/benchmark.json").read_text()) if s["task"] == "tautomer_enumeration"}
ids = list(bench)
first100 = set(ids[:100])
inp = {k: _canonicalize(s["raw_input"]) for k, s in bench.items()}
gt = {k: _canonical_set(s["raw_output"].split(".")) for k, s in bench.items()}
sizes = np.array([len(gt[k]) for k in ids])
print("inputs in G:", np.mean([inp[k] in gt[k] for k in ids]), "|G| median", np.median(sizes), "mean", sizes.mean().round(2),
      "share |G|=2", np.mean(sizes == 2).round(3), "share >=9", np.mean(sizes >= 9).round(3))
s100 = np.array([len(gt[k]) for k in ids[:100]]); print("first 100: |G| median", np.median(s100), "share 2", np.mean(s100 == 2))
models = [("gpt_oss_120b", 5000), ("qwen38_27b", 5000), ("qwen3_235b", 5000), ("grok_46", 100), ("gemini_38_flash", 100),
          ("kimi_k2", 100), ("glm_5", 100), ("deepseek_v32", 100), ("claude_opus_55_high", 100),
          ("codex_gpt_56_luna_low", 100)]
out = {}
for m, n in models:
    rows = [r for r in json.loads((R / f"{m}_{n}ppt.json").read_text())["results"] if r["task"] == "tautomer_enumeration"]
    jac, f1, jac0, f10, has_inp, only_inp = [], [], [], [], [], []
    for r in rows:
        k = r["sample_id"]; parsed = r.get("parsed")
        listed = [x.strip() for x in re.split(r"[\n.]", parsed) if x.strip()] if parsed else []
        P = {c for c in (_canonicalize(x) for x in listed) if c}
        G = gt[k]; i = inp[k]
        Pm, Gm = P - {i}, G - {i}
        inter = len(Pm & Gm); union = len(Pm | Gm)
        jac.append(inter / union if union else 0.0)
        prec = inter / len(Pm) if Pm else 0.0; rec = inter / len(Gm) if Gm else 0.0
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        jac0.append(r["score"]["jaccard"]); f10.append(r["score"]["f1"])
        has_inp.append(i in P); only_inp.append(P == {i})
    def ci(a):
        a = np.array(a); se = a.std(ddof=1) / np.sqrt(len(a)); return [round(a.mean(), 3), round(a.mean() - 1.96 * se, 3), round(a.mean() + 1.96 * se, 3)]
    out[m] = {"n": len(rows), "jaccard": ci(jac0), "jaccard_wo": ci(jac), "f1": ci(f10), "f1_wo": ci(f1),
              "input_listed": round(float(np.mean(has_inp)), 3), "input_only": round(float(np.mean(only_inp)), 3)}
    print(f"{m:16s} n={len(rows):4d} Jac {out[m]['jaccard']} -> w/o input {out[m]['jaccard_wo']} | F1 {out[m]['f1'][0]} -> {out[m]['f1_wo'][0]} | lists input {out[m]['input_listed']}, input only {out[m]['input_only']}")
(ROOT / "output" / "tsp_without_input.json").write_text(json.dumps(out, indent=1))
