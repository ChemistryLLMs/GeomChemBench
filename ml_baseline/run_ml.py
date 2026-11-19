#!/usr/bin/env python3
"""
Classical ML baseline for ChemBench-Struct.
Morgan fingerprints + LightGBM / XGBoost vs random / majority baselines.

Tasks:
  A  charge_sign         — sign of Gasteiger charge on labeled atom   [binary]
  B  charge_comparison   — which of 4 atoms has most negative charge  [4-class]
  C  charge_ranking      — predict top-ranked (most negative) atom     [4-class]
  D  has_stereocenter    — does the molecule have ≥1 stereocenters?   [binary]
  E  chirality_rs        — R / S / no stereocenter at marked center   [3-class]
  F  chirality_enantiomer— enantiomers / diastereomers / different    [3-class]
  G  tautomer_detection     — are these two SMILES tautomers?            [binary]
  H  tautomer_count      — few tautomers (≤3) vs many (>3)           [binary]

Usage:
  python run_ml.py                   # full run, all tasks
  python run_ml.py --quick           # 200 samples per task, no plots (local test)
  python run_ml.py --tasks A B G     # subset of tasks
  python run_ml.py --no_plots        # skip t-SNE (faster)
"""

import argparse
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.dummy import DummyClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import xgboost as xgb

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).parent.parent
BENCH = ROOT / "Branches"
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

FP_RADIUS = 2
FP_BITS = 2048
ATOM_FP_BITS = 1024
CV_FOLDS = 5
TSNE_MAX = 2000  # max samples for t-SNE
RANDOM_STATE = 42


# ─── Fingerprint utilities ────────────────────────────────────────────────────


def mol_fp(smi: str, nbits: int = FP_BITS) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(re.sub(r":\d+", "", smi))
    if mol is None:
        return None
    return np.array(
        AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=nbits),
        dtype=np.uint8,
    )


def atom_fp(smi: str, mapnum: int, nbits: int = ATOM_FP_BITS) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    idx = next((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == mapnum), None)
    if idx is None:
        return None
    return np.array(
        AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=nbits, fromAtoms=[idx]),
        dtype=np.uint8,
    )


def atom_fp_by_idx(mol, idx: int, nbits: int = ATOM_FP_BITS) -> np.ndarray:
    return np.array(
        AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=nbits, fromAtoms=[idx]),
        dtype=np.uint8,
    )


def structured_pair(item: dict) -> tuple[str, str] | None:
    """Read an unambiguous pair; never guess molecule boundaries from dots."""
    pair = item.get("pair_smiles")
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
        return None
    if any(Chem.MolFromSmiles(smiles) is None for smiles in pair):
        return None
    return pair[0], pair[1]


# ─── Data loaders ─────────────────────────────────────────────────────────────


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def build_A(data, limit=None):
    """charge_sign — binary: 0=negative, 1=positive"""
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "charge_sign":
            continue
        smi = item["raw_input"]
        label = 1 if item["raw_output"] == "A" else 0  # A=positive
        gfp = mol_fp(smi)
        afp = atom_fp(smi, mapnum=1)
        if gfp is None or afp is None:
            continue
        X.append(np.concatenate([gfp, afp]))
        y.append(label)
        meta.append({"smiles": smi, "charge": list(item.get("atom_charges", {0: 0}).values())[0]})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_B(data, limit=None):
    """charge_comparison — 4-class: 0=atom1 most negative, …, 3=atom4"""
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "charge_comparison":
            continue
        smi = item["raw_input"]
        correct = item.get("correct_atom_num")
        if correct is None:
            continue
        gfp = mol_fp(smi)
        if gfp is None:
            continue
        atom_fps = []
        for mn in [1, 2, 3, 4]:
            afp = atom_fp(smi, mapnum=mn)
            atom_fps.append(afp if afp is not None else np.zeros(ATOM_FP_BITS, dtype=np.uint8))
        X.append(np.concatenate([gfp] + atom_fps))
        y.append(correct - 1)  # 0-indexed
        meta.append({"smiles": smi, "charges": item.get("atom_charges", {})})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_C(data, limit=None):
    """charge_ranking — 4-class: predict which atom is most negative (rank[0])"""
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "charge_ranking":
            continue
        smi = item["raw_input"]
        ranking = item.get("correct_ranking")
        if not ranking:
            continue
        gfp = mol_fp(smi)
        if gfp is None:
            continue
        atom_fps = []
        for mn in [1, 2, 3, 4]:
            afp = atom_fp(smi, mapnum=mn)
            atom_fps.append(afp if afp is not None else np.zeros(ATOM_FP_BITS, dtype=np.uint8))
        label = int(ranking[0]) - 1  # most negative atom, 0-indexed
        X.append(np.concatenate([gfp] + atom_fps))
        y.append(label)
        meta.append({"smiles": smi, "ranking": ranking, "charges": item.get("atom_charges", {})})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_D(limit=None):
    """has_stereocenter — binary: 0=no stereocenters, 1=has stereocenters"""
    chiral_csv = BENCH / "chirality/raw_data/chiral_molecules.csv"
    achiral_csv = BENCH / "chirality/raw_data/achiral_molecules.csv"
    df_ch = pd.read_csv(chiral_csv, usecols=["smiles"])
    df_ach = pd.read_csv(achiral_csv, usecols=["smiles"])
    half = (limit // 2) if limit else None
    if half:
        df_ch = df_ch.head(half)
        df_ach = df_ach.head(half)
    X, y, meta = [], [], []
    for label, frame in ((1, df_ch), (0, df_ach)):
        for smi in frame["smiles"]:
            fp = mol_fp(str(smi))
            if fp is None:
                continue
            X.append(fp)
            y.append(label)
            meta.append({"smiles": smi})
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_E(data, limit=None):
    """chirality_rs — 3-class: 0=R, 1=S, 2=no center"""
    # benchmark encodes: A=R, B=S, C=no center (inferred from rs_correct field)
    # rs_correct in {R, S}; output C likely means marked atom has no assigned center
    label_map = {"A": 0, "B": 1, "C": 2}
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "chirality_rs":
            continue
        smi = item["raw_input"]
        raw_out = item.get("raw_output", "")
        if raw_out not in label_map:
            continue
        rs_config = item.get("rs_config", [])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        gfp = mol_fp(smi)
        if gfp is None:
            continue
        # atom-centered fp for the first stereocenter (if any)
        if rs_config:
            afp = atom_fp_by_idx(mol, rs_config[0]["atom_idx"])
        else:
            afp = np.zeros(ATOM_FP_BITS, dtype=np.uint8)
        X.append(np.concatenate([gfp, afp]))
        y.append(label_map[raw_out])
        meta.append({"smiles": smi, "rs_correct": item.get("rs_correct"), "raw_output": raw_out})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_F(data, limit=None):
    """chirality_enantiomer — 3-class: A=enantiomers, B=diastereomers, C=different"""
    label_map = {"A": 0, "B": 1, "C": 2}
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "chirality_enantiomer":
            continue
        raw_out = item.get("raw_output", "")
        if raw_out not in label_map:
            continue
        pair = structured_pair(item)
        if pair is None:
            continue
        smi1, smi2 = pair
        fp1 = mol_fp(smi1, nbits=1024)
        fp2 = mol_fp(smi2, nbits=1024)
        if fp1 is None or fp2 is None:
            continue
        diff = np.abs(fp1.astype(np.int8) - fp2.astype(np.int8)).astype(np.uint8)
        X.append(np.concatenate([fp1, fp2, diff]))
        y.append(label_map[raw_out])
        meta.append({"smiles1": smi1, "smiles2": smi2, "label": raw_out})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_G(data, limit=None):
    """tautomer_detection — binary: 0=No, 1=Yes"""
    label_map = {"Yes": 1, "No": 0}
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "tautomer_detection":
            continue
        raw_out = item.get("raw_output", "")
        if raw_out not in label_map:
            continue
        pair = structured_pair(item)
        if pair is None:
            continue
        smi1, smi2 = pair
        fp1 = mol_fp(smi1, nbits=1024)
        fp2 = mol_fp(smi2, nbits=1024)
        if fp1 is None or fp2 is None:
            continue
        diff = np.abs(fp1.astype(np.int8) - fp2.astype(np.int8)).astype(np.uint8)
        xor = (fp1 != fp2).astype(np.uint8)
        X.append(np.concatenate([fp1, fp2, diff, xor]))
        y.append(label_map[raw_out])
        meta.append({"smiles1": smi1, "smiles2": smi2, "label": raw_out})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


def build_H(data, limit=None):
    """tautomer_count — binary: 0=few (≤3 tautomers), 1=many (>3)"""
    X, y, meta = [], [], []
    for item in data:
        if item["task"] != "tautomer_enumeration":
            continue
        smi = item["raw_input"]
        n = item.get("n_tautomers", 0)
        fp = mol_fp(smi)
        if fp is None:
            continue
        X.append(fp)
        y.append(1 if n > 3 else 0)
        meta.append({"smiles": smi, "n_tautomers": n})
        if limit and len(X) >= limit:
            break
    return np.array(X, dtype=np.uint8), np.array(y), meta


# ─── Evaluation ───────────────────────────────────────────────────────────────


def _flat_key(smiles):
    """Stereochemistry-free, map-free canonical SMILES: the structure alone.

    The charge tasks label their atoms with map numbers, and MolToSmiles keeps
    them, so leaving them in gave every question about one molecule its own
    group: 5,000 groups over 2,454 distinct molecules, and the grouping did
    nothing for those three tasks.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def structure_groups(meta):
    """One group id per sample, shared by every question about one structure.

    The generators reuse a molecule across several questions -- 1,069 of the
    5,000 enantiomer-relationship items share their seed structure with another
    item -- so a plain fold puts the same structure in train and test and reads
    a memorised label back as generalisation. Pair tasks are grouped by the
    connected component over both molecules, which on the released artifact
    leaves 4,033 groups whose largest holds 7 samples: fine-grained enough to
    keep five folds balanced.
    """
    parent: dict[str, str] = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[left_root] = right_root

    per_sample = []
    for index, item in enumerate(meta):
        keys = [
            key
            for key in (
                _flat_key(item.get("smiles")),
                _flat_key(item.get("smiles1")),
                _flat_key(item.get("smiles2")),
            )
            if key
        ]
        if not keys:
            # Nothing to group on: give the sample a private group so it is
            # never the reason two folds share a structure.
            keys = [f"__sample_{index}__"]
        for other in keys[1:]:
            union(keys[0], other)
        per_sample.append(keys[0])
    return np.array([find(key) for key in per_sample])


def compute_baselines(y, groups=None):
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, strategy in [
        ("random", "stratified"),
        ("majority", "most_frequent"),
        ("minority", "constant"),
    ]:
        if name == "minority":
            minority = min(Counter(y), key=Counter(y).get)
            dummy = DummyClassifier(
                strategy="constant", constant=minority, random_state=RANDOM_STATE
            )
        else:
            dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE)
        # evaluate via cross_val_predict for consistency
        preds = cross_val_predict(dummy, np.zeros((len(y), 1)), y, cv=cv, groups=groups)
        results[name] = accuracy_score(y, preds)
    return results


def cv_evaluate(X, y, clf, groups=None):
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    preds = cross_val_predict(clf, X, y, cv=cv, groups=groups)
    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, average="macro")
    return acc, f1, preds


def make_classifiers(n_jobs=4):
    return {
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=n_jobs,
            verbose=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            n_jobs=n_jobs,
            verbosity=0,
            random_state=RANDOM_STATE,
        ),
    }


# ─── Visualisation ────────────────────────────────────────────────────────────

PALETTE = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]


def plot_tsne(X, y, task_id, task_name, label_names, out_dir):
    n = min(TSNE_MAX, len(X))
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X), n, replace=False)
    Xs, ys = X[idx], y[idx]

    emb = TSNE(
        n_components=2,
        perplexity=min(30, n // 5),
        max_iter=1000,
        random_state=RANDOM_STATE,
    ).fit_transform(Xs.astype(np.float32))

    fig, ax = plt.subplots(figsize=(7, 6))
    for cls, name in enumerate(label_names):
        mask = ys == cls
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            c=PALETTE[cls % len(PALETTE)],
            label=name,
            s=8,
            alpha=0.55,
            linewidths=0,
        )
    ax.legend(markerscale=3, fontsize=9)
    ax.set_title(f"t-SNE  ·  Task {task_id}: {task_name}", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    path = out_dir / f"tsne_{task_id.lower()}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [t-SNE saved] {path.name}")


def save_errors(meta, y, preds, task_id, label_names, out_dir):
    rows = []
    for m, true, pred in zip(meta, y, preds):
        if true != pred:
            row = dict(m)
            row["true"] = label_names[true]
            row["pred"] = label_names[pred]
            rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        path = out_dir / f"errors_{task_id.lower()}.csv"
        df.to_csv(path, index=False)
        print(f"  [errors saved] {path.name}  ({len(rows)} mistakes)")


# ─── Single task runner ───────────────────────────────────────────────────────


def run_task(task_id, task_name, X, y, meta, label_names, no_plots=False, n_jobs=4):
    print(f"\n{'═' * 60}")
    print(f"Task {task_id}: {task_name}  [n={len(y)}, classes={len(label_names)}]")
    print(f"  Distribution: {dict(Counter(y))}")

    # Folds split on structure, not on row: see structure_groups.
    groups = structure_groups(meta)
    print(f"  Groups: {len(set(groups)):,} distinct structures across {len(y):,} samples")

    # baselines
    base = compute_baselines(y, groups)
    print(
        f"  Baselines  →  random={base['random']:.3f}  "
        f"majority={base['majority']:.3f}  minority={base['minority']:.3f}"
    )

    # Thread count is a resource choice, unrelated to whether plots are drawn.
    clfs = make_classifiers(n_jobs=n_jobs)
    result = {
        "task_id": task_id,
        "task_name": task_name,
        "n_samples": len(y),
        "n_classes": len(label_names),
        "label_names": label_names,
        **{f"baseline_{k}": round(v, 4) for k, v in base.items()},
    }

    best_preds = None
    best_acc = -1

    for clf_name, clf in clfs.items():
        print(f"  {clf_name} …", end="", flush=True)
        acc, f1, preds = cv_evaluate(X, y, clf, groups)
        result[f"{clf_name}_acc"] = round(acc, 4)
        result[f"{clf_name}_f1"] = round(f1, 4)
        print(f"  acc={acc:.3f}  macro-F1={f1:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_preds = preds

    # t-SNE
    if not no_plots:
        plot_tsne(X, y, task_id, task_name, label_names, OUT)

    # error analysis on best classifier
    if best_preds is not None:
        save_errors(meta, y, best_preds, task_id, label_names, OUT)

    return result


# ─── Main ─────────────────────────────────────────────────────────────────────

TASK_DEFS = {
    "A": "charge_sign (binary: +/−)",
    "B": "charge_comparison (4-class: most negative atom)",
    "C": "charge_ranking (4-class: top-rank atom)",
    "D": "has_stereocenter (binary)",
    "E": "chirality_rs (3-class: R/S/no center)",
    "F": "chirality_enantiomer (3-class)",
    "G": "tautomer_detection (binary: yes/no)",
    "H": "tautomer_count (binary: ≤3 vs >3 tautomers)",
}


def summary_path(task_ids) -> Path:
    """Where a run over these tasks may write its summary.

    A partial run gets its own file. summary.json holds the full Level-2 table,
    one row per task_id, so letting `--tasks A` overwrite it would silently drop
    seven rows from a published table. run_sweep.summary_path draws the same line
    for the sweep.
    """
    if set(task_ids) == set(TASK_DEFS):
        return OUT / "summary.json"
    return OUT / f"summary_{'-'.join(sorted(task_ids))}.json"


def print_summary(results, path: Path):
    print(f"\n\n{'═' * 80}")
    print("SUMMARY TABLE")
    print(
        f"{'Task':<6}{'N':>7}{'Cls':>5}  {'Rand':>7}{'Maj':>7}  {'LGB acc':>9}{'LGB F1':>8}  {'XGB acc':>9}{'XGB F1':>8}"
    )
    print("─" * 80)
    for r in results:
        print(
            f"{r['task_id']:<6}{r['n_samples']:>7}{r['n_classes']:>5}  "
            f"{r['baseline_random']:>7.3f}{r['baseline_majority']:>7.3f}  "
            f"{r.get('LightGBM_acc', 0):>9.3f}{r.get('LightGBM_f1', 0):>8.3f}  "
            f"{r.get('XGBoost_acc', 0):>9.3f}{r.get('XGBoost_f1', 0):>8.3f}"
        )
    print("═" * 80)
    # Save as JSON
    # A run where every task was skipped means the data could not be read, not
    # that the models scored nothing. Same reasoning as run_sweep.
    if not results:
        print(f"\nNo task produced results — {path.name} left untouched.")
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved → {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASK_DEFS), choices=list(TASK_DEFS))
    parser.add_argument(
        "--quick", action="store_true", help="200 samples/task, no plots (local smoke-test)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="maximum samples per task; 0 means no cap (task D defaults to 10000)",
    )
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=4, help="threads per gradient-boosting model")
    args = parser.parse_args()

    if args.quick and args.limit is not None:
        parser.error("--quick and --limit cannot be used together")
    limit = 200 if args.quick else (args.limit or None)
    no_plots = args.no_plots or args.quick

    # Read each ~30 MB benchmark JSON once, and only if a selected task needs
    # it: --tasks D builds from raw CSVs and used to load all three regardless.
    _artifacts = {}

    def artifact(name):
        if name not in _artifacts:
            _artifacts[name] = _load_json(BENCH / f"{name}/benchmark/benchmark.json")
        return _artifacts[name]

    # Task D reads raw CSVs — cap at 5000/class (10k) for local runs,
    # server mode uses all data via --tasks D --limit 0 (set limit=None explicitly)
    d_limit = None if args.limit == 0 else (limit if limit else 10_000)
    BUILDERS = {
        "A": lambda: build_A(artifact("charges"), limit),
        "B": lambda: build_B(artifact("charges"), limit),
        "C": lambda: build_C(artifact("charges"), limit),
        "D": lambda: build_D(d_limit),
        "E": lambda: build_E(artifact("chirality"), limit),
        "F": lambda: build_F(artifact("chirality"), limit),
        "G": lambda: build_G(artifact("tautomers"), limit),
        "H": lambda: build_H(artifact("tautomers"), limit),
    }

    LABEL_NAMES = {
        "A": ["negative", "positive"],
        "B": ["atom-1", "atom-2", "atom-3", "atom-4"],
        "C": ["atom-1", "atom-2", "atom-3", "atom-4"],
        "D": ["no stereocenters", "has stereocenters"],
        "E": ["R", "S", "no center"],
        "F": ["enantiomers", "diastereomers", "different"],
        "G": ["not tautomers", "tautomers"],
        "H": ["few (≤3)", "many (>3)"],
    }

    results = []
    for tid in args.tasks:
        print(f"\n[{tid}] Building features…")
        X, y, meta = BUILDERS[tid]()
        if len(X) == 0:
            print("  SKIP — no data")
            continue
        res = run_task(
            task_id=tid,
            task_name=TASK_DEFS[tid],
            X=X,
            y=y,
            meta=meta,
            label_names=LABEL_NAMES[tid],
            no_plots=no_plots,
            n_jobs=args.n_jobs,
        )
        results.append(res)

    print_summary(results, summary_path(args.tasks))
    if not results:
        # Nothing measured is not success: tier0_baselines.main draws the same
        # line, and a green exit here would read as "the baseline ran".
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
