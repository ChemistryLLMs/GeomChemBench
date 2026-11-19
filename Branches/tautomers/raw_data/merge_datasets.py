"""
Merge tautomer datasets (NCI, DrugBank, AMES) into a single unified CSV.

Groups that share at least one SMILES string across different sources are
merged into one group using union-find (connected components).

Output columns:
  index          - 1-based row number
  tautomer_group - merged group ID (sequential integer)
  smiles         - original SMILES string
  sources        - comma-separated source names (e.g. "NCI" or "NCI,DrugBank")

Usage:
  python merge_datasets.py \
    --data_dir . \
    --output tautomers_merged.csv
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

SOURCES = {
    "NCI": "tautomers_NCI.csv",
    "DrugBank": "tautomers_DrugBank.csv",
    "AMES": "tautomers_AMES.csv",
}


def load_all(data_dir: Path, sources: list[str]) -> pd.DataFrame:
    dfs = []
    for src in sources:
        path = data_dir / SOURCES[src]
        if not path.exists():
            print(f"  [warn] {path} not found, skipping")
            continue
        df = pd.read_csv(path)
        df["source"] = src
        dfs.append(df)
        print(f"  {src}: {len(df):,} rows")
    if not dfs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    return pd.concat(dfs, ignore_index=True)


class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def merge(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Build one node per (source, tautomer_group) pair.
    2. Connect nodes that share a SMILES string.
    3. Each connected component becomes one merged tautomer group.
    """
    df = df.dropna(subset=["smiles"]).copy()

    ## node key per original group
    df["node"] = df["source"] + "_" + df["tautomer_group"].astype(str)

    ## smiles -> set of nodes that contain it
    smiles_to_nodes: dict[str, set] = defaultdict(set)
    for node, smi in zip(df["node"], df["smiles"]):
        smiles_to_nodes[smi].add(node)

    ## union-find over nodes
    all_nodes = df["node"].unique().tolist()
    uf = UnionFind(all_nodes)

    for nodes in smiles_to_nodes.values():
        nodes_list = list(nodes)
        for n in nodes_list[1:]:
            uf.union(nodes_list[0], n)

    ## assign new group id per component
    root_to_id: dict[str, int] = {}
    counter = 1

    def get_id(node):
        nonlocal counter
        root = uf.find(node)
        if root not in root_to_id:
            root_to_id[root] = counter
            counter += 1
        return root_to_id[root]

    df["tautomer_group_merged"] = df["node"].apply(get_id)

    ## aggregate sources per merged group
    group_sources = (
        df.groupby("tautomer_group_merged")["source"]
        .apply(lambda s: ",".join(sorted(s.unique())))
        .rename("sources")
    )

    ## deduplicate SMILES within merged group
    df = df.drop_duplicates(subset=["tautomer_group_merged", "smiles"])

    # keep only groups with >= 2 tautomers
    sizes = df.groupby("tautomer_group_merged")["smiles"].transform("count")
    df = df[sizes >= 2].copy()

    ## final output
    df = df.merge(group_sources, on="tautomer_group_merged")
    df = df.sort_values("tautomer_group_merged").reset_index(drop=True)
    df.index += 1
    df.index.name = "index"

    return df[["tautomer_group_merged", "smiles", "sources"]].rename(
        columns={"tautomer_group_merged": "tautomer_group"}
    )


def main():
    parser = argparse.ArgumentParser(description="Merge tautomer datasets")
    parser.add_argument("--data_dir", default=".", help="Directory with source CSV files")
    parser.add_argument("--output", default="tautomers_merged.csv", help="Output CSV path")
    parser.add_argument(
        "--sources", nargs="+", default=["NCI", "DrugBank", "AMES"], choices=list(SOURCES.keys())
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print("Loading source datasets...")
    df = load_all(data_dir, args.sources)
    print(f"  Total rows: {len(df):,}")
    print(f"  Unique SMILES: {df['smiles'].nunique():,}")

    print("\nMerging groups...")
    merged = merge(df)

    n_groups = merged["tautomer_group"].nunique()
    n_multi = merged.groupby("tautomer_group")["sources"].first()
    n_cross = (n_multi.str.contains(",")).sum()

    print(f"  Merged groups total:        {n_groups:,}")
    print(f"  Groups from multiple sources: {n_cross:,}")
    print(f"  Total rows in merged CSV:   {len(merged):,}")

    out = Path(args.output)
    merged.to_csv(out)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
