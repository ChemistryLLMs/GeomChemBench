import argparse
import warnings
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

tqdm.pandas()


def get_canonical_tautomer(smiles: str, enumerator) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        canonical = enumerator.Canonicalize(mol)
        return Chem.MolToSmiles(canonical)
    except Exception:
        return None


def find_tautomers(
    input_path: str | Path,
    output_path: str | Path,
    smiles_col: int = 0,
    *,
    limit: int | None = None,
    overwrite: bool = False,
):
    """Group a complete source CSV and atomically write the result.

    ``limit`` is deliberately opt-in and is intended only for sample outputs.
    Existing files are never replaced unless ``overwrite=True`` is explicit.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output_path}")

    print(f"\n=== {input_path.name} ===")

    df = pd.read_csv(input_path, header=None)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        df = df.iloc[:limit, :].copy()
    smiles_series = df.iloc[:, smiles_col].astype(str).str.strip()
    total = len(smiles_series)
    print(f"Total rows: {total:,}")

    enumerator = rdMolStandardize.TautomerEnumerator()
    print("Computing canonical tautomers...")
    canonical = smiles_series.progress_apply(lambda s: get_canonical_tautomer(s, enumerator))

    tmp = pd.DataFrame({"smiles": smiles_series, "canonical": canonical})
    invalid_mask = tmp["canonical"].isna()
    rejected_invalid = tmp[invalid_mask][["smiles"]].copy()
    rejected_invalid.insert(0, "orig_index", rejected_invalid.index + 1)
    rejected_invalid["reason"] = "invalid_smiles"

    valid = tmp[~invalid_mask].copy()

    group_sizes = valid.groupby("canonical")["canonical"].transform("count")

    singletons = valid[group_sizes < 2].copy()
    rejected_single = singletons[["smiles"]].copy()
    rejected_single.insert(0, "orig_index", rejected_single.index + 1)
    rejected_single["reason"] = "no_tautomers"

    rejected = pd.concat([rejected_invalid, rejected_single], ignore_index=True)

    tautomers = valid[group_sizes >= 2].copy()

    unique_groups = {smi: i + 1 for i, smi in enumerate(tautomers["canonical"].unique())}
    tautomers["tautomer_group"] = tautomers["canonical"].map(unique_groups)

    tautomers = tautomers.sort_values("tautomer_group").reset_index(drop=True)
    tautomers.index += 1  # numbering from 1

    result = pd.DataFrame(
        {
            "index": tautomers.index,
            "tautomer_group": tautomers["tautomer_group"],
            "smiles": tautomers["smiles"],  # the source SMILES, not RDKit's
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        result.to_csv(tmp_path, index=False)
        tmp_path.replace(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    n_groups = tautomers["tautomer_group"].nunique()
    n_mols = len(result)
    print(f"Tautomer groups found     : {n_groups:,}")
    print(f"Molecules in groups       : {n_mols:,}")
    print(f"Invalid SMILES            : {len(rejected_invalid):,}")
    print(f"Singletons (no tautomers) : {len(rejected_single):,}")
    print(f"Dropped in total          : {len(rejected):,} / {total:,}")
    print(f"Saved to                  : {output_path}")

    return result, rejected


DATASETS = (
    ("AMES", "dataset_AMES_tautomers(1).csv", "tautomers_AMES.csv", 0),
    ("DrugBank", "dataset_DrugBank_tautomers.csv", "tautomers_DrugBank.csv", 0),
    ("NCI", "dataset_NCI_tautomers.csv", "tautomers_NCI.csv", 1),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Group source SMILES by canonical tautomer")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--limit", type=int, help="sample only; writes *_sample_N.csv")
    parser.add_argument(
        "--force", action="store_true", help="explicitly replace existing output files"
    )
    args = parser.parse_args()

    summary = []
    for name, input_name, output_name, smiles_col in DATASETS:
        output_path = args.data_dir / output_name
        if args.limit is not None:
            output_path = output_path.with_name(
                f"{output_path.stem}_sample_{args.limit}{output_path.suffix}"
            )
        result, rejected = find_tautomers(
            args.data_dir / input_name,
            output_path,
            smiles_col,
            limit=args.limit,
            overwrite=args.force,
        )
        summary.append(
            {
                "dataset": name,
                "tautomer_groups": result["tautomer_group"].nunique(),
                "tautomer_mols": len(result),
                "invalid_smiles": (rejected["reason"] == "invalid_smiles").sum(),
                "no_tautomers": (rejected["reason"] == "no_tautomers").sum(),
                "total_rejected": len(rejected),
            }
        )
        print("\nExamples of dropped rows:")
        print(rejected.head(10).to_string(index=False))
        print("\nExamples of tautomers:")
        print(result.head(10).to_string(index=False))

    print("\n=== Summary ===")
    print(pd.DataFrame(summary).set_index("dataset").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
