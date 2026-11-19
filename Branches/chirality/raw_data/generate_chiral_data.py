"""
Generate chiral molecules from any SMILES dataset.

Reads a CSV (or plain .smi file) with SMILES, finds potential tetrahedral
stereocenters via RDKit, randomly assigns R/S configuration, and writes
a CSV ready for use with chirality/benchmark/build_benchmark.py.

Works with any SMILES source:
  - PubChem canonical SMILES (no stereo)
  - ZINC / eMolecules building blocks
  - tautomers_merged.csv (strip existing stereo automatically)
  - plain .smi file (one SMILES per line)

Algorithm per molecule:
  1. Parse SMILES → RDKit mol
  2. Strip all existing stereochemistry (RemoveStereochemistry)
  3. Deduplicate by achiral canonical SMILES — each scaffold once
  4. Find potential tetrahedral stereocenters (FindPotentialStereo)
  5. Randomly assign CW/CCW to each center
  6. Verify CIP assignment: must have >=1 R or S center
  7. Filter meso compounds (invert_all == original)
  8. Write to output CSV

Usage:
  # From tautomers dataset (already on disk):
  python generate_chiral_data.py \\
    --input ../../tautomers/raw_data/tautomers_merged.csv \\
    --output chiral_molecules.csv \\
    --n_output 30000 --seed 42

  # From PubChem isomeric SMILES file:
  python generate_chiral_data.py \\
    --input CID-SMILES.txt --smiles_col 1 \\
    --output chiral_molecules.csv --n_output 30000

  # Quick test:
  python generate_chiral_data.py \\
    --input ../../tautomers/raw_data/tautomers_merged.csv \\
    --output chiral_molecules.csv --n_output 100 --limit 5000
"""

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _find_tet_centers(mol) -> list[int]:
    """
    Return atom indices of potential tetrahedral stereocenters.
    Uses FindPotentialStereo (RDKit >= 2021); falls back to a manual search.
    """
    try:
        pot = Chem.FindPotentialStereo(mol)
        return [si.centeredOn for si in pot if "Tetrahedral" in str(si.type)]
    except Exception:
        pass

    ## Fallback: sp3 atoms with degree 4 (explicit bonds only, excluding H)
    centers = []
    for atom in mol.GetAtoms():
        if atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3:
            if atom.GetDegree() + atom.GetTotalNumHs() == 4:
                centers.append(atom.GetIdx())
    return centers


def _invert_all(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CW)
    inverted = Chem.MolToSmiles(mol)
    round_tripped = Chem.MolFromSmiles(inverted)
    if round_tripped is None or Chem.MolToSmiles(round_tripped) != inverted:
        return None
    return inverted


def make_chiral(smi: str, rng: random.Random) -> dict | None:
    """
    Strip stereo from smi, randomly assign R/S, return result dict or None.
    Returns: {"smiles": chiral_can_smi, "achiral": achiral_can_smi,
              "n_centers": int, "source_smiles": smi}
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    ## Strip existing stereo → achiral canonical form
    Chem.RemoveStereochemistry(mol)
    achiral = Chem.MolToSmiles(mol)

    ## Find potential tetrahedral stereocenters on the achiral mol
    tet_idxs = _find_tet_centers(mol)
    if not tet_idxs:
        return None

    ## Randomly assign CW/CCW to every center
    for idx in tet_idxs:
        tag = rng.choice([Chem.CHI_TETRAHEDRAL_CW, Chem.CHI_TETRAHEDRAL_CCW])
        mol.GetAtomWithIdx(idx).SetChiralTag(tag)

    ## Let RDKit assign CIP labels
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
    if not centers:
        return None  ## CIP couldn't assign

    chiral_smi = Chem.MolToSmiles(mol)

    ## Filter meso: enantiomer must differ from original
    enantiomer = _invert_all(chiral_smi)
    if enantiomer is None or enantiomer == chiral_smi:
        return None

    return {
        "smiles": chiral_smi,
        "achiral": achiral,
        "n_centers": len(centers),
        "source_smiles": smi,
    }


def iter_smiles(input_path: Path, smiles_col, limit: int | None):
    """
    Yield raw SMILES strings from CSV or plain .smi/.txt file.
    smiles_col: column name (str) or 0-based index (int) for TSV/plain files.
    """
    suffix = input_path.suffix.lower()

    if suffix in (".smi", ".txt") or isinstance(smiles_col, int):
        # A plain .smi file is conventionally one SMILES per line. Callers that
        # use ``SMILES identifier`` rows can still select the other field with
        # --smiles_col explicitly.
        col_idx = smiles_col if isinstance(smiles_col, int) else 0
        with open(input_path, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if limit and i >= limit:
                    break
                parts = line.strip().split()
                if parts and len(parts) > col_idx:
                    yield parts[col_idx]
    else:
        ## CSV
        sep = "\t" if suffix == ".tsv" else ","
        col = smiles_col if isinstance(smiles_col, str) else None
        df = pd.read_csv(
            input_path, sep=sep, nrows=limit, usecols=[col] if col else None, low_memory=False
        )

        ## Auto-detect SMILES column if not specified
        if col is None:
            for candidate in ("smiles", "SMILES", "canonical_smiles", "smi"):
                if candidate in df.columns:
                    col = candidate
                    break
            if col is None:
                col = df.columns[0]
            print(f"  Auto-detected SMILES column: '{col}'")

        for smi in df[col].dropna():
            yield str(smi).strip()


def _atomic_to_csv(frame, path: Path) -> None:
    """Write a CSV through a temporary file so an interrupted run leaves no half-file."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Generate chiral molecules from any SMILES dataset"
    )
    parser.add_argument("--input", required=True, help="Input CSV / TSV / .smi file with SMILES")
    parser.add_argument(
        "--output",
        default="chiral_molecules.csv",
        help="Output CSV path (default: chiral_molecules.csv)",
    )
    parser.add_argument(
        "--smiles_col",
        default=None,
        help="SMILES column name, or integer index for plain files (default: auto-detect)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly replace existing output CSVs (refused by default)",
    )
    parser.add_argument(
        "--n_output",
        type=int,
        default=30000,
        help="Stop after generating this many chiral molecules (default: 30000)",
    )
    parser.add_argument(
        "--max_centers",
        type=int,
        default=20,
        help="Skip molecules with more than N stereocenters (default: 20)",
    )
    parser.add_argument(
        "--n_achiral",
        type=int,
        default=10000,
        help="Also collect this many achiral molecules (default: 10000)",
    )
    parser.add_argument(
        "--achiral_output",
        default="achiral_molecules.csv",
        help="Output path for achiral molecules (default: achiral_molecules.csv)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Read at most N rows from input (for testing)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source",
        default=None,
        help="Source label written to 'source' column (default: input filename)",
    )
    args = parser.parse_args()

    ## smiles_col may be an integer index or None (auto-detect)
    smiles_col = args.smiles_col
    if smiles_col is not None:
        try:
            smiles_col = int(smiles_col)
        except (ValueError, TypeError):
            pass

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    # Refuse to clobber a committed pool: regenerating it silently makes every
    # benchmark artifact built from the old pool unreproducible. The sibling
    # find_taut.py already guards its outputs this way.
    for label, target in (("output", args.output), ("achiral_output", args.achiral_output)):
        if target and Path(target).exists() and not args.force:
            print(
                f"Error: --{label} already exists: {target}\n"
                f"       pass --force to replace it deliberately"
            )
            sys.exit(1)

    source_label = args.source or input_path.stem
    rng = random.Random(args.seed)

    print(f"Input:       {input_path}")
    print(f"Output:      {args.output}")
    print(f"Target:      {args.n_output:,} chiral molecules (max {args.max_centers} centers)")
    print(f"Achiral:     {args.n_achiral:,} molecules → {args.achiral_output}")
    if args.limit:
        print(f"Row limit:   {args.limit:,}")
    print()

    chiral_results: list[dict] = []
    achiral_results: list[dict] = []

    seen_achiral_smi: set[str] = set()  ## deduplicate chiral by scaffold
    seen_chiral_smi: set[str] = set()  ## deduplicate chiral by chiral SMILES
    seen_flat_smi: set[str] = set()  ## deduplicate achiral molecules

    n_read = 0
    n_skip_parse = 0
    n_skip_notet = 0
    n_skip_meso = 0
    n_skip_maxcent = 0
    n_skip_dup = 0
    n_generated = 0
    n_achiral = 0

    done_chiral = False
    done_achiral = False

    for raw_smi in iter_smiles(input_path, smiles_col, args.limit):
        done_chiral = n_generated >= args.n_output
        done_achiral = n_achiral >= args.n_achiral
        if done_chiral and done_achiral:
            break

        n_read += 1
        if n_read % 10_000 == 0:
            print(
                f"  [{n_read:>8,} read]  chiral={n_generated:,}  achiral={n_achiral:,}  "
                f"(skip: parse={n_skip_parse} notet={n_skip_notet} "
                f"maxcent={n_skip_maxcent} meso={n_skip_meso} dup={n_skip_dup})"
            )

        if not raw_smi or raw_smi.startswith("#"):
            continue

        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None:
            n_skip_parse += 1
            continue

        Chem.RemoveStereochemistry(mol)
        flat_smi = Chem.MolToSmiles(mol)
        tet_idxs = _find_tet_centers(mol)

        ## Achiral pool: molecules with no potential stereocenters
        if not tet_idxs and not done_achiral:
            if flat_smi not in seen_flat_smi:
                seen_flat_smi.add(flat_smi)
                achiral_results.append({"smiles": flat_smi, "source": source_label})
                n_achiral += 1
            continue  ## no stereocenters

        if not tet_idxs:
            continue

        if done_chiral:
            continue

        ## Chiral pool
        ## Randomly assign CW/CCW
        for idx in tet_idxs:
            tag = rng.choice([Chem.CHI_TETRAHEDRAL_CW, Chem.CHI_TETRAHEDRAL_CCW])
            mol.GetAtomWithIdx(idx).SetChiralTag(tag)

        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
        if not centers:
            n_skip_meso += 1
            continue

        ## Filter by max stereocenters
        if len(centers) > args.max_centers:
            n_skip_maxcent += 1
            continue

        chiral_smi = Chem.MolToSmiles(mol)

        ## Filter meso
        enantiomer = _invert_all(chiral_smi)
        if enantiomer is None or enantiomer == chiral_smi:
            n_skip_meso += 1
            continue

        ## Deduplicate
        if flat_smi in seen_achiral_smi or chiral_smi in seen_chiral_smi:
            n_skip_dup += 1
            continue

        seen_achiral_smi.add(flat_smi)
        seen_chiral_smi.add(chiral_smi)

        chiral_results.append(
            {
                "smiles": chiral_smi,
                "n_centers": len(centers),
                "source": source_label,
            }
        )
        n_generated += 1

    print(f"\n{'─' * 52}")
    print(f"Rows read:          {n_read:,}")
    print(f"Chiral generated:   {n_generated:,}")
    print(f"Achiral collected:  {n_achiral:,}")
    print(f"Skip (no parse):    {n_skip_parse:,}")
    print(f"Skip (no tet):      {n_skip_notet:,}")
    print(f"Skip (>max_centers):{n_skip_maxcent:,}")
    print(f"Skip (meso):        {n_skip_meso:,}")
    print(f"Skip (duplicate):   {n_skip_dup:,}")

    if not chiral_results:
        print("No chiral molecules generated — check input file and column name.")
        sys.exit(1)

    from collections import Counter

    cent_dist = Counter(r["n_centers"] for r in chiral_results)
    print("\nCenters distribution (chiral):")
    for k, v in sorted(cent_dist.items()):
        print(f"  {k} center(s): {v:,}  ({v / n_generated:.1%})")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_to_csv(pd.DataFrame(chiral_results), out_path)
    print(f"\nSaved chiral  → {out_path}  ({len(chiral_results):,} rows)")

    if achiral_results:
        ach_path = Path(args.achiral_output)
        ach_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_to_csv(pd.DataFrame(achiral_results), ach_path)
        print(f"Saved achiral → {ach_path}  ({len(achiral_results):,} rows)")


if __name__ == "__main__":
    main()
