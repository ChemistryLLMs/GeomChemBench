"""
Populate pgvector with ECFP4 fingerprints from tautomers_merged.csv.

One representative SMILES per tautomer group → 158K rows total.

Usage:
  cd tautomers/vector_db
  docker compose up -d
  python populate.py --input ../raw_data/tautomers_merged.csv

Options:
  --input    path to tautomers_merged.csv   (default: ../raw_data/tautomers_merged.csv)
  --batch    insert batch size              (default: 1000)
  --clear    truncate table before insert
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from fp_db import (
    build_record,
    clear_db,
    count_rows,
    fp_to_bitstr,
    insert_batch,
    mark_complete,
    setup_db,
    smiles_to_fp,
    source_digest,
)


def expected_rows(input_path: str) -> int:
    """How many rows a full populate over this source would insert.

    The same rule the insert loop uses -- one row per SMILES that fingerprints
    -- so the two counts are comparable by construction.
    """
    df = pd.read_csv(input_path)
    return sum(1 for smi in df["smiles"].dropna() if smiles_to_fp(str(smi)) is not None)


def verify(input_path: str) -> int:
    """Record an existing index as complete, but only if it really is.

    ping() refuses an index with no completion record, because an interrupted
    populate leaves one that answers queries and passes a row count. An index
    filled before that record existed is in the same position without being
    broken, and re-inserting 1.4M fingerprints to prove it is finished is not a
    good use of an afternoon -- so it is checked against the source instead.
    """
    rows = count_rows()
    if rows == 0:
        print("molecule_fps is empty — run populate.py without --verify.", file=sys.stderr)
        return 1
    print(f"Index holds {rows:,} rows. Fingerprinting {input_path} to compare…")
    expected = expected_rows(input_path)
    if rows != expected:
        print(
            f"Source would insert {expected:,} rows, index holds {rows:,}: the index is "
            "incomplete or built from another source. Re-run with --clear.",
            file=sys.stderr,
        )
        return 1
    mark_complete(input_path, rows, source_digest(input_path))
    print(f"Verified: {rows:,} rows match {input_path}; recorded as complete.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Populate pgvector with molecule fps")
    parser.add_argument("--input", default="../raw_data/tautomers_merged.csv")
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--clear", action="store_true", help="Truncate table before inserting")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check an existing index against the source and record it as complete "
        "if every source row is present. For an index populated before the "
        "completion record existed; inserts nothing.",
    )
    args = parser.parse_args()

    # Refused before anything is touched: --clear truncates and --verify then
    # has nothing left to check, which would cost a full repopulate to undo.
    if args.verify and args.clear:
        print("--clear and --verify are mutually exclusive.", file=sys.stderr)
        sys.exit(2)

    # 1. DB setup (also adds the digest column to an older build record)
    setup_db()
    if args.verify:
        sys.exit(verify(args.input))
    if args.clear:
        clear_db()

    existing = count_rows()
    if existing > 0 and not args.clear:
        if build_record() is None:
            print(
                f"Table has {existing:,} rows but no completed run on record — a previous "
                "populate was interrupted. Re-run with --clear.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Table already has {existing:,} rows. Use --clear to repopulate.")
        sys.exit(0)

    # 2. Load CSV
    print(f"\nLoading {args.input}...")
    df = pd.read_csv(args.input)
    print(f"  {len(df):,} rows, {df['tautomer_group'].nunique():,} groups")

    # 3. Fingerprint every structure, tagged with its tautomer group
    print("\nComputing ECFP4 fingerprints (one per group)...")
    groups = df.groupby("tautomer_group")

    batch: list[tuple] = []
    n_ok, n_skip = 0, 0

    for grp_id, sub in tqdm(groups, total=df["tautomer_group"].nunique()):
        group_ok = 0

        for smi in sub["smiles"].dropna():
            fp = smiles_to_fp(str(smi))
            if fp is None:
                continue
            batch.append((int(grp_id), str(smi), fp_to_bitstr(fp)))
            group_ok += 1

        if group_ok == 0:
            n_skip += 1
        else:
            n_ok += group_ok

        if len(batch) >= args.batch:
            insert_batch(batch)
            batch.clear()

    if batch:
        insert_batch(batch)

    # Last: everything above can be interrupted, and this is what says it was not.
    mark_complete(args.input, count_rows(), source_digest(args.input))

    print(f"\nInserted: {n_ok:,} structures")
    print(f"Groups skipped (no valid SMILES): {n_skip:,}")
    print(f"Total rows in DB: {count_rows():,}")


if __name__ == "__main__":
    main()
