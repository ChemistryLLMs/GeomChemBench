"""
pgvector interface for molecular fingerprint similarity search.

Table: molecule_fps
  group_id  INTEGER  — tautomer group ID from tautomers_merged.csv
  smiles    TEXT     — representative SMILES of the group
  fp        BIT(512) — ECFP4 fingerprint (Morgan radius=2, 512 bits)

Index: HNSW with bit_jaccard_ops
  Jaccard distance = 1 − Tanimoto similarity (for binary vectors they are equal)

Usage:
  from fp_db import setup_db, query_similar

  setup_db()                               # run once
  results = query_similar("CC(=O)C", own_group=42, n=5)
  # → [{"group_id": 7, "smiles": "...", "tanimoto": 0.83}, ...]
"""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

FP_NBITS = 512  # fp size


def _dsn() -> str:
    return (
        f"host={os.environ['POSTGRES_HOST']} "
        f"port={os.environ.get('POSTGRES_PORT', '5432')} "
        f"dbname={os.environ['POSTGRES_DB']} "
        f"user={os.environ['POSTGRES_USER']} "
        f"password={os.environ['POSTGRES_PASSWORD']}"
    )


_SHARED_CONN = None


def _open() -> "psycopg2.extensions.connection":
    """Return the process-wide connection, reconnecting if it went away.

    A benchmark build issues one similarity query per sample — hundreds of
    thousands of them — so a fresh connect/authenticate cycle per query costs
    more than the searches themselves.
    """
    global _SHARED_CONN
    if _SHARED_CONN is not None and not _SHARED_CONN.closed:
        return _SHARED_CONN
    _SHARED_CONN = psycopg2.connect(_dsn())
    return _SHARED_CONN


def close() -> None:
    """Close the shared connection (safe to call when none is open)."""
    global _SHARED_CONN
    if _SHARED_CONN is not None and not _SHARED_CONN.closed:
        _SHARED_CONN.close()
    _SHARED_CONN = None


def ping(source=None) -> None:
    """Raise unless the index is reachable, populated and *finished*.

    Builders call this before generating anything so an unreachable database
    stops the run instead of silently degrading every hard negative to a
    random molecule.

    A non-zero row count is not enough. populate.py inserts in batches, so an
    interrupted run leaves a partial index behind that answers queries, passes a
    row-count check, and makes populate.py itself report "table already has N
    rows" on the next attempt. Hard negatives would then be mined from a
    fraction of the pool with nothing to show for it, so the completion record
    is what is checked.
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM molecule_fps")
            rows = cur.fetchone()[0]
    if rows == 0:
        raise RuntimeError("molecule_fps is empty — run populate.py before building")

    record = build_record()
    if record is None:
        raise RuntimeError(
            f"molecule_fps holds {rows:,} rows but no completed populate run is on "
            "record: the index is partial (populate.py was interrupted) or predates "
            "this check. Re-run populate.py --clear, or populate.py --verify if the "
            "index is known to be complete"
        )
    recorded_source, expected, digest = record
    if rows != expected:
        raise RuntimeError(
            f"molecule_fps holds {rows:,} rows, but the completed run over "
            f"{recorded_source} recorded {expected:,}. Re-run populate.py --clear"
        )
    # Row count is self-referential: it says the run finished, not that it
    # covered the molecules this build is about to ask for. Callers that know
    # their source pass it, and the content digest settles it regardless of
    # which directory either side ran from.
    if source is not None:
        if digest is None:
            raise RuntimeError(
                f"molecule_fps was recorded over {recorded_source} before source "
                "digests were kept, so it cannot be tied to this build's input. "
                "Re-run populate.py --verify"
            )
        current = source_digest(source)
        if current != digest:
            raise RuntimeError(
                f"molecule_fps was built over {recorded_source} (sha256 {digest[:12]}), "
                f"but this build reads {source} (sha256 {current[:12]}). Hard negatives "
                "would come from an index that does not cover the pool. Re-run "
                "populate.py --clear"
            )


@contextmanager
def _conn():
    """Borrow the shared connection for one transaction.

    Not reentrant: the connection is process-wide, so an inner ``with _conn()``
    would commit the outer block's transaction on the way out. Every caller
    here uses it as a leaf, which is why one connection is enough.
    """
    conn = _open()
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            close()
        raise


def smiles_to_fp(smi: str) -> np.ndarray | None:
    """ECFP4 as uint8 array of length FP_NBITS. Returns None on invalid SMILES."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_NBITS)
        return gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
    except Exception:
        return None


def fp_to_bitstr(arr: np.ndarray) -> str:
    """uint8 array → PostgreSQL bit literal string ('010110...')"""
    return "".join(str(int(b)) for b in arr)


def setup_db() -> None:
    """Create extension, table and HNSW index (idempotent)."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS molecule_fps (
                    group_id  INTEGER NOT NULL,
                    smiles    TEXT    NOT NULL,
                    fp        BIT(512) NOT NULL
                )
            """)
            # Written only after the last batch lands, so an interrupted
            # populate leaves rows behind but no completion record.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS molecule_fps_build (
                    source      TEXT        NOT NULL,
                    rows        BIGINT      NOT NULL,
                    digest      TEXT,
                    completed_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
            cur.execute("ALTER TABLE molecule_fps_build ADD COLUMN IF NOT EXISTS digest TEXT")
            cur.execute("""
                CREATE INDEX IF NOT EXISTS molecule_fps_hnsw
                ON molecule_fps USING hnsw (fp bit_jaccard_ops)
            """)
    print("DB ready: table molecule_fps + HNSW index (bit_jaccard_ops)")


def clear_db() -> None:
    """Delete all rows (keeps table and index)."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE molecule_fps")
            cur.execute("TRUNCATE molecule_fps_build")
    print("molecule_fps truncated")


def source_digest(path) -> str:
    """SHA-256 of a source file, so the index can be tied to its content.

    A path is not enough: populate.py and the builders run from different
    directories, and the recorded path would be relative to whichever ran.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mark_complete(source: str, rows: int, digest: str | None = None) -> None:
    """Record that a populate run finished, with how many rows and over what."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE molecule_fps_build")
            cur.execute(
                "INSERT INTO molecule_fps_build (source, rows, digest) VALUES (%s, %s, %s)",
                (source, rows, digest),
            )


def build_record() -> tuple[str, int, str | None] | None:
    """The completed populate run on record, or None if there is not one.

    The digest column is added by ``setup_db``, which only populate.py calls, so
    a database written by an older version still has to be readable here --
    otherwise the branch that tells the operator to re-run ``--verify`` would
    crash with a raw SQL error instead.
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('molecule_fps_build')")
            if cur.fetchone()[0] is None:
                return None
            # Asked of the relation to_regclass just resolved, not of every
            # schema on the search path: a same-named table elsewhere would
            # otherwise answer for this one.
            cur.execute(
                "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('molecule_fps_build') "
                "AND attname = 'digest' AND NOT attisdropped"
            )
            has_digest = cur.fetchone() is not None
            columns = "source, rows, digest" if has_digest else "source, rows, NULL"
            cur.execute(f"SELECT {columns} FROM molecule_fps_build LIMIT 1")
            row = cur.fetchone()
    return (row[0], row[1], row[2]) if row else None


def count_rows() -> int:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM molecule_fps")
            return cur.fetchone()[0]


def insert_batch(rows: list[tuple[int, str, str]]) -> None:
    """
    Insert a batch of (group_id, smiles, fp_bitstr) tuples.
    fp_bitstr must be a string of '0'/'1' characters of length FP_NBITS.
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                "INSERT INTO molecule_fps (group_id, smiles, fp) VALUES %s",
                rows,
                template=f"(%s, %s, %s::bit({FP_NBITS}))",
            )


def query_similar(
    query_smi: str,
    own_group: int,
    n: int = 10,
    k_fetch: int = 200,
) -> list[dict]:
    """
    Return up to n molecules most similar to query_smi (by Tanimoto),
    excluding own_group. One result per group (the closest molecule).

    k_fetch: rows fetched from pgvector before Python-side filtering.
             With ~9 molecules per group on average, 200 gives ~22 unique
             groups after deduplication — enough for n<=10.

    Returns list of {"group_id": int, "smiles": str, "tanimoto": float}
    sorted by tanimoto descending.
    """
    fp = smiles_to_fp(query_smi)
    if fp is None:
        return []

    fp_str = fp_to_bitstr(fp)

    with _conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(
                f"""
                SELECT group_id,
                       smiles,
                       1.0 - (fp <%%> %s::bit({FP_NBITS})) AS tanimoto
                FROM   molecule_fps
                ORDER  BY fp <%%> %s::bit({FP_NBITS})
                LIMIT  %s
                """,
                (fp_str, fp_str, k_fetch),
            )
            rows = [dict(r) for r in cur.fetchall()]

    result = []
    seen = set()
    for row in rows:
        gid = row["group_id"]
        if gid == own_group or gid in seen:
            continue
        seen.add(gid)
        result.append(
            {
                "group_id": gid,
                "smiles": row["smiles"],
                "tanimoto": round(float(row["tanimoto"]), 4),
            }
        )
        if len(result) >= n:
            break

    return result
