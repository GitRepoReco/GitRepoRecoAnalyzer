"""Data access: all the read SQL queries on github.* and the embeddings table."""
from datetime import datetime
from typing import Any

import numpy as np

from config import EMBEDDINGS_TABLE, MODEL_NAME

DBConn = Any
BATCH = 2000


def _as_np(vec: Any) -> np.ndarray:
    """pgvector vector -> numpy float32 (depending on the client version, register_vector returns an ndarray or a Vector)."""
    if hasattr(vec, "to_numpy"):
        vec = vec.to_numpy()
    return np.asarray(vec, dtype=np.float32)

# Column of github.repositories (r) for the "created_at" axis; the "first_seen" axis goes through analyzer.seen
_AXIS_COLUMN = {"created_at": "r.created_at"}

# Latest README of a repo (same definition as the encoder: the most recently collected)
_LATEST_README = """
LEFT JOIN LATERAL (
    SELECT m.collected_at, m.content
    FROM github.readmes m
    WHERE m.repository_id = r.id
    ORDER BY m.collected_at DESC, m.id DESC
    LIMIT 1
) rd ON TRUE
"""


def db_now(conn: DBConn) -> datetime:
    """PostgreSQL server time (timezone-aware): single reference for the windows."""
    with conn.cursor() as cur:
        cur.execute("SELECT now()")
        return cur.fetchone()[0]


def fetch_embedded_ids(conn: DBConn) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(f"SELECT repository_id FROM {EMBEDDINGS_TABLE} WHERE model_name = %s", (MODEL_NAME,))
        return [row[0] for row in cur.fetchall()]


def fetch_window_ids(conn: DBConn, axis: str, start: datetime, end: datetime) -> list[str]:
    """Repos having an embedding and belonging to the window [start, end[ according to the chosen axis."""
    with conn.cursor() as cur:
        if axis == "first_seen":
            cur.execute(
                f"""
                SELECT s.repository_id
                FROM analyzer.seen s
                JOIN {EMBEDDINGS_TABLE} e ON e.repository_id = s.repository_id AND e.model_name = %s
                WHERE NOT s.initial AND s.first_seen_at >= %s AND s.first_seen_at < %s
                """,
                (MODEL_NAME, start, end),
            )
        else:
            column = _AXIS_COLUMN[axis]
            cur.execute(
                f"""
                SELECT r.id
                FROM github.repositories r
                JOIN {EMBEDDINGS_TABLE} e ON e.repository_id = r.id AND e.model_name = %s
                WHERE {column} >= %s AND {column} < %s
                """,
                (MODEL_NAME, start, end),
            )
        return [row[0] for row in cur.fetchall()]


def count_unembedded_in_window(conn: DBConn, axis: str, start: datetime, end: datetime) -> int | None:
    """Window repos not (yet) encoded. Undefined for the first_seen axis (a repo enters it by being encoded)."""
    if axis not in _AXIS_COLUMN:
        return None
    column = _AXIS_COLUMN[axis]
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM github.repositories r
            LEFT JOIN {EMBEDDINGS_TABLE} e ON e.repository_id = r.id AND e.model_name = %s
            WHERE {column} >= %s AND {column} < %s AND e.repository_id IS NULL
            """,
            (MODEL_NAME, start, end),
        )
        return int(cur.fetchone()[0])


def count_repositories(conn: DBConn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM github.repositories")
        return int(cur.fetchone()[0])


def sync_seen(conn: DBConn, initial: bool) -> int:
    """Records in analyzer.seen the encoded repos never seen before (date = now).

    `initial=True` (baseline creation): they are part of the reference state, never counted as "new".
    This ALSO applies to repos already recorded as new under a previous baseline: the new baseline
    is a snapshot of everything encoded at that instant, so nothing is "new" as long as nothing arrives.
    (Otherwise, the arrivals of previous days would stay in the window against a reference that does not resemble them,
    and the first analysis after a baseline would report a drift that is not one.)
    A single write on our own tables; the embeddings table is only read.
    Returns the number of repos added."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO analyzer.seen (repository_id, first_seen_at, initial)
            SELECT e.repository_id, now(), %s
            FROM {EMBEDDINGS_TABLE} e
            WHERE e.model_name = %s
              AND NOT EXISTS (SELECT 1 FROM analyzer.seen s WHERE s.repository_id = e.repository_id)
            ON CONFLICT (repository_id) DO NOTHING
            """,
            (initial, MODEL_NAME),
        )
        added = cur.rowcount
        if initial:
            cur.execute("UPDATE analyzer.seen SET initial = TRUE WHERE NOT initial")
    conn.commit()
    return int(added)


def fetch_vectors(conn: DBConn, ids: list[str]) -> tuple[list[str], np.ndarray]:
    """Vectors of the requested ids (order kept, ids without a vector dropped)."""
    found: dict[str, np.ndarray] = {}
    with conn.cursor() as cur:
        for i in range(0, len(ids), BATCH):
            cur.execute(
                f"SELECT repository_id, embedding FROM {EMBEDDINGS_TABLE} "
                "WHERE repository_id = ANY(%s) AND model_name = %s",
                (ids[i:i + BATCH], MODEL_NAME),
            )
            for repo_id, vec in cur.fetchall():
                found[repo_id] = _as_np(vec)
    kept = [i for i in ids if i in found]
    if not kept:
        return [], np.zeros((0, 0), dtype=np.float32)
    return kept, np.vstack([found[i] for i in kept])


def fetch_features(conn: DBConn, ids: list[str]) -> dict[str, np.ndarray]:
    """Input features of the repos (aligned on `ids`) for input drift and interpretation."""
    rows: dict[str, tuple] = {}
    with conn.cursor() as cur:
        for i in range(0, len(ids), BATCH):
            cur.execute(
                f"""
                SELECT r.id, r.full_name, r.stars, r.language, r.topics,
                       COALESCE(length(r.description), 0),
                       EXTRACT(YEAR FROM r.created_at)::int,
                       COALESCE(length(rd.content), 0)
                FROM github.repositories r
                {_LATEST_README}
                WHERE r.id = ANY(%s)
                """,
                (ids[i:i + BATCH],),
            )
            for row in cur.fetchall():
                rows[row[0]] = row
    n = len(ids)
    feats = {
        "full_name": np.empty(n, dtype=object),
        "stars": np.zeros(n, dtype=np.float64),
        "language": np.empty(n, dtype=object),
        "topics": np.empty(n, dtype=object),
        "desc_len": np.zeros(n, dtype=np.float64),
        "created_year": np.zeros(n, dtype=np.int64),
        "readme_len": np.zeros(n, dtype=np.float64),
    }
    for k, repo_id in enumerate(ids):
        row = rows.get(repo_id)
        if row is None:
            feats["full_name"][k], feats["language"][k], feats["topics"][k] = repo_id, "unknown", []
            continue
        feats["full_name"][k] = row[1]
        feats["stars"][k] = row[2] or 0
        feats["language"][k] = row[3] or "unknown"
        feats["topics"][k] = list(row[4] or [])
        feats["desc_len"][k] = row[5]
        feats["created_year"][k] = row[6] or 0
        feats["readme_len"][k] = row[7]
    feats["n_topics"] = np.array([len(t) for t in feats["topics"]], dtype=np.float64)
    return feats


def fetch_viz_attrs(conn: DBConn, ids: list[str]) -> dict[str, tuple]:
    """Light attributes for display (name, stars, language, year), WITHOUT joining the READMEs: (full_name, stars, language, year)."""
    out: dict[str, tuple] = {}
    with conn.cursor() as cur:
        for i in range(0, len(ids), BATCH):
            cur.execute(
                "SELECT r.id, r.full_name, r.stars, r.language, EXTRACT(YEAR FROM r.created_at)::int "
                "FROM github.repositories r WHERE r.id = ANY(%s)",
                (ids[i:i + BATCH],),
            )
            for row in cur.fetchall():
                out[row[0]] = (row[1], row[2], row[3], row[4])
    conn.commit()
    return out


def fetch_label_text(conn: DBConn, ids: list[str], readme_chars: int) -> dict[str, tuple]:
    """Short text to name the clusters: (full_name, topics, description, beginning of the README, language)."""
    out: dict[str, tuple] = {}
    readme_sql = (f"{_LATEST_README}" if readme_chars > 0 else "")
    readme_col = "left(rd.content, %s)" if readme_chars > 0 else "NULL"
    with conn.cursor() as cur:
        for i in range(0, len(ids), BATCH):
            params = ([readme_chars] if readme_chars > 0 else []) + [ids[i:i + BATCH]]
            cur.execute(
                f"SELECT r.id, r.full_name, r.topics, left(r.description, 400), {readme_col}, r.language "
                f"FROM github.repositories r {readme_sql} WHERE r.id = ANY(%s)",
                params,
            )
            for row in cur.fetchall():
                out[row[0]] = (row[1], list(row[2] or []), row[3], row[4], row[5])
    conn.commit()
    return out


def knn(conn: DBConn, vector: np.ndarray, k: int, exclude_id: str) -> list[tuple[str, float]]:
    """k nearest neighbors (cosine similarity) of a vector, excluding the repo itself."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT repository_id, 1 - (embedding <=> %s) AS sim
            FROM {EMBEDDINGS_TABLE}
            WHERE repository_id <> %s AND model_name = %s
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (vector, exclude_id, MODEL_NAME, vector, k),
        )
        return [(row[0], float(row[1])) for row in cur.fetchall()]


def fetch_vector(conn: DBConn, repo_id: str) -> np.ndarray | None:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT embedding FROM {EMBEDDINGS_TABLE} WHERE repository_id = %s AND model_name = %s",
            (repo_id, MODEL_NAME),
        )
        row = cur.fetchone()
    return None if row is None else _as_np(row[0])


def corpus_quality(conn: DBConn) -> dict[str, float]:
    """Global quality counters of the corpus and the encoding."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*),
                   count(*) FILTER (WHERE e.repository_id IS NULL),
                   count(*) FILTER (WHERE e.repository_id IS NOT NULL
                                      AND GREATEST(r.updated_at, rd.collected_at) > e.embedded_at),
                   count(*) FILTER (WHERE COALESCE(length(r.description), 0) = 0),
                   count(*) FILTER (WHERE r.topics IS NULL OR cardinality(r.topics) = 0),
                   count(*) FILTER (WHERE rd.content IS NULL)
            FROM github.repositories r
            LEFT JOIN {EMBEDDINGS_TABLE} e ON e.repository_id = r.id AND e.model_name = %s
            {_LATEST_README}
            """,
            (MODEL_NAME,),
        )
        repos, missing, stale, no_desc, no_topics, no_readme = cur.fetchone()
        cur.execute(
            f"""
            SELECT count(*), count(DISTINCT text_hash), count(*) FILTER (WHERE model_name <> %s)
            FROM {EMBEDDINGS_TABLE}
            """,
            (MODEL_NAME,),
        )
        emb_total, distinct_hash, other_model = cur.fetchone()
    repos = int(repos)
    denom = max(repos, 1)
    return {
        "repos_total": float(repos),
        "embeddings_total": float(emb_total),
        "embedding_coverage": (repos - missing) / denom,
        "embeddings_missing": float(missing),
        "embeddings_stale_share": stale / denom,
        "embeddings_other_model": float(other_model),
        "duplicate_text_share": 1.0 - (distinct_hash / emb_total) if emb_total else 0.0,
        "description_missing_share": no_desc / denom,
        "topics_missing_share": no_topics / denom,
        "readme_missing_share": no_readme / denom,
    }


def fetch_hashes_vectors(conn: DBConn, ids: list[str]) -> dict[str, tuple[str, np.ndarray]]:
    """{repository_id: (text_hash, current vector)}: used to detect an encoder change."""
    out: dict[str, tuple[str, np.ndarray]] = {}
    with conn.cursor() as cur:
        for i in range(0, len(ids), BATCH):
            cur.execute(
                f"SELECT repository_id, text_hash, embedding FROM {EMBEDDINGS_TABLE} "
                "WHERE repository_id = ANY(%s) AND model_name = %s",
                (ids[i:i + BATCH], MODEL_NAME),
            )
            for repo_id, text_hash, vec in cur.fetchall():
                out[repo_id] = (str(text_hash).strip(), _as_np(vec))
    return out
