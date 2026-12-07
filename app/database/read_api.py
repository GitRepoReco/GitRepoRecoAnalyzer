"""Requêtes de lecture des résultats pour l'API (jamais la colonne `artifacts`, qui est un gros binaire)."""
import math
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from psycopg2.extras import RealDictCursor

DBConn = Any
FINISHED = ("completed", "skipped", "failed")


def clean(value: Any) -> Any:
    """Rend une valeur sérialisable en JSON strict (NaN/inf -> None, Decimal -> float, dates -> ISO 8601)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        return clean(float(value))
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def _rows(conn: DBConn, query: str, params: tuple = ()) -> list[dict]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()]
    conn.commit()
    return clean(rows)


_RUN_COLUMNS = """
    r.id, r.status, r.trigger, r.started_at, r.finished_at, r.window_axis, r.window_start, r.window_end,
    r.n_window, r.n_analyzed, r.summary, r.error, r.app_version,
    b.id AS baseline_id, b.name AS baseline_name, b.created_at AS baseline_created_at,
    b.model_name, b.n_reference
"""


def run_metrics(conn: DBConn, run_id: int) -> list[dict]:
    return _rows(
        conn,
        "SELECT scope, name, value, null_mean, null_std, z_score, status, details "
        "FROM analyzer.metrics WHERE run_id = %s ORDER BY scope, name",
        (run_id,),
    )


def get_run(conn: DBConn, run_id: int | None = None) -> dict | None:
    """Un run (le dernier terminé si run_id est None) avec ses métriques."""
    if run_id is None:
        rows = _rows(
            conn,
            f"SELECT {_RUN_COLUMNS} FROM analyzer.runs r JOIN analyzer.baselines b ON b.id = r.baseline_id "
            "WHERE r.status IN %s ORDER BY r.started_at DESC LIMIT 1",
            (FINISHED,),
        )
    else:
        rows = _rows(
            conn,
            f"SELECT {_RUN_COLUMNS} FROM analyzer.runs r JOIN analyzer.baselines b ON b.id = r.baseline_id "
            "WHERE r.id = %s",
            (run_id,),
        )
    if not rows:
        return None
    run = rows[0]
    run["metrics"] = run_metrics(conn, run["id"])
    return run


def history(conn: DBConn, limit: int) -> list[dict]:
    return _rows(
        conn,
        """
        SELECT id, status, started_at, window_start, window_end, n_window, n_analyzed, baseline_id,
               summary->>'overall' AS overall, summary->'counts' AS counts
        FROM analyzer.runs WHERE status IN %s ORDER BY started_at DESC LIMIT %s
        """,
        (FINISHED, limit),
    )


def metric_history(conn: DBConn, scope: str, name: str, limit: int) -> list[dict]:
    return _rows(
        conn,
        """
        SELECT r.id AS run_id, r.window_end, m.value, m.null_mean, m.null_std, m.z_score, m.status
        FROM analyzer.metrics m JOIN analyzer.runs r ON r.id = m.run_id
        WHERE m.scope = %s AND m.name = %s AND r.status = 'completed'
        ORDER BY r.window_end DESC LIMIT %s
        """,
        (scope, name, limit),
    )


def list_baselines(conn: DBConn) -> list[dict]:
    return _rows(
        conn,
        "SELECT id, name, created_at, model_name, embeddings_table, n_reference, is_active, config "
        "FROM analyzer.baselines ORDER BY id DESC LIMIT 50",
    )


def seen_stats(conn: DBConn) -> dict:
    rows = _rows(
        conn,
        "SELECT count(*) AS total, count(*) FILTER (WHERE NOT initial) AS since_baseline, "
        "max(first_seen_at) AS last_seen_at FROM analyzer.seen",
    )
    return rows[0] if rows else {}


def reap_stale_runs(conn: DBConn) -> int:
    """Au démarrage aucun calcul ne tourne : les runs restés 'running' (conteneur redémarré) sont clos en échec."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE analyzer.runs SET status = 'failed', finished_at = now(), "
            "error = 'Interrompu (redémarrage du service)' WHERE status = 'running'"
        )
        n = cur.rowcount
    conn.commit()
    return int(n)
