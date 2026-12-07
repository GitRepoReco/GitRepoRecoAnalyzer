"""Persistance : baselines, runs et métriques (schéma analyzer)."""
import json
from datetime import datetime
from typing import Any

import psycopg2
from psycopg2.extras import Json, execute_values

from config import APP_VERSION, EMBEDDINGS_TABLE, MODEL_NAME
from drift.structure import Baseline, from_storage, to_storage

DBConn = Any


def save_baseline(conn: DBConn, b: Baseline, config: dict, activate: bool = True) -> int:
    blob, meta = to_storage(b)
    with conn.cursor() as cur:
        if activate:
            cur.execute("UPDATE analyzer.baselines SET is_active = FALSE WHERE is_active")
        cur.execute(
            """
            INSERT INTO analyzer.baselines
                (name, model_name, embeddings_table, n_reference, is_active, config, meta, artifacts)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (b.name, MODEL_NAME, EMBEDDINGS_TABLE, len(b.fit_ids) + len(b.eval), activate,
             Json(config), Json(meta), psycopg2.Binary(blob)),
        )
        baseline_id = cur.fetchone()[0]
    conn.commit()
    b.id = baseline_id
    return baseline_id


def load_active_baseline(conn: DBConn) -> tuple[Baseline, dict] | None:
    """Baseline active (ou None) et sa ligne de métadonnées (model_name, config, created_at...)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, name, model_name, embeddings_table, created_at, config, meta, artifacts
            FROM analyzer.baselines WHERE is_active
            """
        )
        row = cur.fetchone()
    conn.commit()
    if row is None:
        return None
    baseline_id, name, model_name, table, created_at, config, meta, blob = row
    info = {"id": baseline_id, "model_name": model_name, "embeddings_table": table,
            "created_at": created_at, "config": config, "meta": meta}
    return from_storage(name, blob, meta, baseline_id), info


def load_active_baseline_info(conn: DBConn) -> dict | None:
    """Métadonnées de la baseline active, sans charger ses artefacts (colonne binaire volumineuse)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, name, model_name, embeddings_table, n_reference, created_at "
            "FROM analyzer.baselines WHERE is_active"
        )
        row = cur.fetchone()
    conn.commit()
    if row is None:
        return None
    return {"id": row[0], "name": row[1], "model_name": row[2], "embeddings_table": row[3],
            "n_reference": row[4], "created_at": row[5]}


def last_finished_run(conn: DBConn, baseline_id: int) -> tuple[int, datetime] | None:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, started_at FROM analyzer.runs
            WHERE baseline_id = %s AND status IN ('completed', 'skipped')
            ORDER BY started_at DESC LIMIT 1
            """,
            (baseline_id,),
        )
        row = cur.fetchone()
    conn.commit()
    return None if row is None else (row[0], row[1])


def create_run(conn: DBConn, baseline_id: int, trigger: str, axis: str, start: datetime, end: datetime) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO analyzer.runs
                (baseline_id, trigger, window_axis, window_start, window_end, app_version)
            VALUES (%s, %s, %s, %s, %s, %s) RETURNING id
            """,
            (baseline_id, trigger, axis, start, end, APP_VERSION),
        )
        run_id = cur.fetchone()[0]
    conn.commit()
    return run_id


def save_metrics(conn: DBConn, run_id: int, rows: list[dict]) -> None:
    if not rows:
        return
    values = [
        (run_id, r["scope"], r["name"], r.get("value"), r.get("null_mean"), r.get("null_std"),
         r.get("z_score"), r.get("status", "info"), Json(r["details"]) if r.get("details") is not None else None)
        for r in rows
    ]
    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO analyzer.metrics
                (run_id, scope, name, value, null_mean, null_std, z_score, status, details)
            VALUES %s
            ON CONFLICT (run_id, scope, name) DO UPDATE SET
                value = EXCLUDED.value, null_mean = EXCLUDED.null_mean, null_std = EXCLUDED.null_std,
                z_score = EXCLUDED.z_score, status = EXCLUDED.status, details = EXCLUDED.details
            """,
            values,
        )
    conn.commit()


def finish_run(conn: DBConn, run_id: int, status: str, n_window: int | None, n_analyzed: int | None,
               summary: dict, error: str | None = None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE analyzer.runs
            SET finished_at = now(), status = %s, n_window = %s, n_analyzed = %s, summary = %s, error = %s
            WHERE id = %s
            """,
            (status, n_window, n_analyzed, Json(summary), error, run_id),
        )
    conn.commit()
