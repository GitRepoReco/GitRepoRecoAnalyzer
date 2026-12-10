"""Persistence and reading of the projections (schema analyzer, created by GitRepoSetup: 05_schema_analyzer_viz.sql)."""
from typing import Any

from psycopg2.extras import Json, execute_values

import config as cfg

DBConn = Any
INSERT_PAGE = 5000


def save_projection(conn: DBConn, baseline_id: int | None, n_components: int, params: dict, meta: dict,
                    points: list[tuple]) -> int:
    """Writes the projection AND its points in ONE transaction (all or nothing), then deletes the oldest ones.
    `points` : (repository_id, full_name, x, y, z, cluster, stars, language, created_year)."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO analyzer.projections (baseline_id, model_name, method, n_components, n_points, params, meta) "
            "VALUES (%s, %s, 'umap', %s, %s, %s, %s) RETURNING id",
            (baseline_id, cfg.MODEL_NAME, n_components, len(points), Json(params), Json(meta)),
        )
        projection_id = cur.fetchone()[0]
        for i in range(0, len(points), INSERT_PAGE):
            execute_values(
                cur,
                "INSERT INTO analyzer.projection_points "
                "(projection_id, repository_id, full_name, x, y, z, cluster, stars, language, created_year) VALUES %s",
                [(projection_id, *p) for p in points[i:i + INSERT_PAGE]],
            )
        cur.execute(                                            # the latest PROJECTION_KEEP of EACH dimension (2D and 3D)
            "DELETE FROM analyzer.projections WHERE n_components = %s AND id NOT IN "
            "(SELECT id FROM analyzer.projections WHERE n_components = %s ORDER BY created_at DESC, id DESC LIMIT %s)",
            (n_components, n_components, max(cfg.PROJECTION_KEEP, 1)),
        )
    conn.commit()
    return projection_id


def latest_projection(conn: DBConn, dims: int | None = None) -> dict | None:
    """Latest projection of the given dimension (2 or 3); `None` = the latest of any dimension."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, created_at, baseline_id, model_name, method, n_components, n_points, params, meta "
            "FROM analyzer.projections WHERE (%s::smallint IS NULL OR n_components = %s) ORDER BY created_at DESC, id DESC LIMIT 1",
            (dims, dims),
        )
        row = cur.fetchone()
    conn.commit()
    if row is None:
        return None
    keys = ("id", "created_at", "baseline_id", "model_name", "method", "n_components", "n_points", "params", "meta")
    out = dict(zip(keys, row))
    out["created_at"] = out["created_at"].isoformat()
    return out


def fetch_points(conn: DBConn, projection_id: int) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT repository_id, full_name, x, y, z, cluster, stars, language, created_year "
            "FROM analyzer.projection_points WHERE projection_id = %s ORDER BY repository_id",
            (projection_id,),
        )
        rows = cur.fetchall()
    conn.commit()
    return rows
