-- ========================================================
-- 05_schema_analyzer_viz.sql
-- Tables of GitRepoAnalyzer's embeddings visualization (2D/3D UMAP projection).
-- Same `analyzer` schema as 04_schema_analyzer.sql (to be run AFTER it): no existing table is touched,
-- no new role (the analyzer user already has DML privileges on this schema via 40_analyzer_user.py).
-- Idempotent (run at each start of gitreporeco-setup). To be placed in app/init-scripts/.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS analyzer;

-- --------------------------------------------------------
-- analyzer.projections — one row per computed projection (only the latest are kept)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.projections (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    baseline_id   BIGINT REFERENCES analyzer.baselines(id) ON DELETE SET NULL,
    model_name    VARCHAR(100) NOT NULL,
    method        VARCHAR(20) NOT NULL DEFAULT 'umap',
    n_components  SMALLINT NOT NULL DEFAULT 2,
    n_points      INTEGER NOT NULL,
    params        JSONB NOT NULL DEFAULT '{}'::jsonb,
    -- clusters (position, size, label), language vocabulary, bounds, durations...
    meta          JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_analyzer_projections_created ON analyzer.projections (created_at DESC);

-- --------------------------------------------------------
-- analyzer.projection_points — one point per repo and per projection
-- No foreign key to github / embedding: no dependency imposed on the other services.
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.projection_points (
    projection_id  BIGINT NOT NULL REFERENCES analyzer.projections(id) ON DELETE CASCADE,
    repository_id  VARCHAR(100) NOT NULL,
    full_name      TEXT,
    x              REAL NOT NULL,
    y              REAL NOT NULL,
    z              REAL,
    cluster        SMALLINT,
    stars          INTEGER,
    language       VARCHAR(100),
    created_year   SMALLINT,
    PRIMARY KEY (projection_id, repository_id)
);
