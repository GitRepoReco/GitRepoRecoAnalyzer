-- ========================================================
-- 04_schema_analyzer.sql
-- Schema and tables of GitRepoAnalyzer (tracking of the embeddings' data drift)
-- DEDICATED schema: the analyzer writes nowhere else, no existing table is touched.
-- Idempotent (run at each start of gitreporeco-setup). To be placed in app/init-scripts/.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS analyzer;

-- --------------------------------------------------------
-- analyzer.baselines — frozen snapshot of the reference (the encoder overwrites the vectors on each update)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.baselines (
    id               BIGSERIAL PRIMARY KEY,
    name             TEXT NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_name       VARCHAR(100) NOT NULL,
    embeddings_table VARCHAR(100) NOT NULL,
    n_reference      INTEGER NOT NULL,
    is_active        BOOLEAN NOT NULL DEFAULT FALSE,
    config           JSONB NOT NULL DEFAULT '{}'::jsonb,
    meta             JSONB NOT NULL DEFAULT '{}'::jsonb,
    artifacts        BYTEA NOT NULL
);

-- Only one active baseline at a time
CREATE UNIQUE INDEX IF NOT EXISTS idx_analyzer_baselines_single_active
    ON analyzer.baselines (is_active) WHERE is_active;

-- --------------------------------------------------------
-- analyzer.runs — one row per analysis
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.runs (
    id            BIGSERIAL PRIMARY KEY,
    baseline_id   BIGINT NOT NULL REFERENCES analyzer.baselines(id) ON DELETE CASCADE,
    trigger       VARCHAR(20) NOT NULL DEFAULT 'scheduled',
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    window_axis   VARCHAR(20) NOT NULL,
    window_start  TIMESTAMPTZ NOT NULL,
    window_end    TIMESTAMPTZ NOT NULL,
    n_window      INTEGER,
    n_analyzed    INTEGER,
    status        VARCHAR(20) NOT NULL DEFAULT 'running',
    summary       JSONB NOT NULL DEFAULT '{}'::jsonb,
    error         TEXT,
    app_version   VARCHAR(50)
);

CREATE INDEX IF NOT EXISTS idx_analyzer_runs_window_end ON analyzer.runs (window_end DESC);
CREATE INDEX IF NOT EXISTS idx_analyzer_runs_lookup
    ON analyzer.runs (baseline_id, window_axis, window_start, window_end);

-- --------------------------------------------------------
-- analyzer.metrics — one row per metric and per run
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.metrics (
    run_id     BIGINT NOT NULL REFERENCES analyzer.runs(id) ON DELETE CASCADE,
    scope      VARCHAR(40) NOT NULL,
    name       VARCHAR(80) NOT NULL,
    value      DOUBLE PRECISION,
    null_mean  DOUBLE PRECISION,
    null_std   DOUBLE PRECISION,
    z_score    DOUBLE PRECISION,
    status     VARCHAR(20) NOT NULL DEFAULT 'info',
    details    JSONB,
    PRIMARY KEY (run_id, scope, name)
);

-- --------------------------------------------------------
-- analyzer.seen — date of first appearance of each embedding.
-- github.repositories.collected_at (rewritten by the collector's UPSERT) and embedding.repo_embeddings.embedded_at
-- (touched up by the encoder) do not say when a repo really arrived.
-- No foreign key to github / embedding: no dependency imposed on the other services.
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.seen (
    repository_id  VARCHAR(100) PRIMARY KEY,
    first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    initial        BOOLEAN NOT NULL DEFAULT FALSE      -- already encoded when the baseline was created: never "new"
);

CREATE INDEX IF NOT EXISTS idx_analyzer_seen_first_seen ON analyzer.seen (first_seen_at);

-- --------------------------------------------------------
-- analyzer.users — accounts of the analyzer's API (passwords hashed with scrypt, never in clear text)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.users (
    id             BIGSERIAL PRIMARY KEY,
    username       VARCHAR(32) NOT NULL,
    password_hash  TEXT NOT NULL,
    role           VARCHAR(10) NOT NULL DEFAULT 'viewer' CHECK (role IN ('viewer', 'admin')),
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at  TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_analyzer_users_username ON analyzer.users (lower(username));

-- --------------------------------------------------------
-- analyzer.settings — internal settings (token signing secret, generated at first startup)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.settings (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
