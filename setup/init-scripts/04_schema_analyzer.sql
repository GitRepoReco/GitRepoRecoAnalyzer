-- ========================================================
-- 04_schema_analyzer.sql
-- Schéma et tables de GitRepoAnalyzer (suivi du data drift des embeddings)
-- Schéma DÉDIÉ : l'analyseur n'écrit nulle part ailleurs, aucune table existante n'est touchée.
-- Idempotent (exécuté à chaque démarrage de gitreporeco-setup). À placer dans app/init-scripts/.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS analyzer;

-- --------------------------------------------------------
-- analyzer.baselines — photographie figée de la référence (l'encodeur écrase les vecteurs à chaque mise à jour)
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

-- Une seule baseline active à la fois
CREATE UNIQUE INDEX IF NOT EXISTS idx_analyzer_baselines_single_active
    ON analyzer.baselines (is_active) WHERE is_active;

-- --------------------------------------------------------
-- analyzer.runs — une ligne par analyse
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
-- analyzer.metrics — une ligne par métrique et par run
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
-- analyzer.seen — date de première apparition de chaque embedding.
-- github.repositories.collected_at (réécrit par l'UPSERT du collecteur) et embedding.repo_embeddings.embedded_at
-- (retouché par l'encodeur) ne disent pas quand un repo est réellement arrivé.
-- Pas de clé étrangère vers github / embedding : aucune dépendance imposée aux autres services.
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.seen (
    repository_id  VARCHAR(100) PRIMARY KEY,
    first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    initial        BOOLEAN NOT NULL DEFAULT FALSE      -- déjà encodé à la création de la baseline : jamais « nouveau »
);

CREATE INDEX IF NOT EXISTS idx_analyzer_seen_first_seen ON analyzer.seen (first_seen_at);

-- --------------------------------------------------------
-- analyzer.users — comptes de l'API de l'analyseur (mots de passe hachés avec scrypt, jamais en clair)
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
-- analyzer.settings — réglages internes (secret de signature des jetons, généré au premier démarrage)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyzer.settings (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
