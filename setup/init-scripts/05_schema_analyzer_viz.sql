-- ========================================================
-- 05_schema_analyzer_viz.sql
-- Tables de la visualisation des embeddings (projection UMAP en 2D/3D) de GitRepoAnalyzer.
-- Même schéma `analyzer` que 04_schema_analyzer.sql (à exécuter APRÈS lui) : aucune table existante n'est touchée,
-- aucun nouveau rôle (l'utilisateur analyzer a déjà les droits DML sur ce schéma via 40_analyzer_user.py).
-- Idempotent (exécuté à chaque démarrage de gitreporeco-setup). À placer dans app/init-scripts/.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS analyzer;

-- --------------------------------------------------------
-- analyzer.projections — une ligne par projection calculée (on ne garde que les dernières)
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
    -- clusters (position, taille, étiquette), vocabulaire des langages, bornes, durées...
    meta          JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_analyzer_projections_created ON analyzer.projections (created_at DESC);

-- --------------------------------------------------------
-- analyzer.projection_points — un point par repo et par projection
-- Pas de clé étrangère vers github / embedding : aucune dépendance imposée aux autres services.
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
