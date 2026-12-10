-- ========================================================
-- 05_schema_profiles.sql
-- Schema "profiles": GitHub profiles entered by an administrator (the website's "profile" field).
-- The collector fetches the repos liked / followed / owned by the account and writes them to
-- github.repositories + github.readmes (the encoder then vectorizes them like the others);
-- this schema only keeps the request queue and the profile -> repos link.
-- DEDICATED schema: no existing table is modified. Idempotent (run at each start of gitreporeco-setup).
-- Privileges (see init-users/): analyzer = read + request creation; collector = read/write;
-- reader = read-only.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS profiles;

-- --------------------------------------------------------
-- profiles.requests — request queue (one row per profile synchronization)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS profiles.requests (
    id            BIGSERIAL PRIMARY KEY,
    login         VARCHAR(39) NOT NULL
                      CHECK (login = lower(login) AND login ~ '^[a-z0-9][a-z0-9_-]{0,38}$'),
    status        VARCHAR(10) NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending', 'running', 'done', 'failed')),
    max_repos     INTEGER NOT NULL DEFAULT 50 CHECK (max_repos BETWEEN 1 AND 100),
    requested_by  VARCHAR(100),
    requested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ,
    n_repos       INTEGER,
    message       TEXT
);

-- Only one active request (pending/running) per login: no duplicate if clicked twice
CREATE UNIQUE INDEX IF NOT EXISTS idx_profiles_requests_single_active
    ON profiles.requests (login) WHERE status IN ('pending', 'running');
CREATE INDEX IF NOT EXISTS idx_profiles_requests_status ON profiles.requests (status, requested_at);
CREATE INDEX IF NOT EXISTS idx_profiles_requests_login  ON profiles.requests (login, requested_at DESC);

-- --------------------------------------------------------
-- profiles.profiles — an already synchronized GitHub profile (lowercase login)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS profiles.profiles (
    login        VARCHAR(39) PRIMARY KEY
                     CHECK (login = lower(login) AND login ~ '^[a-z0-9][a-z0-9_-]{0,38}$'),
    display_name VARCHAR(255),
    avatar_url   TEXT,
    html_url     TEXT,
    request_id   BIGINT REFERENCES profiles.requests(id) ON DELETE SET NULL,
    synced_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- --------------------------------------------------------
-- profiles.profile_repos — repos linked to a profile (user x repo matrix for collaborative filtering)
-- relation: starred = bookmarked, owned = owned, watching = followed (notifications)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS profiles.profile_repos (
    login          VARCHAR(39) NOT NULL REFERENCES profiles.profiles(login) ON DELETE CASCADE,
    repository_id  VARCHAR(100) NOT NULL REFERENCES github.repositories(id) ON DELETE CASCADE,
    relation       VARCHAR(10) NOT NULL CHECK (relation IN ('starred', 'owned', 'watching')),
    interacted_at  TIMESTAMPTZ,
    PRIMARY KEY (login, repository_id, relation)
);

-- "Who liked this repo?" (collaborative filtering)
CREATE INDEX IF NOT EXISTS idx_profiles_profile_repos_repo ON profiles.profile_repos (repository_id);
