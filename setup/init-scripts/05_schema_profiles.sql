-- ========================================================
-- 05_schema_profiles.sql
-- Schéma "profiles" : profils GitHub saisis par un administrateur (champ « profil » du site).
-- Le collecteur récupère les repos aimés / suivis / possédés par le compte et les écrit dans
-- github.repositories + github.readmes (l'encodeur les vectorise ensuite comme les autres) ;
-- ce schéma ne garde que la file de demandes et le lien profil -> repos.
-- Schéma DÉDIÉ : aucune table existante n'est modifiée. Idempotent (exécuté à chaque démarrage de gitreporeco-setup).
-- Droits (voir init-users/) : analyzer = lecture + création de demandes ; collector = lecture/écriture ;
-- reader = lecture seule.
-- ========================================================

CREATE SCHEMA IF NOT EXISTS profiles;

-- --------------------------------------------------------
-- profiles.requests — file de demandes (une ligne par synchronisation d'un profil)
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

-- Une seule demande active (pending/running) par login : pas de doublon si on clique deux fois
CREATE UNIQUE INDEX IF NOT EXISTS idx_profiles_requests_single_active
    ON profiles.requests (login) WHERE status IN ('pending', 'running');
CREATE INDEX IF NOT EXISTS idx_profiles_requests_status ON profiles.requests (status, requested_at);
CREATE INDEX IF NOT EXISTS idx_profiles_requests_login  ON profiles.requests (login, requested_at DESC);

-- --------------------------------------------------------
-- profiles.profiles — un profil GitHub déjà synchronisé (login en minuscules)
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
-- profiles.profile_repos — repos liés à un profil (matrice utilisateur x repo pour le collaborative filtering)
-- relation : starred = mis en favori, owned = possédé, watching = suivi (notifications)
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS profiles.profile_repos (
    login          VARCHAR(39) NOT NULL REFERENCES profiles.profiles(login) ON DELETE CASCADE,
    repository_id  VARCHAR(100) NOT NULL REFERENCES github.repositories(id) ON DELETE CASCADE,
    relation       VARCHAR(10) NOT NULL CHECK (relation IN ('starred', 'owned', 'watching')),
    interacted_at  TIMESTAMPTZ,
    PRIMARY KEY (login, repository_id, relation)
);

-- « Qui a aimé ce repo ? » (collaborative filtering)
CREATE INDEX IF NOT EXISTS idx_profiles_profile_repos_repo ON profiles.profile_repos (repository_id);
