import os

from _role_utils import ensure_login_role, grant_db_connect, revoke_all_schemas, grant_schema_read_only, grant_schema_dml, grant_schema_read_insert

ANALYZER_DB_USER = os.getenv("ANALYZER_DB_USER", "github_analyzer")
ANALYZER_DB_PASSWORD = os.getenv("ANALYZER_DB_PASSWORD", "analyzer_password_change_me")
POSTGRES_DB = os.getenv("POSTGRES_DB", "github_data")


def apply(conn) -> None:
    """Crée et configure l'utilisateur de l'analyseur de dérive (GitRepoAnalyzer).

    Lecture seule sur les données collectées et les embeddings, lecture/écriture sur son propre schéma `analyzer`
    (créé par 04_schema_analyzer.sql). Aucun droit DDL, aucun accès à `monitoring` ni à `public`.
    Schéma `profiles` (06_schema_profiles.sql) : lecture + création de demandes, sans DELETE.
    """
    with conn.cursor() as cur:
        ensure_login_role(cur, ANALYZER_DB_USER, ANALYZER_DB_PASSWORD)
        grant_db_connect(cur, POSTGRES_DB, ANALYZER_DB_USER)
        revoke_all_schemas(cur, ANALYZER_DB_USER)
        grant_schema_read_only(cur, "github", ANALYZER_DB_USER)
        grant_schema_read_only(cur, "embedding", ANALYZER_DB_USER)
        grant_schema_dml(cur, "analyzer", ANALYZER_DB_USER)
        # Profils : crée les demandes saisies par un admin et lit leur état (le collecteur les traite)
        grant_schema_read_insert(cur, "profiles", ANALYZER_DB_USER)