import os

from _role_utils import ensure_login_role, grant_db_connect, revoke_all_schemas, grant_schema_read_only, grant_schema_dml, grant_schema_read_insert

ANALYZER_DB_USER = os.getenv("ANALYZER_DB_USER", "github_analyzer")
ANALYZER_DB_PASSWORD = os.getenv("ANALYZER_DB_PASSWORD", "analyzer_password_change_me")
POSTGRES_DB = os.getenv("POSTGRES_DB", "github_data")


def apply(conn) -> None:
    """Creates and configures the drift analyzer's user (GitRepoAnalyzer).

    Read-only on the collected data and the embeddings, read/write on its own `analyzer` schema
    (created by 04_schema_analyzer.sql). No DDL privilege, no access to `monitoring` or `public`.
    Schema `profiles` (06_schema_profiles.sql): read + request creation, no DELETE.
    """
    with conn.cursor() as cur:
        ensure_login_role(cur, ANALYZER_DB_USER, ANALYZER_DB_PASSWORD)
        grant_db_connect(cur, POSTGRES_DB, ANALYZER_DB_USER)
        revoke_all_schemas(cur, ANALYZER_DB_USER)
        grant_schema_read_only(cur, "github", ANALYZER_DB_USER)
        grant_schema_read_only(cur, "embedding", ANALYZER_DB_USER)
        grant_schema_dml(cur, "analyzer", ANALYZER_DB_USER)
        # Profiles: creates the requests entered by an admin and reads their state (the collector processes them)
        grant_schema_read_insert(cur, "profiles", ANALYZER_DB_USER)