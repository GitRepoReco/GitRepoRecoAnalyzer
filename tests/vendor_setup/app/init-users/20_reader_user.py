import os

from _role_utils import ensure_login_role, grant_db_connect, revoke_all_schemas, grant_schema_read_only, grant_system_role

READER_DB_USER = os.getenv("READER_DB_USER", "github_reader")
READER_DB_PASSWORD = os.getenv("READER_DB_PASSWORD", "reader_password_change_me")
POSTGRES_DB = os.getenv("POSTGRES_DB", "github_data")

def apply(conn) -> None:
    """Creates and configures the reader user in the database.

    Args:
        conn: PostgreSQL database connection.
    """
    with conn.cursor() as cur:
        # Creates the reader user's role
        ensure_login_role(cur, READER_DB_USER, READER_DB_PASSWORD)

        # Grants connection to the database
        grant_db_connect(cur, POSTGRES_DB, READER_DB_USER)

        # Revokes all privileges on the existing schemas
        revoke_all_schemas(cur, READER_DB_USER)

        # Grants read-only privileges on the existing schemas
        grant_schema_read_only(cur, "github", READER_DB_USER)
        grant_schema_read_only(cur, "monitoring", READER_DB_USER)
        grant_schema_read_only(cur, "embedding", READER_DB_USER)

        # Grants access to the PostgreSQL monitoring views (pg_stat_activity, etc.)
        grant_system_role(cur, "pg_monitor", READER_DB_USER)