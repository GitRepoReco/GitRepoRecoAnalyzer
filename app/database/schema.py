"""Check (never any DDL) of the state of the shared database.

The analyzer neither creates nor modifies any object: the `analyzer` schema and its tables are created by GitRepoSetup
(init-scripts/04_schema_analyzer.sql, which includes the visualization) and `profiles` (05_schema_profiles.sql), the role by init-users/40_analyzer_user.py. As long as they are missing, the API starts and
says so clearly in GET /status instead of crashing."""
import logging
from typing import Any

import psycopg2

from config import EMBEDDINGS_TABLE

logger = logging.getLogger(__name__)
DBConn = Any

# Tables read (SELECT only)
READ_TABLES = ("github.repositories", "github.readmes", EMBEDDINGS_TABLE)
# Tables written by the analyzer (schema analyzer, created by GitRepoSetup)
STORE_TABLES = (
    "analyzer.baselines",
    "analyzer.runs",
    "analyzer.metrics",
    "analyzer.seen",
)
AUTH_TABLES = ("analyzer.users", "analyzer.settings")
# Visualization: deliberately SEPARATE from STORE_TABLES, so that drift analysis does not depend on these tables (progressive deployment)
VIZ_TABLES = ("analyzer.projections", "analyzer.projection_points")
# GitHub profiles (schema `profiles`, created by GitRepoSetup: 05_schema_profiles.sql): likewise SEPARATE. The analyzer creates the
# requests (read + insert + update, never delete); the collector processes them.
PROFILE_TABLES_WRITE = ("profiles.requests",)
PROFILE_TABLES_READ = ("profiles.profiles", "profiles.profile_repos")
PROFILE_PRIVILEGES = ("SELECT", "INSERT", "UPDATE")
OWN_PRIVILEGES = ("SELECT", "INSERT", "UPDATE", "DELETE")
SEQUENCE_COLUMNS = {
    "analyzer.baselines": "id",
    "analyzer.runs": "id",
    "analyzer.users": "id",
    "analyzer.projections": "id",
    "profiles.requests": "id",
}


def _scalar(cur) -> Any:
    row = cur.fetchone()
    return None if row is None else row[0]


def _check_tables(cur, tables: tuple[str, ...], privileges: tuple[str, ...], usable: set[str]) -> list[str]:
    problems: list[str] = []
    for table in tables:
        if table.split(".")[0] not in usable:      # querying a table of a schema without USAGE would raise an error
            problems.append(f"table inaccessible: {table} (schema missing or without USAGE privilege)")
            continue
        cur.execute("SELECT to_regclass(%s)", (table,))
        if _scalar(cur) is None:
            problems.append(f"table missing: {table}")
            continue
        for privilege in privileges:
            cur.execute("SELECT has_table_privilege(current_user, %s, %s)", (table, privilege))
            if not bool(_scalar(cur)):
                problems.append(f"{privilege} privilege missing on {table}")
        column = SEQUENCE_COLUMNS.get(table)
        if column and "INSERT" in privileges:
            cur.execute("SELECT pg_get_serial_sequence(%s, %s)", (table, column))
            sequence = _scalar(cur)
            if sequence is not None:
                cur.execute("SELECT has_sequence_privilege(current_user, %s, 'USAGE')", (sequence,))
                if not bool(_scalar(cur)):
                    problems.append(f"USAGE privilege missing on sequence {sequence}")
    return problems


def check_database(conn: DBConn) -> dict[str, Any]:
    """Readiness state of the database, per feature. Read-only, raises no business exception."""
    report: dict[str, Any] = {"current_user": None, "reads": [], "store": [], "auth": [], "viz": [], "profiles": [], "schemas": []}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_user")
            report["current_user"] = _scalar(cur)
            usable: set[str] = set()
            for schema in dict.fromkeys(("github", "analyzer", EMBEDDINGS_TABLE.split(".")[0])):
                cur.execute("SELECT to_regnamespace(%s)", (schema,))
                if _scalar(cur) is None:
                    report["schemas"].append(f"schema missing: {schema}")
                    continue
                cur.execute("SELECT has_schema_privilege(current_user, %s, 'USAGE')", (schema,))
                if not bool(_scalar(cur)):
                    report["schemas"].append(f"USAGE privilege missing on schema {schema}")
                    continue
                usable.add(schema)
            report["reads"] = _check_tables(cur, READ_TABLES, ("SELECT",), usable)
            report["store"] = _check_tables(cur, STORE_TABLES, OWN_PRIVILEGES, usable)
            report["auth"] = _check_tables(cur, AUTH_TABLES, OWN_PRIVILEGES, usable)
            report["viz"] = _check_tables(cur, VIZ_TABLES, OWN_PRIVILEGES, usable)
            cur.execute("SELECT to_regnamespace('profiles')")
            if _scalar(cur) is None:
                report["profiles"].append("schema missing: profiles")
            else:
                cur.execute("SELECT has_schema_privilege(current_user, 'profiles', 'USAGE')")
                if not bool(_scalar(cur)):
                    report["profiles"].append("missing USAGE privilege on schema profiles")
                else:
                    report["profiles"] += _check_tables(cur, PROFILE_TABLES_WRITE, PROFILE_PRIVILEGES, {"profiles"})
                    report["profiles"] += _check_tables(cur, PROFILE_TABLES_READ, ("SELECT",), {"profiles"})
        conn.commit()
    except psycopg2.Error as exc:
        conn.rollback()
        report["schemas"].append(f"check impossible: {exc.__class__.__name__}")
    report["analysis_ready"] = not (report["schemas"] or report["reads"] or report["store"])
    report["auth_ready"] = not (report["schemas"] or report["auth"])
    report["store_ready"] = not (report["schemas"] or report["store"])
    report["viz_ready"] = report["analysis_ready"] and not report["viz"]
    report["profiles_ready"] = not report["profiles"]
    return report
