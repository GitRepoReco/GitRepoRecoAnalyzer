"""Vérification (jamais de DDL) de l'état de la base partagée.

L'analyseur ne crée ni ne modifie aucun objet : le schéma `analyzer` et ses tables sont créés par GitRepoSetup
(init-scripts/04_schema_analyzer.sql, qui inclut la visualisation) et `profiles` (05_schema_profiles.sql), le rôle par init-users/40_analyzer_user.py. Tant qu'ils manquent, l'API démarre et
le dit clairement dans GET /status au lieu de planter."""
import logging
from typing import Any

import psycopg2

from config import EMBEDDINGS_TABLE

logger = logging.getLogger(__name__)
DBConn = Any

# Tables lues (SELECT uniquement)
READ_TABLES = ("github.repositories", "github.readmes", EMBEDDINGS_TABLE)
# Tables écrites par l'analyseur (schéma analyzer, créé par GitRepoSetup)
STORE_TABLES = (
    "analyzer.baselines",
    "analyzer.runs",
    "analyzer.metrics",
    "analyzer.seen",
)
AUTH_TABLES = ("analyzer.users", "analyzer.settings")
# Visualisation : volontairement À PART de STORE_TABLES, pour que l'analyse de dérive ne dépende pas de ces tables (déploiement progressif)
VIZ_TABLES = ("analyzer.projections", "analyzer.projection_points")
# Profils GitHub (schéma `profiles`, créé par GitRepoSetup : 05_schema_profiles.sql) : de même À PART. L'analyseur crée les
# demandes (lecture + insertion + mise à jour, jamais de suppression) ; le collecteur les traite.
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
        if table.split(".")[0] not in usable:      # interroger une table d'un schéma sans USAGE lèverait une erreur
            problems.append(f"table inaccessible : {table} (schéma absent ou sans droit USAGE)")
            continue
        cur.execute("SELECT to_regclass(%s)", (table,))
        if _scalar(cur) is None:
            problems.append(f"table manquante : {table}")
            continue
        for privilege in privileges:
            cur.execute("SELECT has_table_privilege(current_user, %s, %s)", (table, privilege))
            if not bool(_scalar(cur)):
                problems.append(f"droit {privilege} manquant sur {table}")
        column = SEQUENCE_COLUMNS.get(table)
        if column and "INSERT" in privileges:
            cur.execute("SELECT pg_get_serial_sequence(%s, %s)", (table, column))
            sequence = _scalar(cur)
            if sequence is not None:
                cur.execute("SELECT has_sequence_privilege(current_user, %s, 'USAGE')", (sequence,))
                if not bool(_scalar(cur)):
                    problems.append(f"droit USAGE manquant sur la séquence {sequence}")
    return problems


def check_database(conn: DBConn) -> dict[str, Any]:
    """État de préparation de la base, par fonctionnalité. Lecture seule, ne lève pas d'exception métier."""
    report: dict[str, Any] = {"current_user": None, "reads": [], "store": [], "auth": [], "viz": [], "profiles": [], "schemas": []}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_user")
            report["current_user"] = _scalar(cur)
            usable: set[str] = set()
            for schema in dict.fromkeys(("github", "analyzer", EMBEDDINGS_TABLE.split(".")[0])):
                cur.execute("SELECT to_regnamespace(%s)", (schema,))
                if _scalar(cur) is None:
                    report["schemas"].append(f"schéma manquant : {schema}")
                    continue
                cur.execute("SELECT has_schema_privilege(current_user, %s, 'USAGE')", (schema,))
                if not bool(_scalar(cur)):
                    report["schemas"].append(f"droit USAGE manquant sur le schéma {schema}")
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
        report["schemas"].append(f"vérification impossible : {exc.__class__.__name__}")
    report["analysis_ready"] = not (report["schemas"] or report["reads"] or report["store"])
    report["auth_ready"] = not (report["schemas"] or report["auth"])
    report["store_ready"] = not (report["schemas"] or report["store"])
    report["viz_ready"] = report["analysis_ready"] and not report["viz"]
    report["profiles_ready"] = not report["profiles"]
    return report
