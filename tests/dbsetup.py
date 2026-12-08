"""Prépare une base JETABLE en exécutant le VRAI flux de GitRepoSetup (tests/vendor_setup = copie de son dossier app/),
auquel on ajoute les deux fichiers de l'analyseur (setup/init-scripts/04_schema_analyzer.sql et
setup/init-users/40_analyzer_user.py). On teste ainsi le DDL réel du collecteur, les rôles réels (gitCollector, gitReader,
gitEmbder, casse mixte comprise) et les droits de l'analyseur tels qu'ils seront en production.

L'analyseur se connecte avec POSTGRES_USER / POSTGRES_PASSWORD (son compte limité) ; SEED_POSTGRES_USER / PASSWORD sont
l'administrateur de la base de test. NE JAMAIS pointer ces tests vers une vraie base : ils détruisent les schémas.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from psycopg2 import sql

import seed_synthetic as seed

ROOT = Path(__file__).resolve().parents[1]
VENDOR_APP = Path(__file__).resolve().parent / "vendor_setup" / "app"
SCHEMAS = ("github", "monitoring", "embedding", "analyzer")


def _setup_env() -> dict:
    env = dict(os.environ)
    env.update({
        "POSTGRES_USER": os.environ.get("SEED_POSTGRES_USER", "postgres"),
        "POSTGRES_PASSWORD": os.environ.get("SEED_POSTGRES_PASSWORD", "postgres"),
        "COLLECTOR_DB_USER": "gitCollector", "COLLECTOR_DB_PASSWORD": "collector-pw",
        "READER_DB_USER": "gitReader", "READER_DB_PASSWORD": "reader-pw",
        "EMBEDER_DB_USER": "gitEmbder", "EMBEDER_DB_PASSWORD": "embeder-pw",
        "ANALYZER_DB_USER": os.environ["POSTGRES_USER"], "ANALYZER_DB_PASSWORD": os.environ["POSTGRES_PASSWORD"],
        "LOG_LEVEL": "WARNING",
    })
    return env


def run_gitreposetup(with_analyzer: bool = True, with_viz: bool = True) -> subprocess.CompletedProcess:
    """Exécute init_db.py (celui de GitRepoSetup) dans un dossier temporaire contenant nos deux fichiers."""
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        shutil.copytree(VENDOR_APP, app)
        if with_analyzer:
            for name in ("04_schema_analyzer.sql", "05_schema_analyzer_viz.sql")[:2 if with_viz else 1]:
                shutil.copy(ROOT / "setup" / "init-scripts" / name, app / "init-scripts")
            shutil.copy(ROOT / "setup" / "init-users" / "40_analyzer_user.py", app / "init-users")
        result = subprocess.run([sys.executable, "-I", str(app / "init_db.py")], env=_setup_env(),
                                capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"init_db.py a échoué :\n{result.stdout}\n{result.stderr}")
    return result


def reset(admin, n_base: int = 0, with_analyzer: bool = True, with_viz: bool = True) -> None:
    with admin.cursor() as cur:
        for schema in SCHEMAS:
            cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
    admin.commit()
    run_gitreposetup(with_analyzer, with_viz)
    if not with_analyzer:
        # Un compte existe mais n'a aucun droit sur la base (GitRepoSetup pas encore mis à jour)
        role = os.environ["POSTGRES_USER"]
        with admin.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
            if cur.fetchone() is None:
                cur.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(os.environ["POSTGRES_PASSWORD"])))
            cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                sql.Identifier(os.environ["POSTGRES_DB"]), sql.Identifier(role)))
        admin.commit()
    seed.register_vector(admin)
    with admin.cursor() as cur:
        # Le DDL réel est vector(768) ; les tests travaillent en dimension réduite (EMBEDDING_DIM, table vide ici)
        cur.execute(sql.SQL("ALTER TABLE {}.{} ALTER COLUMN embedding TYPE vector({})").format(
            *map(sql.Identifier, seed.TABLE.split(".")), sql.SQL(str(seed.DIM))))
    admin.commit()
    if n_base:
        seed.generate(admin, n_base, "b", "base", "none", 7)
