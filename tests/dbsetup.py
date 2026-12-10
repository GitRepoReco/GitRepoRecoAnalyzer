"""Prepares a DISPOSABLE database by running the REAL GitRepoSetup flow (tests/vendor_setup = copy of its app/ folder),
to which the analyzer's two files are added (setup/init-scripts/04_schema_analyzer.sql and
setup/init-users/40_analyzer_user.py). This tests the collector's real DDL, the real roles (gitCollector, gitReader,
gitEmbder, mixed case included) and the analyzer's privileges as they will be in production.

The analyzer connects with POSTGRES_USER / POSTGRES_PASSWORD (its limited account); SEED_POSTGRES_USER / PASSWORD are
the test database administrator. NEVER point these tests at a real database: they destroy the schemas.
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
SCHEMAS = ("profiles", "github", "monitoring", "embedding", "analyzer")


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


def _grant_profiles_to_vendor_roles(app: Path) -> None:
    """GitRepoSetup (prod) added the `profiles` schema to the collector and reader role scripts: these
    two lines are reproduced on the test copy (vendor_setup), which predates it."""
    patches = {
        "10_collector_user.py": ('grant_schema_dml(cur, "monitoring", COLLECTOR_DB_USER)',
                                 'grant_schema_dml(cur, "profiles", COLLECTOR_DB_USER)'),
        "20_reader_user.py": ('grant_schema_read_only(cur, "embedding", READER_DB_USER)',
                              'grant_schema_read_only(cur, "profiles", READER_DB_USER)'),
    }
    for name, (anchor, line) in patches.items():
        path = app / "init-users" / name
        text = path.read_text(encoding="utf-8")
        assert anchor in text, f"{name}: anchor line not found in vendor_setup"
        path.write_text(text.replace(anchor, anchor + "\n        " + line, 1), encoding="utf-8")


def run_gitreposetup(with_analyzer: bool = True, with_viz: bool = True, with_profiles: bool = True) -> subprocess.CompletedProcess:
    """Runs init_db.py (GitRepoSetup's) in a temporary folder containing our two files."""
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        shutil.copytree(VENDOR_APP, app)
        if with_analyzer:
            for name in ("04_schema_analyzer.sql", "05_schema_analyzer_viz.sql")[:2 if with_viz else 1]:
                shutil.copy(ROOT / "setup" / "init-scripts" / name, app / "init-scripts")
            shutil.copy(ROOT / "setup" / "init-users" / "40_analyzer_user.py", app / "init-users")
            if not with_profiles:         # Setup from before profiles: the role script does not know this schema yet
                path = app / "init-users" / "40_analyzer_user.py"
                path.write_text("".join(l for l in path.read_text(encoding="utf-8").splitlines(True) if '"profiles"' not in l),
                                encoding="utf-8")
            if with_profiles:
                shutil.copy(ROOT / "setup" / "init-scripts" / "05_schema_profiles.sql", app / "init-scripts")
                _grant_profiles_to_vendor_roles(app)
        result = subprocess.run([sys.executable, "-I", str(app / "init_db.py")], env=_setup_env(),
                                capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"init_db.py failed:\n{result.stdout}\n{result.stderr}")
    return result


def reset(admin, n_base: int = 0, with_analyzer: bool = True, with_viz: bool = True, with_profiles: bool = True) -> None:
    with admin.cursor() as cur:
        for schema in SCHEMAS:
            cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
    admin.commit()
    run_gitreposetup(with_analyzer, with_viz, with_profiles)
    if not with_analyzer:
        # An account exists but has no privileges on the database (GitRepoSetup not yet updated)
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
        # The real DDL is vector(768); the tests work in reduced dimension (EMBEDDING_DIM, empty table here)
        cur.execute(sql.SQL("ALTER TABLE {}.{} ALTER COLUMN embedding TYPE vector({})").format(
            *map(sql.Identifier, seed.TABLE.split(".")), sql.SQL(str(seed.DIM))))
    admin.commit()
    if n_base:
        seed.generate(admin, n_base, "b", "base", "none", 7)
