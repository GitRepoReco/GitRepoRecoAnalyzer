"""End-to-end test on a real PostgreSQL + pgvector (skipped if POSTGRES_HOST is not defined).

The database is prepared by the real GitRepoSetup flow (see dbsetup.py); the analyzer connects to it with the limited role
created by setup/init-users/40_analyzer_user.py (test administrator account: SEED_POSTGRES_USER / PASSWORD).
CI: pgvector/pgvector:pg16 service. Locally:
  POSTGRES_HOST=localhost POSTGRES_DB=... POSTGRES_USER=gitAnalyzer POSTGRES_PASSWORD=x \
  SEED_POSTGRES_USER=postgres SEED_POSTGRES_PASSWORD=... ANALYZER_TEST_DESTROY_DB=1 pytest tests/test_integration.py
The test DESTROYS the github, monitoring, embedding and analyzer schemas of the targeted database: never run it on the real database.
"""
import os

import pytest

if not os.getenv("POSTGRES_HOST") or os.getenv("ANALYZER_TEST_DESTROY_DB") != "1":
    pytest.skip("define POSTGRES_HOST and ANALYZER_TEST_DESTROY_DB=1 (DISPOSABLE database only)", allow_module_level=True)

import seed_synthetic as seed                                  # noqa: E402  (tools/)
from database.connection import get_connection                 # noqa: E402
from database.results import load_active_baseline              # noqa: E402
import dbsetup                                                 # noqa: E402
from services.analyzer_service import run_analysis             # noqa: E402
from services.baseline_service import InsufficientData, build_baseline  # noqa: E402


@pytest.fixture(scope="module")
def db():
    admin = seed.connect()
    dbsetup.reset(admin, n_base=3000)                          # real GitRepoSetup flow + our 2 files
    yield admin
    admin.close()


def _fresh_window(admin, scenario, n):
    with admin.cursor() as cur:
        cur.execute("DELETE FROM github.readmes WHERE repository_id LIKE 'R_w%'")
        cur.execute("DELETE FROM github.repositories WHERE id LIKE 'R_w%'")
    admin.commit()
    seed.generate(admin, n, f"w{scenario}", "window", scenario, 7, draw=1)


def _analyze():
    conn = get_connection()
    try:
        baseline, info = load_active_baseline(conn)
        run_id = run_analysis(conn, baseline, info, trigger="manual")
        with conn.cursor() as cur:
            cur.execute("SELECT status, summary FROM analyzer.runs WHERE id = %s", (run_id,))
            status, summary = cur.fetchone()
            cur.execute("SELECT scope, name, status FROM analyzer.metrics WHERE run_id = %s", (run_id,))
            metrics = {(s, n): st for s, n, st in cur.fetchall()}
        conn.commit()
        return status, summary, metrics
    finally:
        conn.close()


def test_baseline_refused_when_too_few_embeddings(db, monkeypatch):
    import config
    monkeypatch.setattr(config, "MIN_EMBEDDINGS_FOR_BASELINE", 10**9)
    conn = get_connection()
    try:
        with pytest.raises(InsufficientData):
            build_baseline(conn)
    finally:
        conn.close()


def test_build_baseline_and_empty_window_is_skipped(db):
    conn = get_connection()
    try:
        build_baseline(conn, name="t")
    finally:
        conn.close()
    status, summary, metrics = _analyze()
    assert status == "skipped" and summary["distribution_checked"] is False
    assert metrics[("quality", "embedding_coverage")] == "ok"      # the rest is still evaluated


def test_no_drift_window_raises_no_alert(db):
    _fresh_window(db, "none", 500)
    status, summary, metrics = _analyze()
    assert status == "completed" and summary["distribution_checked"] is True
    assert "alert" not in metrics.values()


def test_emerging_topic_is_detected(db):
    _fresh_window(db, "emerging", 800)
    _, summary, metrics = _analyze()
    assert summary["emerging_clusters"] >= 1
    assert metrics[("novelty", "emerging_clusters")] == "warning"
    assert metrics[("embeddings_matched", "mmd2")] == "alert"


def test_encoder_change_is_attributed_to_the_encoder(db):
    _fresh_window(db, "none", 500)
    seed.encoder_change(db, 0.15, 7)
    _, summary, metrics = _analyze()
    assert metrics[("encoder", "same_text_changed_share")] == "alert"
    assert any("Encoder modified" in note for note in summary["interpretation"])
