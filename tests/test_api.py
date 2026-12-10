"""API tests on a real PostgreSQL (same conditions and same precautions as test_integration.py):
startup on a NON-initialized database, accounts, privileges, triggering a baseline and an analysis, reading."""
import os
import time

import pytest

if not os.getenv("POSTGRES_HOST") or os.getenv("ANALYZER_TEST_DESTROY_DB") != "1":
    pytest.skip("define POSTGRES_HOST and ANALYZER_TEST_DESTROY_DB=1 (DISPOSABLE database only)", allow_module_level=True)

from fastapi.testclient import TestClient                      # noqa: E402

import auth                                                    # noqa: E402
import config as cfg                                           # noqa: E402
import dbsetup                                                 # noqa: E402
import seed_synthetic as seed                                  # noqa: E402
from main import app                                           # noqa: E402

USER, PWD = "alice_test", "a-long-password"


@pytest.fixture(scope="module")
def admin_db():
    admin = seed.connect()
    yield admin
    admin.close()


def _login(client, username, password):
    return client.post("/auth/login", json={"username": username, "password": password})


def _headers(client, username, password):
    r = _login(client, username, password)
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _wait(client, headers, job_id, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{job_id}", headers=headers).json()
        if job["status"] != "running":
            return job
        time.sleep(0.5)
    raise AssertionError("job too long")


# --- passwords and tokens (no database) --------------------------------------------------------------------------

def test_password_hash_roundtrip_and_rejects_tampering():
    h = auth.hash_password("a-long-password")
    assert h.startswith("scrypt$") and "a-long-password" not in h
    assert auth.verify_password("a-long-password", h)
    assert not auth.verify_password("a-long-password-LONG", h)
    assert not auth.verify_password("x", "scrypt$garbage")
    assert not auth.verify_password("x", "bcrypt$12$abc$def$ghi$jkl")
    assert auth.hash_password("a-long-password") != h            # random salt per account


def test_token_roundtrip_and_expiry(monkeypatch):
    monkeypatch.setattr(auth, "_secret", "unit-test-secret-unit-test-secret-0123456789")
    token, _ = auth.create_token(7, "bob")
    assert auth.decode_token(token)["sub"] == "7"
    with pytest.raises(auth.AuthError):
        auth.decode_token(token + "x")
    monkeypatch.setattr(cfg, "TOKEN_TTL_SECONDS", -10)
    expired, _ = auth.create_token(7, "bob")
    with pytest.raises(auth.AuthError):
        auth.decode_token(expired)


# --- GitHub profiles: parsing of the entered login (no database) -----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Pixis-py", "pixis-py"), ("  @Meo-Pill ", "meo-pill"), ("github.com/Ge0mega", "ge0mega"),
    ("https://github.com/Pixis-py", "pixis-py"), ("https://github.com/Pixis-py/", "pixis-py"),
    ("http://www.github.com/Pixis-py?tab=repositories", "pixis-py"), ("https://github.com/Pixis-py/some-repo", "pixis-py"),
    ("a", "a"), ("octo_cat", "octo_cat"),
])
def test_parse_login_accepts_names_and_links(text, expected):
    from database import profiles
    assert profiles.parse_login(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "-bad", "not a login!", "https://gitlab.com/someone", "a/b", "x" * 40, "@", "https://github.com/"])
def test_parse_login_rejects_the_rest(text):
    from database import profiles
    with pytest.raises(profiles.InvalidLogin):
        profiles.parse_login(text)


# --- non-initialized database: the service must hold up and explain -----------------------------------------------------

def test_service_survives_database_without_analyzer_setup(admin_db):
    """GitRepoSetup not yet updated: the account connects but has no privileges and the analyzer schema does not exist."""
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0, with_analyzer=False)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["analysis_ready"] is False
        st = client.get("/status").json()
        assert st["database"]["analysis_ready"] is False and st["database"]["auth_ready"] is False
        assert any("analyzer.runs" in p for p in st["database"]["problems"]["store"])
        r = client.get("/drift/latest")
        assert r.status_code == 503 and "GitRepoSetup" in r.json()["detail"] or "initialis" in r.json()["detail"]
        assert client.post("/auth/register", json={"username": USER, "password": PWD}).status_code == 503
        assert client.post("/auth/login", json={"username": USER, "password": PWD}).status_code == 503
        assert client.post("/analyze").status_code == 401
    with admin_db.cursor() as cur:                                  # and the analyzer created nothing by itself
        cur.execute("SELECT count(*) FROM information_schema.schemata WHERE schema_name = 'analyzer'")
        assert cur.fetchone()[0] == 0


# --- initialized database ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client(admin_db):
    auth._secret = None                                             # the secret is (re)generated in the fresh database
    dbsetup.reset(admin_db, n_base=3000)
    with TestClient(app) as c:
        yield c


def test_register_validation_and_duplicates(client):
    assert client.post("/auth/register", json={"username": USER, "password": "court"}).status_code == 422
    assert client.post("/auth/register", json={"username": "a b!", "password": PWD}).status_code == 422
    r = client.post("/auth/register", json={"username": USER, "password": PWD})
    assert r.status_code == 201 and r.json()["role"] == "viewer"
    assert client.post("/auth/register", json={"username": USER.upper(), "password": PWD}).status_code == 409


def test_login_failures_and_lockout(client):
    assert _login(client, "unknown_xyz", PWD).status_code == 401              # nonexistent account: same response
    for _ in range(3):                                                        # LOGIN_MAX_FAILURES=3 (conftest)
        assert _login(client, USER, "wrong-password").status_code == 401
    assert _login(client, USER, PWD).status_code == 429             # 3 failures: locked, even with the right password
    auth._failures.clear()
    assert _login(client, USER, PWD).status_code == 200


def test_password_is_not_stored_in_clear(client, admin_db):
    with admin_db.cursor() as cur:
        cur.execute("SELECT password_hash FROM analyzer.users WHERE username = %s", (USER,))
        stored = cur.fetchone()[0]
    assert PWD not in stored and stored.startswith("scrypt$")


def test_roles_and_tokens_are_enforced(client):
    viewer = _headers(client, USER, PWD)
    assert client.get("/auth/me", headers=viewer).json()["role"] == "viewer"
    assert client.post("/analyze").status_code == 401
    assert client.post("/analyze", headers=viewer).status_code == 403
    assert client.post("/baseline", headers=viewer).status_code == 403
    assert client.get("/jobs").status_code == 401
    assert client.get("/jobs", headers={"Authorization": "Bearer nimportequoi"}).status_code == 401


def test_admin_account_is_bootstrapped_from_env(client):
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    assert client.get("/auth/me", headers=headers).json()["role"] == "admin"


def test_read_routes_are_empty_before_any_run(client):
    assert client.get("/drift/latest").status_code == 404
    assert client.get("/drift/history").json()["count"] == 0
    assert client.get("/status").json()["baseline"] is None


def test_analysis_refused_without_baseline(client):
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    r = client.post("/analyze", headers=headers)
    assert r.status_code == 202
    job = _wait(client, headers, r.json()["id"])
    assert job["status"] == "refused" and "baseline" in job["message"].lower()


def test_baseline_refused_while_encoder_is_still_running(client, admin_db):
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    with admin_db.cursor() as cur:                       # 4000 more repos WITHOUT an embedding: corpus encoded at ~43%
        cur.execute("INSERT INTO github.repositories (id, name, full_name) "
                    "SELECT 'R_noemb' || i, 'n' || i, 'x/n' || i FROM generate_series(1, 4000) i")
    admin_db.commit()
    try:
        job = _wait(client, headers, client.post("/baseline", json={}, headers=headers).json()["id"])
        assert job["status"] == "refused" and "encoder has not finished" in job["message"]
        assert client.get("/status").json()["baseline"] is None
        forced = _wait(client, headers, client.post("/baseline", json={"force": True, "name": "forced"},
                                                    headers=headers).json()["id"])
        assert forced["status"] == "completed"
    finally:
        with admin_db.cursor() as cur:
            cur.execute("DELETE FROM github.repositories WHERE id LIKE 'R_noemb%'")
            cur.execute("DELETE FROM analyzer.runs; DELETE FROM analyzer.baselines; "
                        "DELETE FROM analyzer.seen")
        admin_db.commit()


def test_baseline_then_analysis_end_to_end(client, admin_db):
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    r = client.post("/baseline", json={"name": "test"}, headers=headers)
    assert r.status_code == 202
    assert client.post("/analyze", headers=headers).status_code == 409        # one task at a time
    job = _wait(client, headers, r.json()["id"])
    assert job["status"] == "completed", job

    seed.generate(admin_db, 500, "wapi", "window", "none", 7, draw=1)         # 500 newly encoded repos
    r = client.post("/analyze", headers=headers)
    job = _wait(client, headers, r.json()["id"])
    assert job["status"] == "completed" and job["run_id"], job

    latest = client.get("/drift/latest").json()
    assert latest["id"] == job["run_id"] and latest["status"] == "completed"
    assert latest["window_axis"] == "first_seen" and latest["n_window"] == 500
    assert latest["summary"]["overall"] in ("ok", "warning", "alert")
    assert len(latest["metrics"]) > 15 and "artifacts" not in latest
    assert all(isinstance(m["status"], str) for m in latest["metrics"])
    assert client.get(f"/drift/runs/{latest['id']}").json()["id"] == latest["id"]
    assert client.get("/drift/runs/999999").status_code == 404

    hist = client.get("/drift/history?limit=5").json()
    assert hist["count"] >= 1 and hist["items"][0]["id"] == latest["id"]
    m = latest["metrics"][0]
    mh = client.get(f"/drift/metrics/{m['scope']}/{m['name']}").json()
    assert mh["count"] >= 1
    assert client.get("/drift/baselines").json()["items"][0]["is_active"] is True
    st = client.get("/status").json()
    assert st["baseline"]["name"] == "test" and st["seen"]["since_baseline"] == 500 and st["current_job"] is None


def test_projection_end_to_end(client, admin_db):
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    viewer = _headers(client, USER, PWD)
    assert client.get("/viz/status").json()["ready"] is True and client.get("/viz/status").json()["projection"] is None
    assert client.get("/viz/points").status_code == 404 and client.get("/viz/clusters").status_code == 404
    assert client.post("/viz/projection").status_code == 401
    assert client.post("/viz/projection", headers=viewer).status_code == 403

    r = client.post("/viz/projection", headers=headers)
    assert r.status_code == 202 and r.json()["kind"] == "projection"
    job = _wait(client, headers, r.json()["id"], timeout=300)
    assert job["status"] == "completed", job

    st = client.get("/viz/status").json()["projection"]
    assert st["n_points"] >= 3000 and st["n_components"] == 2 and st["n_clusters"] > 1
    pts = client.get("/viz/points")
    assert pts.status_code == 200 and pts.headers["content-encoding"] == "gzip"
    d = pts.json()
    n = d["n"]
    assert n == st["n_points"] and all(len(d[k]) == n for k in ("ids", "x", "y", "cluster", "stars", "lang", "year"))
    assert len(set(d["ids"])) == n and "z" not in d and d["dims"] == 2
    assert client.get("/viz/points", headers={"If-None-Match": pts.headers["etag"]}).status_code == 304
    names = client.get("/viz/names").json()["names"]
    assert len(names) == n and all(isinstance(x, str) and x for x in names[:50])
    c = client.get("/viz/clusters").json()
    assert c["dims"] == 2 and c["n_points"] == n and sum(k["n"] for k in c["clusters"]) == n
    assert all({"cluster", "x", "y", "label", "n", "short", "keywords", "examples"} <= set(k) for k in c["clusters"])
    labels = [k["label"] for k in c["clusters"]]
    assert len(set(labels)) == len(labels) and all(k["label"] and not k["label"].startswith("cluster ") for k in c["clusters"])
    assert all(len(k["examples"]) >= 1 for k in c["clusters"])
    assert "other" in c["languages"] and max(d["lang"]) < len(c["languages"])

    # the same job also computed the 3D projection (same points, same clusters and names, a z coordinate)
    both = client.get("/viz/status").json()
    assert set(both["projections"]) == {"2", "3"} and both["projection"]["n_components"] == 2
    assert both["projections"]["3"]["n_points"] == n
    p3 = client.get("/viz/points?dims=3")
    assert p3.status_code == 200 and p3.headers["etag"] != pts.headers["etag"]
    d3 = p3.json()
    assert d3["dims"] == 3 and d3["ids"] == d["ids"] and len(d3["z"]) == n and d3["cluster"] == d["cluster"]
    assert client.get("/viz/names?dims=3").json()["names"] == names
    c3 = client.get("/viz/clusters?dims=3").json()
    assert c3["dims"] == 3 and all("z" in k for k in c3["clusters"]) and [k["label"] for k in c3["clusters"]] == labels
    assert client.get("/viz/points?dims=4").status_code == 422
    assert client.get("/viz/points?dims=2").json()["ids"] == d["ids"] and client.get("/viz/clusters?dims=2").json()["dims"] == 2

    for _ in range(cfg.PROJECTION_KEEP + 1):                                  # only the latest projections are kept
        job = _wait(client, headers, client.post("/viz/projection", headers=headers).json()["id"], timeout=300)
        assert job["status"] == "completed", job
    with admin_db.cursor() as cur:
        cur.execute("SELECT n_components, count(*) FROM analyzer.projections GROUP BY 1 ORDER BY 1")
        assert cur.fetchall() == [(2, cfg.PROJECTION_KEEP), (3, cfg.PROJECTION_KEEP)]      # KEEP of each dimension
        cur.execute("SELECT count(*) FROM analyzer.projection_points p WHERE NOT EXISTS "
                    "(SELECT 1 FROM analyzer.projections j WHERE j.id = p.projection_id)")
        assert cur.fetchone()[0] == 0                                         # no orphan points


def test_profile_request_flow(client, admin_db):
    admin = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    viewer = _headers(client, USER, PWD)
    assert client.get("/status").json()["database"]["profiles_ready"] is True
    assert client.post("/profiles", json={"login": "Pixis-py"}).status_code == 401           # an account is required
    assert client.post("/profiles", json={"login": "Pixis-py"}, headers=viewer).status_code == 403   # ... administrator required
    assert client.post("/profiles", json={"login": "not a login!"}, headers=admin).status_code == 422
    assert client.post("/profiles", json={"login": "https://gitlab.com/x"}, headers=admin).status_code == 422
    assert client.get("/profiles/pixis-py").status_code == 404                              # nothing for now
    assert client.get("/profiles/bad%20login").status_code == 422

    r = client.post("/profiles", json={"login": "https://github.com/Pixis-Py/?tab=stars"}, headers=admin)
    assert r.status_code == 202
    body = r.json()
    assert body["login"] == "pixis-py" and body["created"] is True
    req = body["request"]
    assert req["status"] == "pending" and req["max_repos"] == cfg.PROFILE_MAX_REPOS and req["requested_by"] == cfg.ADMIN_USERNAME
    again = client.post("/profiles", json={"login": "@PIXIS-PY"}, headers=admin).json()      # no duplicate
    assert again["created"] is False and again["request"]["id"] == req["id"]

    st = client.get("/profiles/pixis-py").json()                                            # public read (PUBLIC_READ)
    assert st["profile"] is None and st["repos"] is None and st["request"]["status"] == "pending"
    assert [x["login"] for x in client.get("/profiles").json()["active_requests"]] == ["pixis-py"]

    # What the collector does: takes the request, writes the repos and the link, finishes it
    with admin_db.cursor() as cur:
        cur.execute("SELECT id FROM github.repositories ORDER BY id LIMIT 5")
        ids = [row[0] for row in cur.fetchall()]
        cur.execute("UPDATE profiles.requests SET status = 'done', n_repos = 5, finished_at = now() WHERE id = %s", (req["id"],))
        cur.execute("INSERT INTO profiles.profiles (login, display_name, request_id) VALUES ('pixis-py', 'Maelig', %s)", (req["id"],))
        for i, rid in enumerate(ids):
            cur.execute("INSERT INTO profiles.profile_repos (login, repository_id, relation) VALUES ('pixis-py', %s, %s)",
                        (rid, "starred" if i < 3 else "owned"))
    admin_db.commit()
    done = client.get("/profiles/Pixis-Py").json()
    assert done["request"]["status"] == "done" and done["profile"]["display_name"] == "Maelig"
    assert done["repos"] == {"starred": 3, "owned": 2, "watching": 0, "total": 5}
    listing = client.get("/profiles").json()
    assert listing["items"][0]["login"] == "pixis-py" and listing["items"][0]["n_repos"] == 5 and listing["active_requests"] == []

    # Re-synchronization possible once the previous one is finished: new request
    r2 = client.post("/profiles", json={"login": "pixis-py"}, headers=admin).json()
    assert r2["created"] is True and r2["request"]["id"] > req["id"]
    assert client.get("/profiles/pixis-py").json()["request"]["id"] == r2["request"]["id"]
    with admin_db.cursor() as cur:                                                          # schema constraints
        cur.execute("UPDATE profiles.requests SET status = 'failed', message = 'x' WHERE id = %s", (r2["request"]["id"],))
    admin_db.commit()


def test_embeddings_present_at_baseline_are_never_counted_as_new(admin_db):
    with admin_db.cursor() as cur:
        cur.execute("SELECT count(*) FROM analyzer.seen WHERE initial")
        assert cur.fetchone()[0] == 3000                                      # the whole initial state is marked


def test_new_baseline_resets_the_window(client, admin_db):
    """A new baseline starts from zero: the repos that arrived under the previous one are no longer "new"."""
    headers = _headers(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    seed.generate(admin_db, 400, "wapi", "window", "none", 7, draw=2)         # arrived after the "test" baseline
    assert _wait(client, headers, client.post("/analyze", headers=headers).json()["id"])["status"] == "completed"
    assert client.get("/status").json()["seen"]["since_baseline"] >= 400

    job = _wait(client, headers, client.post("/baseline", json={"name": "second"}, headers=headers).json()["id"])
    assert job["status"] == "completed", job
    assert client.get("/status").json()["seen"]["since_baseline"] == 0       # nothing "new" anymore
    with admin_db.cursor() as cur:
        cur.execute("SELECT count(*) FROM analyzer.seen WHERE NOT initial")
        assert cur.fetchone()[0] == 0

    job = _wait(client, headers, client.post("/analyze", headers=headers).json()["id"])
    latest = client.get("/drift/latest").json()
    assert latest["baseline_name"] == "second" and (latest["n_window"] or 0) == 0   # empty window, no false drift
    assert latest["status"] == "skipped", latest["status"]


def test_cors_preflight_and_headers(client):
    ok = client.options("/analyze", headers={"Origin": "https://reporeco.duckdns.org",
                                             "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "authorization,content-type"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "https://reporeco.duckdns.org"
    bad = client.options("/analyze", headers={"Origin": "https://evil.example",
                                              "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_least_privilege_of_the_analyzer_role(client):
    """The role created by 40_analyzer_user.py reads github and embedding, only writes to analyzer, does no DDL."""
    from psycopg2 import errors
    from database.connection import get_connection

    def denied(statement):
        conn = get_connection("job")
        try:
            with conn.cursor() as cur:
                try:
                    cur.execute(statement)
                except errors.InsufficientPrivilege:
                    return True
            return False
        finally:
            conn.rollback()
            conn.close()

    assert denied("SELECT * FROM monitoring.rate_limit_usage LIMIT 1")
    assert denied("INSERT INTO monitoring.rate_limit_usage (cost) VALUES (1)")
    assert denied("INSERT INTO github.repositories (id, name, full_name) VALUES ('x', 'x', 'x/x')")
    assert denied("UPDATE github.repositories SET stars = 0")
    assert denied("DELETE FROM embedding.repo_embeddings")
    assert denied("UPDATE embedding.repo_embeddings SET model_name = 'x'")
    assert denied("CREATE TABLE analyzer.intruder (id int)")
    assert denied("CREATE TABLE public.intruder (id int)")
    assert denied("ALTER TABLE analyzer.runs ADD COLUMN x int")
    assert denied("DROP TABLE analyzer.runs")
    # profiles: GitRepoSetup privileges granted on the whole schema (SELECT, INSERT, UPDATE), never delete or DDL
    assert denied("DELETE FROM profiles.requests")
    assert denied("DELETE FROM profiles.profile_repos")
    assert denied("CREATE TABLE profiles.intruder (id int)")
    assert not denied("INSERT INTO profiles.requests (login) VALUES ('privilege-check')")      # cancelled by the rollback
    assert not denied("SELECT count(*) FROM profiles.profile_repos")
    assert not denied("SELECT count(*) FROM github.repositories")
    assert not denied("SELECT count(*) FROM embedding.repo_embeddings")
    assert not denied("SELECT count(*) FROM analyzer.runs")


def test_gitreposetup_can_be_rerun_without_loss(client, admin_db):
    """gitreporeco-setup runs at each start of the stack: our two files must be idempotent."""
    with admin_db.cursor() as cur:
        cur.execute("SELECT count(*) FROM analyzer.users")
        before = cur.fetchone()[0]
    dbsetup.run_gitreposetup(with_analyzer=True)
    dbsetup.run_gitreposetup(with_analyzer=True)
    with admin_db.cursor() as cur:
        cur.execute("SELECT count(*) FROM analyzer.users")
        assert cur.fetchone()[0] == before > 0
    assert client.get("/status").json()["database"]["analysis_ready"] is True
    assert _login(client, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD).status_code == 200


def test_secret_is_generated_once_and_survives_restarts(admin_db, monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_SECRET", "")
    monkeypatch.setattr(cfg, "ADMIN_USERNAME", "")
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0)
    with TestClient(app) as first:
        assert first.post("/auth/register", json={"username": USER, "password": PWD}).status_code == 201
        token = _login(first, USER, PWD).json()["access_token"]
    first_secret = auth._secret
    assert first_secret and len(first_secret) >= 32
    auth._secret = None                                             # service restart
    with TestClient(app) as second:
        assert auth._secret == first_secret                          # re-read from analyzer.settings
        assert second.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_first_account_becomes_admin_when_no_admin_is_configured(admin_db, monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_SECRET", "")
    monkeypatch.setattr(cfg, "ADMIN_USERNAME", "")
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0)
    with TestClient(app) as c:
        assert c.post("/auth/register", json={"username": "first_account", "password": PWD}).json()["role"] == "admin"
        assert c.post("/auth/register", json={"username": "second_account", "password": PWD}).json()["role"] == "viewer"
        assert c.post("/auth/register", json={"username": "third_account", "password": PWD}).json()["role"] == "viewer"


def test_configured_admin_prevents_first_come_admin(admin_db, monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_SECRET", "x" * 40)               # secret provided by the environment
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0)
    with TestClient(app) as c:
        assert auth._secret == "x" * 40
        assert c.post("/auth/register", json={"username": USER, "password": PWD}).json()["role"] == "viewer"
        assert _login(c, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD).status_code == 200


def test_private_read_mode(client, monkeypatch):
    monkeypatch.setattr(cfg, "PUBLIC_READ", False)
    assert client.get("/drift/latest").status_code == 401
    assert client.get("/drift/latest", headers=_headers(client, USER, PWD)).status_code in (200, 404)   # allowed (404: database emptied by a previous test)


def test_registration_tokens_set_the_role(admin_db, monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_SECRET", "x" * 40)
    monkeypatch.setattr(cfg, "REGISTRATION_TOKENS_ADMIN", ["TokAdmin"])
    monkeypatch.setattr(cfg, "REGISTRATION_TOKENS_VIEWER", ["TokView", "TokView2"])
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0)
    with TestClient(app) as c:
        def reg(name, token):
            body = {"username": name, "password": PWD}
            if token is not None:
                body["token"] = token
            return c.post("/auth/register", json=body)
        assert reg("no_token", None).status_code == 403
        assert reg("wrong", "nope").status_code == 403
        assert reg("viewer_one", "TokView").json()["role"] == "viewer"      # the first account is NOT admin by default
        assert reg("viewer_two", "TokView2").json()["role"] == "viewer"
        assert reg("admin_one", "TokAdmin").json()["role"] == "admin"
        assert reg("admin_two", "TokAdmin").json()["role"] == "admin"      # several admins possible


def test_projection_refused_without_baseline(admin_db):
    """Without an active baseline, the projection is cleanly refused (no PCA) and leaves nothing in the database."""
    dbsetup.reset(admin_db, n_base=400)
    import jobs
    job = jobs.start_projection(wait=True)
    assert job["status"] == "refused" and "baseline" in job["message"]
    with admin_db.cursor() as cur:
        cur.execute("SELECT count(*) FROM analyzer.projections")
        assert cur.fetchone()[0] == 0


def test_visualization_tables_are_optional_for_the_rest_of_the_service(admin_db):
    """Analyzer deployed BEFORE the GitRepoSetup update (05_schema_analyzer_viz.sql absent): drift and accounts
    work as before; only the visualization reports what is missing."""
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0, with_viz=False)
    with TestClient(app) as c:
        assert c.get("/health").json()["analysis_ready"] is True
        st = c.get("/status").json()["database"]
        assert st["analysis_ready"] is True and st["auth_ready"] is True
        v = c.get("/viz/status").json()
        assert v["ready"] is False and any("analyzer.projections" in p for p in v["problems"])
        assert c.get("/viz/points").status_code == 503
        admin = _headers(c, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
        r = c.post("/viz/projection", headers=admin)
        assert r.status_code == 409 and "05_schema_analyzer_viz.sql" in r.json()["detail"]["message"]
        assert c.get("/drift/latest").status_code == 404                    # drift, for its part, answers normally


def test_profile_tables_are_optional_for_the_rest_of_the_service(admin_db):
    """Analyzer deployed BEFORE the GitRepoSetup update (05_schema_profiles.sql absent): drift, accounts and
    visualization work as before; only the profiles report what is missing."""
    auth._secret = None
    dbsetup.reset(admin_db, n_base=0, with_profiles=False)
    with TestClient(app) as c:
        assert c.get("/health").json()["analysis_ready"] is True
        st = c.get("/status").json()["database"]
        assert st["analysis_ready"] is True and st["auth_ready"] is True and st["profiles_ready"] is False
        assert any("profiles" in p for p in st["problems"]["profiles"])
        assert c.get("/viz/status").json()["ready"] is True
        admin = _headers(c, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
        r = c.post("/profiles", json={"login": "pixis-py"}, headers=admin)
        assert r.status_code == 409 and "05_schema_profiles.sql" in r.json()["detail"]["message"]
        assert c.get("/profiles/pixis-py").status_code == 503                       # table missing: clear message, no crash
        assert c.get("/drift/latest").status_code == 404
