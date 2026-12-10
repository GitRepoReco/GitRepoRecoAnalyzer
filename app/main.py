"""GitRepoAnalyzer — data monitoring and data drift API of the RepoReco project (port 8000).

Same design as GitRepoAPI: FastAPI + psycopg2, one short connection per request, explicit CORS. In addition:
a scheduler (thread) that scans for new embeddings and launches the daily analysis, protected routes to
trigger it by hand, and accounts stored in the database.

Run: uvicorn main:app --host 0.0.0.0 --port 8000   (A SINGLE worker: the analysis lock is in memory)
"""
import gzip
import hmac
import json
import logging
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg2
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import auth
import config as cfg
import jobs
import scheduler
from database import profiles, read_api, results, viz
from database.connection import get_connection
from database.schema import check_database

logger = logging.getLogger("analyzer")
start_time = datetime.now(timezone.utc)
_stop = threading.Event()
_bearer = HTTPBearer(auto_error=False)


def _configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    _configure_logging()
    logger.info("=== GitRepoAnalyzer %s started (window %s over %d d, DB user '%s') ===",
                cfg.APP_VERSION, cfg.WINDOW_AXIS, cfg.WINDOW_DAYS, cfg.POSTGRES_USER)
    thread = None
    try:
        conn = get_connection("api")
        try:
            report = check_database(conn)
            if report["analysis_ready"]:
                n = read_api.reap_stale_runs(conn)
                if n:
                    logger.warning("%d run(s) interrupted by a restart closed as failed.", n)
            else:
                logger.warning("Database not ready for analysis: %s",
                               "; ".join(report["schemas"] + report["reads"] + report["store"]))
            if report["auth_ready"] and auth.init_secret(conn):
                if cfg.ADMIN_USERNAME:
                    logger.info("Administrator account %s: %s", cfg.ADMIN_USERNAME, auth.ensure_admin(conn))
                elif not auth.has_admin(conn):
                    logger.warning("No administrator: the FIRST account created via /auth/register will become one "
                                   "(or define ADMIN_USERNAME / ADMIN_PASSWORD).")
            else:
                logger.warning("Authentication unavailable, database not ready: %s",
                               "; ".join(report["schemas"] + report["auth"]))
        finally:
            conn.close()
    except Exception:                               # noqa: BLE001 — the API must start to answer the healthcheck
        logger.exception("Startup check impossible (is the database reachable?).")
    if cfg.SCHEDULER_ENABLED:
        thread = threading.Thread(target=scheduler.run_forever, args=(_stop,), name="scheduler", daemon=True)
        thread.start()
    yield
    _stop.set()
    logger.info("Service stopped.")


app = FastAPI(title="GitRepoReco Analyzer API", version=cfg.APP_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# --- database access ------------------------------------------------------------------------------------------------------

def db_unavailable(exc: Exception) -> HTTPException:
    logger.warning("Request impossible: %s", exc)
    return HTTPException(status_code=503, detail=f"Unable to query database: {exc.__class__.__name__}")


def _with_conn(fn):
    try:
        conn = get_connection("api")
    except psycopg2.Error as exc:
        raise db_unavailable(exc) from exc
    try:
        return fn(conn)
    except HTTPException:
        raise
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from None
    except psycopg2.errors.UndefinedTable:
        conn.rollback()
        raise HTTPException(status_code=503, detail="Database not initialized: apply the GitRepoSetup scripts of the setup/ folder (see GET /status).")
    except psycopg2.errors.InsufficientPrivilege:
        conn.rollback()
        raise HTTPException(status_code=503, detail="Insufficient PostgreSQL privileges for the analyzer (see GET /status).")
    except psycopg2.Error as exc:
        conn.rollback()
        raise db_unavailable(exc) from exc
    finally:
        conn.close()


# --- authentication ----------------------------------------------------------------------------------------------

def _ensure_auth() -> None:
    """503 as long as accounts are not usable; recovers by itself as soon as GitRepoSetup has created the schema."""
    if auth.enabled():
        return
    if not _with_conn(auth.init_secret):
        raise HTTPException(status_code=503, detail="Authentication unavailable: database not initialized "
                                                    "(analyzer schema created by GitRepoSetup? see GET /status).")


def _current_user(credentials: HTTPAuthorizationCredentials | None) -> dict | None:
    if credentials is None:
        return None
    _ensure_auth()
    try:
        claims = auth.decode_token(credentials.credentials)
        user_id = int(claims["sub"])
    except (auth.AuthError, ValueError) as exc:
        raise HTTPException(status_code=401, detail=getattr(exc, "message", "Invalid token."),
                            headers={"WWW-Authenticate": "Bearer"}) from None
    user = _with_conn(lambda c: auth.get_user_by_id(c, user_id))
    if user is None or not user["is_active"]:
        raise HTTPException(status_code=401, detail="Unknown or disabled account.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    user = _current_user(credentials)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_admin(user: dict = Depends(require_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrators only.")
    return user


def read_access(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict | None:
    """Read: open (PUBLIC_READ=1, default, like /monitoring of the main API) or token required."""
    if cfg.PUBLIC_READ:
        return None
    return require_user(credentials)


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=10, max_length=128)


class RegisterRequest(Credentials):
    token: str | None = Field(default=None, max_length=128)      # registration token: sets the role (see REGISTRATION_TOKEN_*)


def _role_for_token(token: str | None) -> str | None:
    """Role given by a registration token; None if registration is not subject to a token. Raises 403 if the token is invalid."""
    admin, viewer = cfg.REGISTRATION_TOKENS_ADMIN, cfg.REGISTRATION_TOKENS_VIEWER
    if not (admin or viewer):
        return None
    given = (token or "").encode()
    is_admin = any(hmac.compare_digest(given, t.encode()) for t in admin)       # no early exit: constant time
    is_viewer = any(hmac.compare_digest(given, t.encode()) for t in viewer)
    if is_admin:
        return "admin"
    if is_viewer:
        return "viewer"
    raise HTTPException(status_code=403, detail="Invalid registration token.")


class BaselineRequest(BaseModel):
    name: str | None = Field(default=None, max_length=100)
    force: bool = False        # bypass the check that the corpus is (almost) fully encoded


# --- general routes ------------------------------------------------------------------------------------------------

@app.get("/")
def read_root() -> dict[str, Any]:
    return {
        "service": "GitRepoReco Analyzer API",
        "message": "Data monitoring and data drift. See /docs, /status and /drift/latest.",
    }


@app.get("/health")
def healthcheck() -> dict[str, Any]:
    """200 if the service answers and the database is reachable. A database not yet ready (embeddings table missing...)
    is NOT an outage: the detail is in /status, and the container must not be restarted for that."""
    try:
        conn = get_connection("api")
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc.__class__.__name__}") from exc
    try:
        report = check_database(conn)
    finally:
        conn.close()
    return {
        "status": "ok",
        "uptime": str(datetime.now(timezone.utc) - start_time),
        "analysis_ready": report["analysis_ready"],
        "auth_enabled": auth.enabled(),
        "job_running": jobs.current() is not None,
    }


@app.get("/version")
def get_version() -> dict[str, str]:
    return {"version": cfg.APP_VERSION}


@app.get("/status")
def status(_: Any = Depends(read_access)) -> dict[str, Any]:
    """Detailed state: database readiness, active baseline, latest run, running task."""
    def build(conn):
        report = check_database(conn)
        out: dict[str, Any] = {
            "version": cfg.APP_VERSION,
            "database": {"user": report["current_user"], "analysis_ready": report["analysis_ready"],
                         "auth_ready": report["auth_ready"], "profiles_ready": report["profiles_ready"],
                         "problems": {"schemas": report["schemas"], "reads": report["reads"],
                                      "store": report["store"], "auth": report["auth"], "profiles": report["profiles"]}},
            "config": {"window_axis": cfg.WINDOW_AXIS, "window_days": cfg.WINDOW_DAYS,
                       "model_name": cfg.MODEL_NAME, "embeddings_table": cfg.EMBEDDINGS_TABLE,
                       "analyze_interval_s": cfg.ANALYZE_INTERVAL, "auto_baseline": cfg.AUTO_BASELINE,
                       "public_read": cfg.PUBLIC_READ, "registration_open": cfg.ALLOW_REGISTRATION},
            "auth_enabled": auth.enabled(),
            "current_job": jobs.current(),
            "baseline": None, "last_run": None, "seen": None,
        }
        if report["store_ready"]:
            baseline = results.load_active_baseline_info(conn)
            out["baseline"] = read_api.clean(baseline)
            out["seen"] = read_api.seen_stats(conn)
            hist = read_api.history(conn, 1)
            out["last_run"] = hist[0] if hist else None
        return out
    return _with_conn(build)


# --- drift results (read) -------------------------------------------------------------------------------

@app.get("/drift/latest")
def drift_latest(_: Any = Depends(read_access)) -> dict[str, Any]:
    run = _with_conn(lambda c: read_api.get_run(c))
    if run is None:
        raise HTTPException(status_code=404, detail="No drift run found")
    return run


@app.get("/drift/runs/{run_id}")
def drift_run(run_id: int, _: Any = Depends(read_access)) -> dict[str, Any]:
    run = _with_conn(lambda c: read_api.get_run(c, run_id))
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.get("/drift/history")
def drift_history(limit: int = Query(default=30, ge=1, le=365), _: Any = Depends(read_access)) -> dict[str, Any]:
    rows = _with_conn(lambda c: read_api.history(c, limit))
    return {"limit": limit, "count": len(rows), "items": rows}


@app.get("/drift/metrics/{scope}/{name}")
def drift_metric(scope: str, name: str, limit: int = Query(default=60, ge=1, le=365),
                 _: Any = Depends(read_access)) -> dict[str, Any]:
    rows = _with_conn(lambda c: read_api.metric_history(c, scope, name, limit))
    return {"scope": scope, "name": name, "count": len(rows), "items": rows}


@app.get("/drift/baselines")
def baselines(_: Any = Depends(read_access)) -> dict[str, Any]:
    rows = _with_conn(lambda c: read_api.list_baselines(c))
    return {"count": len(rows), "items": rows}


# --- triggers (administrator) -----------------------------------------------------------------------------

def _start(starter, **kwargs) -> dict:
    _ensure_auth()
    report = _with_conn(check_database)
    if not report["analysis_ready"]:
        raise HTTPException(status_code=409, detail={
            "message": "Database not ready for analysis.",
            "problems": report["schemas"] + report["reads"] + report["store"]})
    try:
        return starter(**kwargs)
    except jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@app.post("/analyze", status_code=202)
def trigger_analysis(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Starts an immediate analysis in the background (follow with GET /jobs/{id} then /drift/latest)."""
    logger.info("Manual analysis requested by %s.", admin["username"])
    return _start(jobs.start_analysis, trigger="manual")


@app.post("/baseline", status_code=202)
def trigger_baseline(body: BaselineRequest | None = None, admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Learns and activates a new baseline (to be done once the corpus is fully encoded)."""
    logger.info("New baseline requested by %s.", admin["username"])
    return _start(jobs.start_baseline, name=body.name if body else None, force=bool(body and body.force),
                  trigger="manual")


# --- visualization: UMAP projection of the embeddings -------------------------------------------------------------------

_viz_lock = threading.Lock()
_viz_cache: dict[int, dict[str, Any]] = {}          # per dimension (2 or 3)
DimsParam = Query(None, ge=2, le=3, description="2 or 3: dimension of the projection. Default: the latest 2D one (or the latest of any dimension).")


def _gz(obj: Any) -> bytes:
    return gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), 6)


def _viz_current(conn, dims: int | None = None) -> dict | None:
    """Latest projection of the dimension, with its responses already serialized and compressed (150,000 points: they are not rebuilt on each request)."""
    proj = viz.latest_projection(conn, dims if dims else 2) or (viz.latest_projection(conn) if not dims else None)
    if proj is None:
        return None
    with _viz_lock:
        cached = _viz_cache.get(proj["n_components"])
        if cached and cached.get("id") == proj["id"]:
            return cached
        rows = viz.fetch_points(conn, proj["id"])
        langs = proj["meta"].get("languages", ["other"])
        lidx = {name: i for i, name in enumerate(langs)}
        other = lidx.get("other", len(langs) - 1)
        points: dict[str, Any] = {
            "projection_id": proj["id"], "n": len(rows), "dims": proj["n_components"],
            "ids": [r[0] for r in rows], "x": [round(r[2], 3) for r in rows], "y": [round(r[3], 3) for r in rows],
            "cluster": [r[5] if r[5] is not None else -1 for r in rows], "stars": [r[6] or 0 for r in rows],
            "lang": [lidx.get(r[7], other) for r in rows], "year": [r[8] or 0 for r in rows],
        }
        if proj["n_components"] == 3:
            points["z"] = [round(r[4] or 0.0, 3) for r in rows]
        entry = {"id": proj["id"], "proj": proj, "points": _gz(points),
                 "names": _gz({"projection_id": proj["id"], "names": [r[1] for r in rows]})}
        _viz_cache[proj["n_components"]] = entry
        return entry


def _viz_response(request: Request, data: bytes, projection_id: int, kind: str) -> Response:
    etag = f'"{kind}-{projection_id}"'
    headers = {"ETag": etag, "Vary": "Accept-Encoding",
               "Cache-Control": ("public" if cfg.PUBLIC_READ else "private") + ", max-age=300"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(data, media_type="application/json", headers={**headers, "Content-Encoding": "gzip"})
    return Response(gzip.decompress(data), media_type="application/json", headers=headers)


def _viz_or_404(conn, dims: int | None = None) -> dict:
    cur = _viz_current(conn, dims)
    if cur is None:
        what = f"{dims}D " if dims else ""
        raise HTTPException(status_code=404, detail=f"No {what}projection computed: run POST /viz/projection.")
    return cur


@app.get("/viz/status")
def viz_status(_: Any = Depends(read_access)) -> dict[str, Any]:
    """Availability of the visualization: tables ready, latest projections, computation running.
    `projection` = the default one (latest 2D, else latest of any dimension); `projections` = the latest of each dimension, by "2" / "3"."""
    def build(conn):
        report = check_database(conn)
        out: dict[str, Any] = {"ready": report["viz_ready"], "problems": report["viz"], "projection": None, "projections": {},
                               "current_job": jobs.current()}
        if report["viz_ready"]:
            def summary(proj):
                meta = proj.pop("meta")
                proj.update(n_clusters=len(meta.get("clusters", [])), duration_s=meta.get("duration_s"),
                            sampled=meta.get("sampled", False))
                return read_api.clean(proj)
            for d in (2, 3):
                proj = viz.latest_projection(conn, d)
                if proj:
                    out["projections"][str(d)] = summary(proj)
            out["projection"] = out["projections"].get("2") or out["projections"].get("3")
        return out
    return _with_conn(build)


@app.get("/viz/clusters")
def viz_clusters(dims: int | None = DimsParam, _: Any = Depends(read_access)) -> dict[str, Any]:
    """Clusters of the latest projection: position, size, label (distinctive words), languages, examples."""
    def build(conn):
        cur = _viz_or_404(conn, dims)
        proj = cur["proj"]
        return {"projection_id": proj["id"], "created_at": proj["created_at"], "dims": proj["n_components"],
                "n_points": proj["n_points"], "params": proj["params"], **proj["meta"]}
    return _with_conn(build)


@app.get("/viz/points")
def viz_points(request: Request, dims: int | None = DimsParam, _: Any = Depends(read_access)) -> Response:
    """All the points of the latest projection, as columns (ids, x, y, [z], cluster, stars, lang, year), compressed."""
    def build(conn):
        cur = _viz_or_404(conn, dims)
        return _viz_response(request, cur["points"], cur["id"], "points")
    return _with_conn(build)


@app.get("/viz/names")
def viz_names(request: Request, dims: int | None = DimsParam, _: Any = Depends(read_access)) -> Response:
    """Full names (owner/repo), aligned with /viz/points of the same dimension: loaded on demand for search."""
    def build(conn):
        cur = _viz_or_404(conn, dims)
        return _viz_response(request, cur["names"], cur["id"], "names")
    return _with_conn(build)


@app.post("/viz/projection", status_code=202)
def trigger_projection(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Computes a new UMAP projection in the background (several minutes; follow with GET /jobs/{id})."""
    logger.info("Projection requested by %s.", admin["username"])
    _ensure_auth()
    report = _with_conn(check_database)
    if not report["viz_ready"]:
        raise HTTPException(status_code=409, detail={
            "message": "Visualization tables missing: apply 05_schema_analyzer_viz.sql (GitRepoSetup).",
            "problems": report["schemas"] + report["reads"] + report["store"] + report["viz"]})
    try:
        return jobs.start_projection(trigger="manual")
    except jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


# --- GitHub profiles (entry reserved for administrators) ---------------------------------------------------------

class ProfileRequest(BaseModel):
    login: str = Field(min_length=1, max_length=200, description="GitHub username, @username or profile link")


def _profile_login(text: str) -> str:
    try:
        return profiles.parse_login(text)
    except profiles.InvalidLogin as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@app.post("/profiles", status_code=202)
def request_profile(body: ProfileRequest, admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Requests the synchronization of a GitHub profile: the collector fetches its repos (starred, owned, followed), then
    the encoder vectorizes them. Follow with GET /profiles/{login}. A request already pending or running is returned as is."""
    login = _profile_login(body.login)
    _ensure_auth()
    report = _with_conn(check_database)
    if not report["profiles_ready"]:
        raise HTTPException(status_code=409, detail={
            "message": "Profile tables missing or not accessible: apply 05_schema_profiles.sql and the role scripts (GitRepoSetup).",
            "problems": report["profiles"]})
    request, created = _with_conn(lambda c: profiles.create_request(c, login, admin["username"]))
    logger.info("Profile '%s' requested by %s (%s).", login, admin["username"], "created" if created else "already running")
    return {"login": login, "created": created, "request": request}


@app.get("/profiles")
def list_profiles(limit: int = Query(default=100, ge=1, le=500), _: Any = Depends(read_access)) -> dict[str, Any]:
    """Already synchronized profiles and pending or running requests."""
    rows, active = _with_conn(lambda c: profiles.list_profiles(c, limit))
    return {"count": len(rows), "items": rows, "active_requests": active}


@app.get("/profiles/{login}")
def get_profile(login: str, _: Any = Depends(read_access)) -> dict[str, Any]:
    """State of a profile: synchronized data (number of repos per link type) and latest request."""
    key = _profile_login(login)
    found = _with_conn(lambda c: profiles.get_profile(c, key))
    if found is None:
        raise HTTPException(status_code=404, detail="Unknown profile: not synchronized and no request yet.")
    return found


@app.get("/jobs")
def list_jobs(_: dict = Depends(require_user)) -> dict[str, Any]:
    return {"current": jobs.current(), "recent": jobs.recent()}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, _: dict = Depends(require_user)) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found (the list is cleared on restart).")
    return job


# --- accounts -------------------------------------------------------------------------------------------------------

def _require_auth_enabled() -> None:
    _ensure_auth()


@app.post("/auth/register", status_code=201)
def register(body: RegisterRequest) -> dict[str, Any]:
    """Creates an account. With registration tokens configured (REGISTRATION_TOKEN_ADMIN / _VIEWER), the token sets the role.
    Without a configured token: "viewer", except that without ADMIN_USERNAME the very first account created becomes administrator."""
    _require_auth_enabled()
    if not cfg.ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="Registrations closed.")
    role = _role_for_token(body.token)
    return _with_conn(lambda c: auth.register(c, body.username, body.password, role=role or "viewer",
                                              first_admin=role is None and not cfg.ADMIN_USERNAME))


@app.post("/auth/login")
def login(body: Credentials, request: Request) -> dict[str, Any]:
    _require_auth_enabled()
    client_ip = request.client.host if request.client else "unknown"
    try:
        return _with_conn(lambda c: auth.login(c, body.username, body.password, client_ip))
    except HTTPException as exc:
        if exc.status_code == 401:
            exc.headers = {"WWW-Authenticate": "Bearer"}
        raise


@app.get("/auth/me")
def me(user: dict = Depends(require_user)) -> dict[str, Any]:
    return {"id": user["id"], "username": user["username"], "role": user["role"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
