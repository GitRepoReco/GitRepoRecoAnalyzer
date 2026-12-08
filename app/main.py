"""GitRepoAnalyzer — API de surveillance des données et du data drift du projet RepoReco (port 8000).

Même conception que GitRepoAPI : FastAPI + psycopg2, une connexion courte par requête, CORS explicite. En plus :
un planificateur (thread) qui relève les nouveaux embeddings et lance l'analyse quotidienne, des routes protégées pour
la déclencher à la main, et des comptes en base.

Lancer : uvicorn main:app --host 0.0.0.0 --port 8000   (UN SEUL worker : le verrou d'analyse est en mémoire)
"""
import hmac
import logging
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg2
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import auth
import config as cfg
import jobs
import scheduler
from database import read_api, results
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
    logger.info("=== GitRepoAnalyzer %s démarré (fenêtre %s sur %d j, utilisateur BDD « %s ») ===",
                cfg.APP_VERSION, cfg.WINDOW_AXIS, cfg.WINDOW_DAYS, cfg.POSTGRES_USER)
    thread = None
    try:
        conn = get_connection("api")
        try:
            report = check_database(conn)
            if report["analysis_ready"]:
                n = read_api.reap_stale_runs(conn)
                if n:
                    logger.warning("%d run(s) interrompu(s) par un redémarrage clos en échec.", n)
            else:
                logger.warning("Base non prête pour l'analyse : %s",
                               "; ".join(report["schemas"] + report["reads"] + report["store"]))
            if report["auth_ready"] and auth.init_secret(conn):
                if cfg.ADMIN_USERNAME:
                    logger.info("Compte administrateur %s : %s", cfg.ADMIN_USERNAME, auth.ensure_admin(conn))
                elif not auth.has_admin(conn):
                    logger.warning("Aucun administrateur : le PREMIER compte créé via /auth/register le deviendra "
                                   "(ou définir ADMIN_USERNAME / ADMIN_PASSWORD).")
            else:
                logger.warning("Authentification indisponible, base non prête : %s",
                               "; ".join(report["schemas"] + report["auth"]))
        finally:
            conn.close()
    except Exception:                               # noqa: BLE001 — l'API doit démarrer pour répondre au healthcheck
        logger.exception("Vérification de démarrage impossible (la base est-elle joignable ?).")
    if cfg.SCHEDULER_ENABLED:
        thread = threading.Thread(target=scheduler.run_forever, args=(_stop,), name="scheduler", daemon=True)
        thread.start()
    yield
    _stop.set()
    logger.info("Arrêt du service.")


app = FastAPI(title="GitRepoReco Analyzer API", version=cfg.APP_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# --- accès base ------------------------------------------------------------------------------------------------------

def db_unavailable(exc: Exception) -> HTTPException:
    logger.warning("Requête impossible : %s", exc)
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
        raise HTTPException(status_code=503, detail="Base non initialisée : exécuter sql/init_analyzer.sql (voir GET /status).")
    except psycopg2.errors.InsufficientPrivilege:
        conn.rollback()
        raise HTTPException(status_code=503, detail="Droits PostgreSQL insuffisants pour l'analyseur (voir GET /status).")
    except psycopg2.Error as exc:
        conn.rollback()
        raise db_unavailable(exc) from exc
    finally:
        conn.close()


# --- authentification ----------------------------------------------------------------------------------------------

def _ensure_auth() -> None:
    """503 tant que les comptes ne sont pas utilisables ; se rétablit seul dès que GitRepoSetup a créé le schéma."""
    if auth.enabled():
        return
    if not _with_conn(auth.init_secret):
        raise HTTPException(status_code=503, detail="Authentification indisponible : base non initialisée "
                                                    "(schéma analyzer créé par GitRepoSetup ? voir GET /status).")


def _current_user(credentials: HTTPAuthorizationCredentials | None) -> dict | None:
    if credentials is None:
        return None
    _ensure_auth()
    try:
        claims = auth.decode_token(credentials.credentials)
        user_id = int(claims["sub"])
    except (auth.AuthError, ValueError) as exc:
        raise HTTPException(status_code=401, detail=getattr(exc, "message", "Jeton invalide."),
                            headers={"WWW-Authenticate": "Bearer"}) from None
    user = _with_conn(lambda c: auth.get_user_by_id(c, user_id))
    if user is None or not user["is_active"]:
        raise HTTPException(status_code=401, detail="Compte inconnu ou désactivé.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    user = _current_user(credentials)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentification requise.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_admin(user: dict = Depends(require_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Réservé aux administrateurs.")
    return user


def read_access(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict | None:
    """Lecture : ouverte (PUBLIC_READ=1, défaut, comme /monitoring de l'API principale) ou jeton requis."""
    if cfg.PUBLIC_READ:
        return None
    return require_user(credentials)


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=10, max_length=128)


class RegisterRequest(Credentials):
    token: str | None = Field(default=None, max_length=128)      # jeton d'inscription : fixe le rôle (voir REGISTRATION_TOKEN_*)


def _role_for_token(token: str | None) -> str | None:
    """Rôle donné par un jeton d'inscription ; None si l'inscription n'est pas soumise à jeton. Lève 403 si le jeton est invalide."""
    admin, viewer = cfg.REGISTRATION_TOKENS_ADMIN, cfg.REGISTRATION_TOKENS_VIEWER
    if not (admin or viewer):
        return None
    given = (token or "").encode()
    is_admin = any(hmac.compare_digest(given, t.encode()) for t in admin)       # pas d'arrêt anticipé : durée constante
    is_viewer = any(hmac.compare_digest(given, t.encode()) for t in viewer)
    if is_admin:
        return "admin"
    if is_viewer:
        return "viewer"
    raise HTTPException(status_code=403, detail="Jeton d'inscription invalide.")


class BaselineRequest(BaseModel):
    name: str | None = Field(default=None, max_length=100)
    force: bool = False        # passer outre la vérification que le corpus est (presque) entièrement encodé


# --- routes générales ------------------------------------------------------------------------------------------------

@app.get("/")
def read_root() -> dict[str, Any]:
    return {
        "service": "GitRepoReco Analyzer API",
        "message": "Surveillance des données et du data drift. Voir /docs, /status et /drift/latest.",
    }


@app.get("/health")
def healthcheck() -> dict[str, Any]:
    """200 si le service répond et que la base est joignable. Une base pas encore prête (table d'embeddings absente...)
    n'est PAS une panne : le détail est dans /status, et le conteneur ne doit pas être redémarré pour ça."""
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
    """État détaillé : préparation de la base, baseline active, dernier run, traitement en cours."""
    def build(conn):
        report = check_database(conn)
        out: dict[str, Any] = {
            "version": cfg.APP_VERSION,
            "database": {"user": report["current_user"], "analysis_ready": report["analysis_ready"],
                         "auth_ready": report["auth_ready"],
                         "problems": {"schemas": report["schemas"], "reads": report["reads"],
                                      "store": report["store"], "auth": report["auth"]}},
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


# --- résultats de dérive (lecture) -------------------------------------------------------------------------------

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


# --- déclenchements (administrateur) -----------------------------------------------------------------------------

def _start(starter, **kwargs) -> dict:
    _ensure_auth()
    report = _with_conn(check_database)
    if not report["analysis_ready"]:
        raise HTTPException(status_code=409, detail={
            "message": "Base non prête pour l'analyse.",
            "problems": report["schemas"] + report["reads"] + report["store"]})
    try:
        return starter(**kwargs)
    except jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@app.post("/analyze", status_code=202)
def trigger_analysis(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Lance une analyse immédiate en arrière-plan (suivre avec GET /jobs/{id} puis /drift/latest)."""
    logger.info("Analyse manuelle demandée par %s.", admin["username"])
    return _start(jobs.start_analysis, trigger="manual")


@app.post("/baseline", status_code=202)
def trigger_baseline(body: BaselineRequest | None = None, admin: dict = Depends(require_admin)) -> dict[str, Any]:
    """Apprend et active une nouvelle baseline (à faire une fois le corpus entièrement encodé)."""
    logger.info("Nouvelle baseline demandée par %s.", admin["username"])
    return _start(jobs.start_baseline, name=body.name if body else None, force=bool(body and body.force),
                  trigger="manual")


@app.get("/jobs")
def list_jobs(_: dict = Depends(require_user)) -> dict[str, Any]:
    return {"current": jobs.current(), "recent": jobs.recent()}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, _: dict = Depends(require_user)) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found (la liste est vidée au redémarrage).")
    return job


# --- comptes -------------------------------------------------------------------------------------------------------

def _require_auth_enabled() -> None:
    _ensure_auth()


@app.post("/auth/register", status_code=201)
def register(body: RegisterRequest) -> dict[str, Any]:
    """Crée un compte. Avec des jetons d'inscription configurés (REGISTRATION_TOKEN_ADMIN / _VIEWER), le jeton fixe le rôle.
    Sans jeton configuré : « viewer », sauf que sans ADMIN_USERNAME le tout premier compte créé devient administrateur."""
    _require_auth_enabled()
    if not cfg.ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="Inscriptions fermées.")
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
