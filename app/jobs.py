"""Execution of heavy tasks (analysis, baseline) in the background: only one at a time, whatever the trigger
(scheduler or HTTP request). The service must run with A SINGLE uvicorn worker (the lock is in memory)."""
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import config as cfg
from database import queries, results
from database.connection import get_connection
from services.analyzer_service import run_analysis
from services.baseline_service import InsufficientData, build_baseline
from services.projection_service import build_projection

logger = logging.getLogger(__name__)


class Busy(RuntimeError):
    pass


class NotReady(RuntimeError):
    pass


_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_order: list[str] = []
_MAX_KEPT = 30


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _public(job: dict) -> dict:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def current() -> dict | None:
    for job_id in reversed(_order):
        if _jobs[job_id]["status"] == "running":
            return _public(_jobs[job_id])
    return None


def recent() -> list[dict]:
    return [_public(_jobs[i]) for i in reversed(_order)]


def get(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    return None if job is None else _public(job)


def _register(kind: str, trigger: str, params: dict) -> dict:
    job = {"id": uuid.uuid4().hex[:12], "kind": kind, "trigger": trigger, "params": params, "status": "running",
           "started_at": _now(), "finished_at": None, "run_id": None, "message": None, "error": None}
    _jobs[job["id"]] = job
    _order.append(job["id"])
    while len(_order) > _MAX_KEPT:
        old = _order.pop(0)
        if _jobs[old]["status"] != "running":
            _jobs.pop(old, None)
        else:
            _order.insert(0, old)
            break
    return job


def _execute(job: dict, fn: Callable[[Any, dict], None]) -> None:
    conn = None
    try:
        conn = get_connection("job")
        fn(conn, job)
        if job["status"] == "running":
            job["status"] = "completed"
    except InsufficientData as exc:
        job["status"], job["message"] = "refused", str(exc)
        logger.warning("Job %s refused: %s", job["id"], exc)
    except NotReady as exc:
        job["status"], job["message"] = "refused", str(exc)
        logger.warning("Job %s refused: %s", job["id"], exc)
    except Exception as exc:                         # noqa: BLE001 — the detail is in the logs and the run
        logger.exception("Job %s failed.", job["id"])
        job["status"], job["error"] = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        job["finished_at"] = _now()
        if conn is not None:
            try:
                conn.close()
            except Exception:                        # noqa: BLE001
                pass
        _lock.release()


def _start(kind: str, trigger: str, params: dict, fn: Callable[[Any, dict], None], wait: bool) -> dict:
    if not _lock.acquire(blocking=False):
        raise Busy("A task is already running.")
    job = _register(kind, trigger, params)
    if wait:
        _execute(job, fn)
    else:
        threading.Thread(target=_execute, args=(job, fn), name=f"job-{job['id']}", daemon=True).start()
    return _public(job)


# --- tasks --------------------------------------------------------------------------------------------------

def _analysis(conn, job: dict) -> None:
    loaded = results.load_active_baseline(conn)
    if loaded is None:
        raise NotReady("No active baseline: run POST /baseline once the corpus encoding is finished.")
    baseline, info = loaded
    job["run_id"] = run_analysis(conn, baseline, info, trigger=job["trigger"])


def _baseline(conn, job: dict) -> None:
    b = build_baseline(conn, name=job["params"].get("name"), force=bool(job["params"].get("force")))
    job["message"] = f"Baseline #{b.id} '{b.name}' activated."


def _projection(conn, job: dict) -> None:
    loaded = results.load_active_baseline(conn)
    if loaded is None:
        raise NotReady("No active baseline: the projection uses its PCA (run POST /baseline first).")
    baseline, info = loaded
    ids = build_projection(conn, baseline, info["id"], progress=lambda msg: job.update(message=msg))
    job["message"] = "Projections saved: " + ", ".join(f"#{i}" for i in ids) + "."


def start_analysis(trigger: str = "manual", wait: bool = False) -> dict:
    return _start("analysis", trigger, {}, _analysis, wait)


def start_baseline(name: str | None = None, trigger: str = "manual", wait: bool = False, force: bool = False) -> dict:
    return _start("baseline", trigger, {"name": name, "force": force}, _baseline, wait)


def start_projection(trigger: str = "manual", wait: bool = False) -> dict:
    return _start("projection", trigger, {}, _projection, wait)


def start_seen_sync(wait: bool = True) -> None:
    """Scans for new embeddings (lightweight). Skipped if a task is running."""
    if not _lock.acquire(blocking=False):
        return
    conn = None
    try:
        conn = get_connection("job")
        if results.load_active_baseline_info(conn) is not None:
            added = queries.sync_seen(conn, initial=False)
            if added:
                logger.info("Scan: %d newly encoded repos.", added)
    finally:
        if conn is not None:
            conn.close()
        _lock.release()
