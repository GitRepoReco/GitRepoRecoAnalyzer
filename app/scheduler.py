"""Scheduler: scans for new embeddings (SEEN_SYNC_INTERVAL) and launches an analysis every ANALYZE_INTERVAL.

Runs in a thread of the API process. It does nothing as long as the database is not ready (missing tables, missing
privileges, embeddings table not yet created) and reports it in the logs without crashing."""
import logging
import threading
import time

import config as cfg
import jobs
from database import results
from database.connection import get_connection
from database.schema import check_database

logger = logging.getLogger(__name__)
TICK_SECONDS = 60
_last_sync = 0.0
_last_projection = time.time()          # the first scheduled projection happens one interval after startup
_retry_after = 0.0                     # after a failure: no new attempt before then (avoids hammering the database)
RETRY_DELAY = 3600
_last_problem = ""


def _log_problem(message: str) -> None:
    global _last_problem
    if message != _last_problem:               # once per state change, not on every tick
        logger.warning(message)
        _last_problem = message


def tick() -> None:
    global _last_sync, _last_problem, _retry_after, _last_projection
    conn = get_connection("job")
    try:
        report = check_database(conn)
        if not report["analysis_ready"]:
            problems = report["schemas"] + report["reads"] + report["store"]
            _log_problem("Scheduler waiting, database not ready: " + "; ".join(problems))
            return
        _last_problem = ""
        info = results.load_active_baseline_info(conn)
        if info is None:
            if cfg.AUTO_BASELINE and time.time() >= _retry_after:
                logger.info("AUTO_BASELINE: creating the baseline.")
                try:
                    job = jobs.start_baseline(trigger="scheduled", wait=True)
                    if job["status"] != "completed":
                        _retry_after = time.time() + RETRY_DELAY
                        logger.warning("Automatic baseline not created (%s): new attempt in %d s.",
                                       job.get("message") or job.get("error"), RETRY_DELAY)
                except jobs.Busy:
                    pass
            elif not cfg.AUTO_BASELINE:
                _log_problem("No active baseline (AUTO_BASELINE=0): run POST /baseline when the encoding is finished.")
            return
        last = results.last_finished_run(conn, info["id"])
    finally:
        conn.close()

    now = time.time()
    due_analysis = cfg.ANALYZE_INTERVAL > 0 and (last is None or now - last[1].timestamp() >= cfg.ANALYZE_INTERVAL)
    if due_analysis and now >= _retry_after:
        try:
            logger.info("Scheduled analysis.")
            job = jobs.start_analysis(trigger="scheduled", wait=True)
            _last_sync = now
            if job["status"] != "completed":
                _retry_after = now + RETRY_DELAY
                logger.warning("Scheduled analysis not completed (%s): new attempt in %d s.",
                               job["status"], RETRY_DELAY)
        except jobs.Busy:
            pass
    if cfg.PROJECTION_INTERVAL > 0 and now >= _retry_after and now - _last_projection >= cfg.PROJECTION_INTERVAL:
        _last_projection = now                      # even on failure: no new attempt before the next interval
        try:
            logger.info("Scheduled projection.")
            job = jobs.start_projection(trigger="scheduled", wait=True)
            if job["status"] != "completed":
                logger.warning("Scheduled projection not completed (%s: %s).", job["status"], job.get("message") or job.get("error"))
        except jobs.Busy:
            pass
    if now - _last_sync >= cfg.SEEN_SYNC_INTERVAL:
        jobs.start_seen_sync()
        _last_sync = now


def run_forever(stop: threading.Event) -> None:
    logger.info("Scheduler started (analysis every %d s, scan every %d s).",
                cfg.ANALYZE_INTERVAL, cfg.SEEN_SYNC_INTERVAL)
    while not stop.is_set():
        try:
            tick()
        except Exception:                       # noqa: BLE001 — the scheduler must never die
            logger.exception("Scheduler error (it keeps going).")
        stop.wait(TICK_SECONDS)
