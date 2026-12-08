"""Planificateur : relève les nouveaux embeddings (SEEN_SYNC_INTERVAL) et lance une analyse tous les ANALYZE_INTERVAL.

Tourne dans un thread du processus de l'API. Il ne fait rien tant que la base n'est pas prête (tables absentes, droits
manquants, table d'embeddings pas encore créée) et le signale dans les logs sans planter."""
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
_last_projection = time.time()          # la première projection planifiée a lieu un intervalle après le démarrage
_retry_after = 0.0                     # après un échec : pas de nouvelle tentative avant (évite de marteler la base)
RETRY_DELAY = 3600
_last_problem = ""


def _log_problem(message: str) -> None:
    global _last_problem
    if message != _last_problem:               # une seule fois par changement d'état, pas à chaque tick
        logger.warning(message)
        _last_problem = message


def tick() -> None:
    global _last_sync, _last_problem, _retry_after, _last_projection
    conn = get_connection("job")
    try:
        report = check_database(conn)
        if not report["analysis_ready"]:
            problems = report["schemas"] + report["reads"] + report["store"]
            _log_problem("Planificateur en attente, base non prête : " + "; ".join(problems))
            return
        _last_problem = ""
        info = results.load_active_baseline_info(conn)
        if info is None:
            if cfg.AUTO_BASELINE and time.time() >= _retry_after:
                logger.info("AUTO_BASELINE : création de la baseline.")
                try:
                    job = jobs.start_baseline(trigger="scheduled", wait=True)
                    if job["status"] != "completed":
                        _retry_after = time.time() + RETRY_DELAY
                        logger.warning("Baseline automatique non créée (%s) : nouvelle tentative dans %d s.",
                                       job.get("message") or job.get("error"), RETRY_DELAY)
                except jobs.Busy:
                    pass
            elif not cfg.AUTO_BASELINE:
                _log_problem("Aucune baseline active (AUTO_BASELINE=0) : lancer POST /baseline quand l'encodage est terminé.")
            return
        last = results.last_finished_run(conn, info["id"])
    finally:
        conn.close()

    now = time.time()
    due_analysis = cfg.ANALYZE_INTERVAL > 0 and (last is None or now - last[1].timestamp() >= cfg.ANALYZE_INTERVAL)
    if due_analysis and now >= _retry_after:
        try:
            logger.info("Analyse planifiée.")
            job = jobs.start_analysis(trigger="scheduled", wait=True)
            _last_sync = now
            if job["status"] != "completed":
                _retry_after = now + RETRY_DELAY
                logger.warning("Analyse planifiée non aboutie (%s) : nouvelle tentative dans %d s.",
                               job["status"], RETRY_DELAY)
        except jobs.Busy:
            pass
    if cfg.PROJECTION_INTERVAL > 0 and now >= _retry_after and now - _last_projection >= cfg.PROJECTION_INTERVAL:
        _last_projection = now                      # même en cas d'échec : pas de nouvelle tentative avant l'intervalle suivant
        try:
            logger.info("Projection planifiée.")
            job = jobs.start_projection(trigger="scheduled", wait=True)
            if job["status"] != "completed":
                logger.warning("Projection planifiée non aboutie (%s : %s).", job["status"], job.get("message") or job.get("error"))
        except jobs.Busy:
            pass
    if now - _last_sync >= cfg.SEEN_SYNC_INTERVAL:
        jobs.start_seen_sync()
        _last_sync = now


def run_forever(stop: threading.Event) -> None:
    logger.info("Planificateur démarré (analyse toutes les %d s, relevé toutes les %d s).",
                cfg.ANALYZE_INTERVAL, cfg.SEEN_SYNC_INTERVAL)
    while not stop.is_set():
        try:
            tick()
        except Exception:                       # noqa: BLE001 — le planificateur ne doit jamais mourir
            logger.exception("Erreur du planificateur (il continue).")
        stop.wait(TICK_SECONDS)
