"""Analyse d'une fenêtre de données face à la baseline : qualité, entrées, embeddings, émergence, recommandations."""
import logging
import time
from datetime import timedelta
from typing import Any

import numpy as np

import config as cfg
from database import queries
from database import results
from drift.calibration import grade, null_distribution, plan_matching, draw_pair_stratified
from drift.emerging import find_emerging_clusters
from drift.metrics import EMBEDDING_METRICS, INPUT_METRICS
from drift.structure import Baseline, star_bins

logger = logging.getLogger(__name__)
DBConn = Any
STATUS_RANK = {"info": 0, "ok": 0, "warning": 1, "alert": 2}
WINDOW_CAP = 20000          # plafond mémoire pour la fenêtre complète (sous-échantillon aléatoire au-delà)
ENCODER_PROBE_SIZE = 500
ENCODER_COS_THRESHOLD = 0.999


def _row(scope: str, name: str, value: float | None, status: str = "info", details: dict | None = None, **extra) -> dict:
    return {"scope": scope, "name": name, "value": None if value is None else float(value),
            "status": status, "details": details, **extra}


def _graded_row(scope: str, name: str, g, details: dict | None = None) -> dict:
    details = {**(details or {}), "p_value": g.p_value}
    return _row(scope, name, g.value, g.status, details, null_mean=g.null_mean, null_std=g.null_std, z_score=g.z_score)


def _low_is_bad(value: float, warn: float, alert: float) -> str:
    return "alert" if value < alert else "warning" if value < warn else "ok"


def _increase_status(delta: float, warn: float = 0.05, alert: float = 0.15) -> str:
    return "alert" if delta >= alert else "warning" if delta >= warn else "ok"


# ----------------------------------------------------------------------------
# Couche 1 : qualité du corpus et de l'encodage
# ----------------------------------------------------------------------------

def _quality_rows(conn: DBConn, baseline_quality: dict, axis: str, start, end) -> list[dict]:
    q = queries.corpus_quality(conn)
    conn.commit()
    rows = [
        _row("quality", "repos_total", q["repos_total"]),
        _row("quality", "embeddings_total", q["embeddings_total"]),
        _row("quality", "embedding_coverage", q["embedding_coverage"],
             _low_is_bad(q["embedding_coverage"], cfg.COVERAGE_WARN, cfg.COVERAGE_ALERT),
             {"missing": int(q["embeddings_missing"])}),
        _row("quality", "embeddings_stale_share", q["embeddings_stale_share"], "info",
             {"note": "repos modifiés depuis leur dernier encodage"}),
        _row("quality", "embeddings_other_model", q["embeddings_other_model"],
             "warning" if q["embeddings_other_model"] > 0 else "ok",
             {"note": f"vecteurs dont model_name != {cfg.MODEL_NAME}, ignorés par l'analyseur"}),
        _row("quality", "duplicate_text_share", q["duplicate_text_share"], "info"),
    ]
    for name in ("description_missing_share", "topics_missing_share", "readme_missing_share"):
        ref = baseline_quality.get(name)
        status = "info" if ref is None else _increase_status(q[name] - ref)
        rows.append(_row("quality", name, q[name], status, {"baseline": ref}, null_mean=ref))

    unembedded = queries.count_unembedded_in_window(conn, axis, start, end)
    conn.commit()
    if unembedded is not None:
        in_window = len(queries.fetch_window_ids(conn, axis, start, end))
        conn.commit()
        share = unembedded / max(unembedded + in_window, 1)
        status = "alert" if share > 0.5 else "warning" if share > 0.2 else "ok"
        rows.append(_row("quality", "window_unembedded_share", share, status,
                         {"unembedded": unembedded, "embedded": in_window,
                          "note": "retard de l'encodeur : ces repos sont absents de la comparaison"}))
    return rows


def _encoder_rows(conn: DBConn, baseline: Baseline, rng: np.random.Generator) -> list[dict]:
    """Même texte (même text_hash) mais vecteur différent => l'encodeur a changé, ce n'est pas du drift des données."""
    n = len(baseline.eval)
    idx = rng.choice(n, size=min(ENCODER_PROBE_SIZE, n), replace=False)
    cur = queries.fetch_hashes_vectors(conn, [str(baseline.eval.ids[i]) for i in idx])
    conn.commit()
    cos = []
    for i in idx:
        got = cur.get(str(baseline.eval.ids[i]))
        if got is None or got[0] != str(baseline.eval_hashes[i]).strip():
            continue
        v = got[1] / max(np.linalg.norm(got[1]), 1e-12)
        cos.append(float(v @ baseline.eval.X[i]))
    if len(cos) < 20:
        return [_row("encoder", "same_text_checked", len(cos), "info",
                     {"note": "trop peu de repos au texte inchangé pour tester la cohérence de l'encodeur"})]
    cos_arr = np.array(cos)
    changed = float(np.mean(cos_arr < ENCODER_COS_THRESHOLD))
    status = "alert" if changed > 0.05 else "ok"
    return [
        _row("encoder", "same_text_checked", len(cos), "info"),
        _row("encoder", "same_text_changed_share", changed, status,
             {"threshold_cos": ENCODER_COS_THRESHOLD,
              "note": "part des repos au texte identique dont le vecteur a changé : modèle ou prétraitement modifié"}),
        _row("encoder", "same_text_mean_cosine", float(cos_arr.mean()), "info", {"min": float(cos_arr.min())}),
    ]


# ----------------------------------------------------------------------------
# Couche 4 : stabilité des recommandations sur des repos-sondes figés
# ----------------------------------------------------------------------------

def _reco_rows(conn: DBConn, baseline: Baseline) -> list[dict]:
    if not baseline.probes:
        return []
    overlaps, sims_now, sims_then, missing = [], [], [], 0
    worst = []
    for p in baseline.probes:
        vec = queries.fetch_vector(conn, p["id"])
        if vec is None:
            missing += 1
            continue
        now = queries.knn(conn, vec, len(p["neighbors"]), p["id"])
        k = max(len(p["neighbors"]), 1)
        ov = len(set(p["neighbors"]) & {n for n, _ in now}) / k
        overlaps.append(ov)
        sims_now.append(np.mean([s for _, s in now]) if now else 0.0)
        sims_then.append(np.mean(p["sims"]) if p["sims"] else 0.0)
        worst.append((ov, p["name"]))
    conn.commit()
    if not overlaps:
        return [_row("recommendation", "probes_missing", missing, "alert")]
    mean_ov = float(np.mean(overlaps))
    worst.sort()
    status = "alert" if mean_ov < cfg.RECO_OVERLAP_ALERT else "warning" if mean_ov < cfg.RECO_OVERLAP_WARN else "ok"
    return [
        _row("recommendation", "overlap_at_k", mean_ov, status,
             {"k": cfg.PROBE_K, "probes": len(overlaps), "least_stable": [n for _, n in worst[:5]],
              "note": "part des voisins d'origine encore dans le top-k (baisse partielle normale : le corpus grandit)"}),
        _row("recommendation", "topk_mean_similarity", float(np.mean(sims_now)), "info",
             {"baseline": float(np.mean(sims_then))}, null_mean=float(np.mean(sims_then))),
        _row("recommendation", "probes_missing", missing, "warning" if missing else "ok"),
    ]


# ----------------------------------------------------------------------------
# Couches 2 et 3 : comparaison de la fenêtre à la référence
# ----------------------------------------------------------------------------

def _cluster_shift_details(baseline: Baseline, window, top: int = 5) -> dict:
    k = len(baseline.centroids)
    share_w = np.bincount(window.cluster, minlength=k) / len(window)
    delta = share_w - baseline.ref_shares
    order = np.argsort(-np.abs(delta))[:top]
    labels = {c["cluster"]: c for c in baseline.cluster_labels}
    return {"top_changes": [
        {"cluster": int(c), "reference_share": float(baseline.ref_shares[c]), "window_share": float(share_w[c]),
         "top_topics": labels.get(int(c), {}).get("top_topics", []),
         "examples": labels.get(int(c), {}).get("examples", [])}
        for c in order
    ]}


def _compare_distribution(baseline: Baseline, window, rng: np.random.Generator) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    info: dict = {}
    ref = baseline.eval
    n = int(min(len(window), cfg.EVAL_SIZE, len(ref) // 2))
    info["n_compared"] = n

    # --- (1) comparaison brute : fenêtre vs référence, loi nulle par paires disjointes de la référence ---
    all_metrics = {**INPUT_METRICS, **EMBEDDING_METRICS}
    null = null_distribution(ref, baseline, all_metrics, cfg.NULL_REPS, rng, n=n)
    win_sub = window.take(rng.choice(len(window), size=n, replace=False))
    ref_sub = ref.take(rng.choice(len(ref), size=n, replace=False))
    for name, fn in all_metrics.items():
        g = grade(fn(ref_sub, win_sub, baseline), null[name])
        scope = "inputs" if name in INPUT_METRICS else "embeddings"
        details = _cluster_shift_details(baseline, win_sub) if name == "cluster_js" else None
        rows.append(_graded_row(scope, name, g, details))

    # --- (2) comparaison à popularité égale (stars) : écarte l'effet de sélection du collecteur ---
    plan = plan_matching(rng, window, ref, cfg.MIN_WINDOW_SIZE, cfg.EVAL_SIZE)
    info["stars_matched"] = plan is not None
    if plan is None:
        rows.append(_row("embeddings_matched", "skipped", None, "info",
                         {"note": "support insuffisant dans la référence pour apparier les tranches de stars"}))
        return rows, info
    pick, counts, unmatched = plan
    win_m = window.take(pick)
    null_m = null_distribution(ref, baseline, EMBEDDING_METRICS, cfg.NULL_REPS, rng, counts=counts)
    ia, _ = draw_pair_stratified(rng, star_bins(ref.feats["stars"]), counts)
    ref_m = ref.take(ia)
    info["n_matched"] = int(len(pick))
    for name, fn in EMBEDDING_METRICS.items():
        g = grade(fn(ref_m, win_m, baseline), null_m[name])
        rows.append(_graded_row("embeddings_matched", name, g,
                                {"n": int(len(pick)), "window_without_equivalent": round(unmatched, 4)}))
    return rows, info


def _interpret(rows: list[dict], info: dict) -> list[str]:
    st = {(r["scope"], r["name"]): r["status"] for r in rows}
    bad = lambda s: s in ("warning", "alert")
    notes = []
    if bad(st.get(("encoder", "same_text_changed_share"), "ok")):
        notes.append("Encodeur modifié : des textes identiques donnent des vecteurs différents. "
                     "Le reste des résultats n'est pas interprétable en termes de dérive des données ; rebâtir la baseline.")
    emb_raw = any(bad(st.get(("embeddings", m), "ok")) for m in ("mmd2", "c2st_auc", "frechet", "cluster_js"))
    emb_matched = any(bad(st.get(("embeddings_matched", m), "ok")) for m in ("mmd2", "c2st_auc", "frechet", "cluster_js"))
    if emb_raw and info.get("stars_matched") and not emb_matched:
        notes.append("Les embeddings diffèrent de la référence, mais plus à popularité (stars) égale : "
                     "effet probable du mélange de popularité lié au collecteur, pas d'un changement de contenu.")
    elif emb_raw and emb_matched:
        notes.append("Dérive des embeddings confirmée à popularité égale : le contenu des repos change.")
    if bad(st.get(("novelty", "emerging_clusters"), "ok")):
        notes.append("Un groupe dense de repos hors référence apparaît : nouveau sujet émergent (voir le détail).")
    if any(bad(st.get(("inputs", m), "ok")) for m in INPUT_METRICS):
        notes.append("Les entrées brutes (langages, stars, longueur des READMEs...) ont changé.")
    if bad(st.get(("recommendation", "overlap_at_k"), "ok")):
        notes.append("Les recommandations des repos-sondes ont sensiblement bougé par rapport à la baseline.")
    if bad(st.get(("quality", "embedding_coverage"), "ok")) or bad(st.get(("quality", "window_unembedded_share"), "ok")):
        notes.append("Problème de couverture : des repos n'ont pas (encore) d'embedding (retard ou panne de l'encodeur).")
    return notes


# ----------------------------------------------------------------------------
# Orchestration d'un run
# ----------------------------------------------------------------------------

def run_analysis(conn: DBConn, baseline: Baseline, info: dict, trigger: str = "scheduled") -> int:
    if info["model_name"] != cfg.MODEL_NAME:
        raise RuntimeError(
            f"La baseline a été apprise avec {info['model_name']} mais MODEL_NAME={cfg.MODEL_NAME} : "
            "reconstruire la baseline (python main.py baseline)."
        )
    t0 = time.time()
    axis = cfg.WINDOW_AXIS
    if axis == "first_seen":
        added = queries.sync_seen(conn, initial=False)      # date d'arrivée = ce relevé
        logger.info("%d nouveaux repos encodés relevés avant l'analyse.", added)
    end = queries.db_now(conn)
    start = end - timedelta(days=cfg.WINDOW_DAYS)
    conn.commit()
    run_id = results.create_run(conn, baseline.id, trigger, axis, start, end)
    logger.info("Run #%d : fenêtre %s [%s -> %s], baseline #%d.", run_id, axis, start, end, baseline.id)
    rng = np.random.default_rng(cfg.RANDOM_SEED + run_id)

    try:
        rows: list[dict] = []
        rows += _quality_rows(conn, info["config"].get("quality", {}), axis, start, end)
        rows += _encoder_rows(conn, baseline, rng)
        rows += _reco_rows(conn, baseline)

        # Les repos de la baseline sont "déjà connus" : ils ne comptent pas comme nouveaux
        known = baseline.all_ids
        window_ids = [i for i in queries.fetch_window_ids(conn, axis, start, end) if i not in known]
        conn.commit()
        n_window = len(window_ids)
        summary: dict = {"window": {"axis": axis, "start": start.isoformat(), "end": end.isoformat(),
                                    "n_new_embedded": n_window}}
        n_analyzed = 0
        status = "completed"

        if n_window < cfg.MIN_WINDOW_SIZE:
            status = "skipped"
            summary["distribution_checked"] = False
            summary["reason"] = (f"{n_window} nouveaux repos encodés dans la fenêtre : minimum {cfg.MIN_WINDOW_SIZE} "
                                 "(MIN_WINDOW_SIZE). Comparaison de distributions ignorée ; qualité, encodeur et "
                                 "recommandations restent évalués.")
        else:
            if n_window > WINDOW_CAP:
                window_ids = [window_ids[i] for i in rng.choice(n_window, size=WINDOW_CAP, replace=False)]
            kept, X = queries.fetch_vectors(conn, window_ids)
            feats = queries.fetch_features(conn, kept)
            conn.commit()
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            window = baseline.make_sample(np.array(kept), X, feats)

            dist_rows, dist_info = _compare_distribution(baseline, window, rng)
            rows += dist_rows
            n_analyzed = dist_info["n_compared"]
            summary.update(dist_info)
            summary["distribution_checked"] = True

            emerging = find_emerging_clusters(window, baseline, cfg.EMERGING_MIN_POINTS, cfg.EMERGING_MIN_CLUSTER_SIZE)
            n_em = len(emerging["clusters"])
            rows.append(_row("novelty", "emerging_clusters", n_em, "warning" if n_em else "ok", emerging))
            summary["emerging_clusters"] = n_em

        worst = max((STATUS_RANK[r["status"]] for r in rows), default=0)
        summary["overall"] = {0: "ok", 1: "warning", 2: "alert"}[worst]
        summary["counts"] = {s: sum(1 for r in rows if r["status"] == s) for s in ("ok", "warning", "alert")}
        summary["interpretation"] = _interpret(rows, summary)
        summary["duration_s"] = round(time.time() - t0, 1)

        results.save_metrics(conn, run_id, rows)
        results.finish_run(conn, run_id, status, n_window, n_analyzed, summary)
        logger.info("Run #%d %s : %s (%d ok, %d warning, %d alert) en %.1fs.", run_id, status, summary["overall"],
                    summary["counts"]["ok"], summary["counts"]["warning"], summary["counts"]["alert"], summary["duration_s"])
        for note in summary["interpretation"]:
            logger.warning("  -> %s", note)
        return run_id
    except Exception as exc:
        conn.rollback()
        results.finish_run(conn, run_id, "failed", None, None, {"overall": "error"}, error=f"{type(exc).__name__}: {exc}")
        raise
