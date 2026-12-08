"""Projection UMAP de TOUS les embeddings (nuage de points) avec les clusters de la baseline active.

Mémoire : les vecteurs (768 dimensions) ne sont jamais tous en mémoire. Ils sont lus par lots, projetés tout de suite
dans l'espace PCA de la baseline (64 dimensions) et affectés à leur cluster, puis écartés : 150 000 repos tiennent dans
~40 Mo. UMAP travaille sur cet espace réduit. La base n'est lue que par lots de 2 000 repos, et écrite une seule fois,
dans une transaction, vers le schéma analyzer."""
import inspect
import logging
import time
from collections import Counter

import numpy as np

import config as cfg
from database import queries, viz
from drift.structure import Baseline
from services.baseline_service import InsufficientData

logger = logging.getLogger(__name__)
LANGUAGE_VOCAB = 24            # langages nommés dans la légende ; les autres tombent dans « other »


def _umap(n_components: int, seed: int):
    import umap                                    # import tardif : lourd (numba) et inutile pour le reste de l'API

    kwargs = dict(n_components=n_components, n_neighbors=cfg.PROJECTION_NEIGHBORS, min_dist=cfg.PROJECTION_MIN_DIST,
                  metric="euclidean", random_state=seed, low_memory=True, verbose=False)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:   # umap-learn >= 0.6 : garde le comportement 0.5
        kwargs["compatibility_layout"] = True
    return umap.UMAP(**kwargs)


def _label(info: dict) -> str:
    topics = info.get("top_topics") or []
    if topics:
        return " · ".join(topics[:3])
    langs = info.get("top_languages") or []
    return langs[0] if langs else f"cluster {info.get('cluster', '?')}"


def build_projection(conn, baseline: Baseline, baseline_id: int | None, progress=None) -> int:
    t0 = time.time()
    say = progress or (lambda msg: None)
    dims = cfg.PROJECTION_DIMS if cfg.PROJECTION_DIMS in (2, 3) else 2
    rng = np.random.default_rng(cfg.RANDOM_SEED)

    ids = queries.fetch_embedded_ids(conn)
    conn.commit()
    if len(ids) < cfg.PROJECTION_MIN_POINTS:
        raise InsufficientData(f"{len(ids)} embeddings : minimum {cfg.PROJECTION_MIN_POINTS} pour une projection.")
    sampled = len(ids) > cfg.PROJECTION_MAX_POINTS
    if sampled:
        ids = [ids[i] for i in sorted(rng.choice(len(ids), size=cfg.PROJECTION_MAX_POINTS, replace=False))]
    say(f"{len(ids)} repos à projeter")

    # 1) vecteurs -> espace PCA + cluster, par lots
    kept: list[str] = []
    zs: list[np.ndarray] = []
    clusters: list[np.ndarray] = []
    for i in range(0, len(ids), queries.BATCH):
        got, X = queries.fetch_vectors(conn, ids[i:i + queries.BATCH])
        conn.commit()
        if not got:
            continue
        zs.append(baseline.project(X).astype(np.float32))
        clusters.append(baseline.assign(X)[0].astype(np.int16))
        kept += got
    Z, cluster = np.vstack(zs), np.concatenate(clusters)
    del zs, clusters
    if len(kept) < cfg.PROJECTION_MIN_POINTS:
        raise InsufficientData(f"{len(kept)} embeddings lisibles : minimum {cfg.PROJECTION_MIN_POINTS} pour une projection.")
    t_load = time.time()
    logger.info("Projection : %d vecteurs lus en %.0f s.", len(kept), t_load - t0)

    # 2) UMAP (déterministe : random_state fixé, ce qui l'empêche d'utiliser plusieurs cœurs ; acceptable pour un job de fond)
    say("calcul UMAP")
    emb = _umap(dims, cfg.RANDOM_SEED).fit_transform(Z).astype(np.float32)
    logger.info("Projection : UMAP %dD en %.0f s.", dims, time.time() - t_load)

    # 3) attributs d'affichage (sans README) + vocabulaire des langages
    attrs = queries.fetch_viz_attrs(conn, kept)
    langs = [(attrs.get(i) or (None, None, None, None))[2] or "unknown" for i in kept]
    top = [lang for lang, _ in Counter(langs).most_common(LANGUAGE_VOCAB)]
    top_set = set(top)

    points = []
    for k, repo_id in enumerate(kept):
        name, stars, _, year = attrs.get(repo_id) or (repo_id, 0, None, None)
        points.append((
            repo_id, name or repo_id, float(emb[k, 0]), float(emb[k, 1]), float(emb[k, 2]) if dims == 3 else None,
            int(cluster[k]), int(stars or 0), langs[k] if langs[k] in top_set else "other", int(year) if year else None,
        ))

    # 4) clusters : position (médiane de leurs points), taille, étiquette issue de la baseline
    label_by_cluster = {int(c["cluster"]): c for c in baseline.cluster_labels}
    cluster_meta = []
    for c in range(len(baseline.centroids)):
        members = np.where(cluster == c)[0]
        if len(members) == 0:
            continue
        info = label_by_cluster.get(c, {})
        center = np.median(emb[members], axis=0)
        cluster_meta.append({
            "cluster": c, "n": int(len(members)), "x": round(float(center[0]), 3), "y": round(float(center[1]), 3),
            **({"z": round(float(center[2]), 3)} if dims == 3 else {}),
            "label": _label({**info, "cluster": c}), "top_topics": info.get("top_topics", []),
            "top_languages": info.get("top_languages", []), "examples": info.get("examples", []),
        })
    mins, maxs = emb.min(axis=0), emb.max(axis=0)
    meta = {"clusters": cluster_meta, "languages": top + ["other"], "sampled": sampled,
            "bounds": {"min": [round(float(v), 3) for v in mins], "max": [round(float(v), 3) for v in maxs]},
            "duration_s": round(time.time() - t0, 1), "n_clusters": len(baseline.centroids)}
    params = {"n_neighbors": cfg.PROJECTION_NEIGHBORS, "min_dist": cfg.PROJECTION_MIN_DIST, "metric": "euclidean",
              "space": f"PCA-{Z.shape[1]} de la baseline", "seed": cfg.RANDOM_SEED}

    say("enregistrement")
    projection_id = viz.save_projection(conn, baseline_id, dims, params, meta, points)
    logger.info("Projection #%d enregistrée : %d points, %.0f s au total.", projection_id, len(points), time.time() - t0)
    return projection_id
