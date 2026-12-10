"""Projection UMAP de TOUS les embeddings (nuage de points), regroupés en clusters fins nommés par leurs mots distinctifs.

Mémoire : les vecteurs (768 dimensions) ne sont jamais tous en mémoire. Ils sont lus par lots, projetés tout de suite
dans l'espace PCA de la baseline (64 dimensions), puis écartés : 150 000 repos tiennent dans ~40 Mo. UMAP et le regroupement
(KMeans par mini-lots) travaillent sur cet espace réduit ; les noms viennent du texte des repos (cluster_labels.py). La base n'est lue que par lots de 2 000 repos, et écrite une seule fois,
dans une transaction, vers le schéma analyzer."""
import inspect
import logging
import time
from collections import Counter

import numpy as np
from sklearn.cluster import MiniBatchKMeans

import config as cfg
from database import queries, viz
from drift.structure import Baseline
from services import cluster_labels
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


def _name_clusters(conn, ids: list[str], cluster: np.ndarray, k: int, rng: np.random.Generator, say) -> list[dict]:
    """Nomme les clusters : vocabulaire choisi sur un échantillon, puis comptage des termes sur TOUS les repos, par lots."""
    chars = max(cfg.LABEL_README_CHARS, 0)
    n = len(ids)

    def docs_for(sub: list[str]) -> list[set[str]]:
        text = queries.fetch_label_text(conn, sub, chars)
        return [cluster_labels.repo_terms(*(lambda t: (t[0], t[1], t[2], t[3], t[4]))(text.get(i) or (i, [], None, None, None)))
                for i in sub]

    take = min(n, max(cfg.LABEL_SAMPLE, 1000))
    sample_idx = sorted(rng.choice(n, size=take, replace=False)) if take < n else range(n)
    vocab = cluster_labels.build_vocabulary(docs_for([ids[i] for i in sample_idx]), min_df=max(4, take // 8000))
    if not vocab:
        return [{"cluster": c, "label": f"cluster {c}", "short": f"cluster {c}", "keywords": []} for c in range(k)]
    counts = np.zeros((k, len(vocab)), dtype=np.float32)
    step = 10_000
    for i in range(0, n, step):
        sub = ids[i:i + step]
        counts += cluster_labels.cluster_term_counts(cluster_labels.term_matrix(docs_for(sub), vocab), cluster[i:i + step], k)
        say(f"noms des clusters : {min(i + step, n)}/{n} repos lus")
    return cluster_labels.label_clusters(counts, np.bincount(cluster, minlength=k), vocab)


def _examples(Z: np.ndarray, centers: np.ndarray, cluster: np.ndarray, names: list[str], per_cluster: int = 3) -> dict[int, list[str]]:
    """Les repos les plus proches du centre de chaque cluster (les plus représentatifs)."""
    d = np.linalg.norm(Z - centers[cluster], axis=1)
    order = np.lexsort((d, cluster))
    out: dict[int, list[str]] = {}
    for idx in order:
        lst = out.setdefault(int(cluster[idx]), [])
        if len(lst) < per_cluster:
            lst.append(names[idx])
    return out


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

    # 1) vecteurs -> espace PCA, par lots
    kept: list[str] = []
    zs: list[np.ndarray] = []
    for i in range(0, len(ids), queries.BATCH):
        got, X = queries.fetch_vectors(conn, ids[i:i + queries.BATCH])
        conn.commit()
        if not got:
            continue
        zs.append(baseline.project(X).astype(np.float32))
        kept += got
    Z = np.vstack(zs)
    del zs
    if len(kept) < cfg.PROJECTION_MIN_POINTS:
        raise InsufficientData(f"{len(kept)} embeddings lisibles : minimum {cfg.PROJECTION_MIN_POINTS} pour une projection.")
    t_load = time.time()
    logger.info("Projection : %d vecteurs lus en %.0f s.", len(kept), t_load - t0)

    # 1 bis) regroupement fin (plus fin que les clusters du data drift : c'est ce qui permet des noms distincts)
    k = max(2, min(cfg.PROJECTION_CLUSTERS or cluster_labels.auto_cluster_count(len(kept)), len(kept) // 10))
    say(f"regroupement en {k} clusters")
    km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, max_iter=80, random_state=cfg.RANDOM_SEED).fit(Z)
    cluster = km.labels_.astype(np.int16)
    centers = km.cluster_centers_.astype(np.float32)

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
    for j, repo_id in enumerate(kept):
        name, stars, _, year = attrs.get(repo_id) or (repo_id, 0, None, None)
        points.append((
            repo_id, name or repo_id, float(emb[j, 0]), float(emb[j, 1]), float(emb[j, 2]) if dims == 3 else None,
            int(cluster[j]), int(stars or 0), langs[j] if langs[j] in top_set else "other", int(year) if year else None,
        ))

    # 4) clusters : position (médiane de leurs points), taille, nom (mots distinctifs), langages, exemples
    say("nommage des clusters")
    names = [attrs.get(i, (i,))[0] or i for i in kept]
    named = {d["cluster"]: d for d in _name_clusters(conn, kept, cluster, k, rng, say)}
    examples = _examples(Z, centers, cluster, names)
    cluster_meta = []
    for c in range(k):
        members = np.where(cluster == c)[0]
        if len(members) == 0:
            continue
        info = named.get(c, {})
        center = np.median(emb[members], axis=0)
        top_langs = [lang for lang, _ in Counter(langs[m] for m in members).most_common(3)]
        label = info.get("label") or f"cluster {c}"
        cluster_meta.append({
            "cluster": c, "n": int(len(members)), "x": round(float(center[0]), 3), "y": round(float(center[1]), 3),
            **({"z": round(float(center[2]), 3)} if dims == 3 else {}),
            "label": label, "short": info.get("short") or label, "keywords": info.get("keywords", []),
            "top_topics": info.get("keywords", [])[:5], "top_languages": top_langs, "examples": examples.get(c, []),
        })
    mins, maxs = emb.min(axis=0), emb.max(axis=0)
    meta = {"clusters": cluster_meta, "languages": top + ["other"], "sampled": sampled,
            "bounds": {"min": [round(float(v), 3) for v in mins], "max": [round(float(v), 3) for v in maxs]},
            "duration_s": round(time.time() - t0, 1), "n_clusters": len(cluster_meta)}
    params = {"n_neighbors": cfg.PROJECTION_NEIGHBORS, "min_dist": cfg.PROJECTION_MIN_DIST, "metric": "euclidean",
              "space": f"PCA-{Z.shape[1]} de la baseline", "seed": cfg.RANDOM_SEED, "clusters": k}

    say("enregistrement")
    projection_id = viz.save_projection(conn, baseline_id, dims, params, meta, points)
    logger.info("Projection #%d enregistrée : %d points, %.0f s au total.", projection_id, len(points), time.time() - t0)
    return projection_id
