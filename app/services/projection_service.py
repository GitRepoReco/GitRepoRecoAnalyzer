"""UMAP projection of ALL the embeddings (scatter plot), grouped into fine clusters named by their distinctive words.

Memory: the vectors (768 dimensions) are never all in memory. They are read in batches, projected right away
into the baseline's PCA space (64 dimensions), then discarded: 150,000 repos fit in ~40 MB. UMAP and the clustering
(mini-batch KMeans) work on this reduced space; the names come from the repos' text (cluster_labels.py). The database is only read in batches of 2,000 repos, and written once,
in one transaction, to the analyzer schema."""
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
LANGUAGE_VOCAB = 24            # languages named in the legend; the others fall into "other"


def _umap(n_components: int, seed: int):
    import umap                                    # late import: heavy (numba) and useless for the rest of the API

    kwargs = dict(n_components=n_components, n_neighbors=cfg.PROJECTION_NEIGHBORS, min_dist=cfg.PROJECTION_MIN_DIST,
                  metric="euclidean", random_state=seed, low_memory=True, verbose=False)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:   # umap-learn >= 0.6: keeps the 0.5 behavior
        kwargs["compatibility_layout"] = True
    return umap.UMAP(**kwargs)


def _name_clusters(conn, ids: list[str], cluster: np.ndarray, k: int, rng: np.random.Generator, say) -> list[dict]:
    """Names the clusters: vocabulary chosen on a sample, then terms counted over ALL the repos, in batches."""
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
        say(f"cluster names: {min(i + step, n)}/{n} repos read")
    return cluster_labels.label_clusters(counts, np.bincount(cluster, minlength=k), vocab)


def _examples(Z: np.ndarray, centers: np.ndarray, cluster: np.ndarray, names: list[str], per_cluster: int = 3) -> dict[int, list[str]]:
    """The repos closest to the center of each cluster (the most representative)."""
    d = np.linalg.norm(Z - centers[cluster], axis=1)
    order = np.lexsort((d, cluster))
    out: dict[int, list[str]] = {}
    for idx in order:
        lst = out.setdefault(int(cluster[idx]), [])
        if len(lst) < per_cluster:
            lst.append(names[idx])
    return out


def build_projection(conn, baseline: Baseline, baseline_id: int | None, progress=None) -> list[int]:
    """Projects all the embeddings once per dimension of cfg.PROJECTION_DIMS (default 2D and 3D). The clustering and the names are computed
    once and shared: a cluster has the same label in both views, only its position differs. Returns the ids of the projections saved."""
    t0 = time.time()
    say = progress or (lambda msg: None)
    rng = np.random.default_rng(cfg.RANDOM_SEED)

    ids = queries.fetch_embedded_ids(conn)
    conn.commit()
    if len(ids) < cfg.PROJECTION_MIN_POINTS:
        raise InsufficientData(f"{len(ids)} embeddings: minimum {cfg.PROJECTION_MIN_POINTS} for a projection.")
    sampled = len(ids) > cfg.PROJECTION_MAX_POINTS
    if sampled:
        ids = [ids[i] for i in sorted(rng.choice(len(ids), size=cfg.PROJECTION_MAX_POINTS, replace=False))]
    say(f"{len(ids)} repos to project")

    # 1) vectors -> PCA space, in batches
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
        raise InsufficientData(f"{len(kept)} readable embeddings: minimum {cfg.PROJECTION_MIN_POINTS} for a projection.")
    t_load = time.time()
    logger.info("Projection: %d vectors read in %.0f s.", len(kept), t_load - t0)

    # 1 bis) fine clustering (finer than the data drift clusters: this is what allows distinct names)
    k = max(2, min(cfg.PROJECTION_CLUSTERS or cluster_labels.auto_cluster_count(len(kept)), len(kept) // 10))
    say(f"clustering into {k} clusters")
    km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, max_iter=80, random_state=cfg.RANDOM_SEED).fit(Z)
    cluster = km.labels_.astype(np.int16)
    centers = km.cluster_centers_.astype(np.float32)

    # 2) display attributes (without README) + language vocabulary
    attrs = queries.fetch_viz_attrs(conn, kept)
    langs = [(attrs.get(i) or (None, None, None, None))[2] or "unknown" for i in kept]
    top = [lang for lang, _ in Counter(langs).most_common(LANGUAGE_VOCAB)]
    top_set = set(top)

    # 3) cluster names (distinctive words) and examples: independent of the dimension
    say("naming the clusters")
    names = [attrs.get(i, (i,))[0] or i for i in kept]
    named = {d["cluster"]: d for d in _name_clusters(conn, kept, cluster, k, rng, say)}
    examples = _examples(Z, centers, cluster, names)
    members_of = {c: np.where(cluster == c)[0] for c in range(k)}

    # 4) one UMAP per dimension, saved as soon as it is computed (the 2D map is usable while the 3D one is still running)
    saved: list[int] = []
    for dims in cfg.PROJECTION_DIMS:
        t_umap = time.time()
        say(f"computing UMAP {dims}D")
        emb = _umap(dims, cfg.RANDOM_SEED).fit_transform(Z).astype(np.float32)
        logger.info("Projection: UMAP %dD in %.0f s.", dims, time.time() - t_umap)
        points = []
        for j, repo_id in enumerate(kept):
            name, stars, _, year = attrs.get(repo_id) or (repo_id, 0, None, None)
            points.append((
                repo_id, name or repo_id, float(emb[j, 0]), float(emb[j, 1]), float(emb[j, 2]) if dims == 3 else None,
                int(cluster[j]), int(stars or 0), langs[j] if langs[j] in top_set else "other", int(year) if year else None,
            ))
        cluster_meta = []
        for c in range(k):
            members = members_of[c]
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
                  "space": f"PCA-{Z.shape[1]} of the baseline", "seed": cfg.RANDOM_SEED, "clusters": k}
        say(f"saving the {dims}D projection")
        projection_id = viz.save_projection(conn, baseline_id, dims, params, meta, points)
        saved.append(projection_id)
        logger.info("Projection #%d (%dD) saved: %d points, %.0f s in total.", projection_id, dims, len(points), time.time() - t0)
        del emb, points
    return saved
