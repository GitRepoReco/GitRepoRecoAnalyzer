"""Baseline creation: a frozen snapshot of a sample of the embeddings table.

The encoder overwrites the vectors on every update (UPSERT on repository_id): without this snapshot, the initial state
would be lost. The baseline stores the reference sample ('eval' half), the PCA, the centroids, the thresholds,
probe repos with their neighbors of the time, and a snapshot of the corpus quality."""
import logging
from typing import Any

import numpy as np

import config as cfg
from database import queries
from database.results import save_baseline
from drift.structure import Baseline, fit_baseline

logger = logging.getLogger(__name__)
DBConn = Any


class InsufficientData(RuntimeError):
    pass


def build_baseline(conn: DBConn, name: str | None = None, activate: bool = True, force: bool = False) -> Baseline:
    ids = queries.fetch_embedded_ids(conn)
    conn.commit()
    if len(ids) < cfg.MIN_EMBEDDINGS_FOR_BASELINE:
        raise InsufficientData(
            f"{len(ids)} embeddings available (model {cfg.MODEL_NAME}): minimum {cfg.MIN_EMBEDDINGS_FOR_BASELINE} "
            "to learn a baseline (MIN_EMBEDDINGS_FOR_BASELINE)."
        )

    n_repos = queries.count_repositories(conn)
    conn.commit()
    coverage = len(ids) / max(n_repos, 1)
    if coverage < cfg.MIN_BASELINE_COVERAGE and not force:
        raise InsufficientData(
            f"Only {coverage:.0%} of the {n_repos} repos are encoded (minimum {cfg.MIN_BASELINE_COVERAGE:.0%}, "
            "MIN_BASELINE_COVERAGE): the encoder has not finished. A baseline frozen now would be biased and all "
            "the rest of the backfill would show up as drift. Wait for the encoding to finish, or force it (force=true).")

    # All repos encoded at this instant are part of the reference state: they will never be "new"
    queries.sync_seen(conn, initial=True)

    rng = np.random.default_rng(cfg.RANDOM_SEED)
    size = min(cfg.REFERENCE_SIZE, len(ids))
    chosen = [ids[i] for i in rng.choice(len(ids), size=size, replace=False)]
    logger.info("Baseline: sample of %d repos out of %d embeddings.", size, len(ids))

    data = queries.fetch_hashes_vectors(conn, chosen)
    kept = [i for i in chosen if i in data]
    X = np.vstack([data[i][1] for i in kept]).astype(np.float32)
    hashes = np.array([data[i][0] for i in kept])
    if X.shape[1] != cfg.EMBEDDING_DIM:
        raise ValueError(f"Embedding dimension {X.shape[1]} != EMBEDDING_DIM={cfg.EMBEDDING_DIM}.")
    # For safety: the encoder's vectors are already L2-normalized, the cosine metrics depend on it.
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    feats = queries.fetch_features(conn, kept)
    conn.commit()

    ts = queries.db_now(conn).strftime("%Y-%m-%d %H:%M")
    conn.commit()
    b = fit_baseline(
        name=name or f"baseline {ts} UTC", ids=np.array(kept), X=X, feats=feats, n_clusters=cfg.N_CLUSTERS,
        n_components=cfg.PCA_COMPONENTS, novelty_percentile=cfg.NOVELTY_PERCENTILE, seed=cfg.RANDOM_SEED, hashes=hashes,
    )

    # Probe repos: their neighbors of today are frozen to measure the stability of the recommendations later
    probe_idx = rng.choice(len(kept), size=min(cfg.PROBE_COUNT, len(kept)), replace=False)
    probes = []
    for i in probe_idx:
        neighbors = queries.knn(conn, X[i], cfg.PROBE_K, kept[i])
        probes.append({
            "id": kept[i], "name": str(feats["full_name"][i]),
            "neighbors": [n for n, _ in neighbors], "sims": [round(s, 5) for _, s in neighbors],
        })
    conn.commit()
    b.probes = probes

    quality = queries.corpus_quality(conn)
    conn.commit()
    config = {
        "reference_size": size, "n_clusters": int(len(b.centroids)), "n_components": int(b.pca_components.shape[0]),
        "novelty_percentile": cfg.NOVELTY_PERCENTILE, "seed": cfg.RANDOM_SEED, "embedding_dim": cfg.EMBEDDING_DIM,
        "app_version": cfg.APP_VERSION, "quality": quality,
    }
    baseline_id = save_baseline(conn, b, config, activate=activate)
    logger.info(
        "Baseline #%d saved: %d clusters, novelty threshold=%.4f, %d probes.",
        baseline_id, len(b.centroids), b.novelty_threshold, len(probes),
    )
    return b
