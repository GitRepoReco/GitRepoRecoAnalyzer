"""Création de la baseline : photographie figée d'un échantillon de la table d'embeddings.

L'encodeur écrase les vecteurs à chaque mise à jour (UPSERT sur repository_id) : sans ce snapshot, l'état initial
serait perdu. La baseline stocke l'échantillon de référence (moitié 'eval'), la PCA, les centroïdes, les seuils,
des repos-sondes avec leurs voisins de l'époque, et un instantané de qualité du corpus."""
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
            f"{len(ids)} embeddings disponibles (modèle {cfg.MODEL_NAME}) : minimum {cfg.MIN_EMBEDDINGS_FOR_BASELINE} "
            "pour apprendre une baseline (MIN_EMBEDDINGS_FOR_BASELINE)."
        )

    n_repos = queries.count_repositories(conn)
    conn.commit()
    coverage = len(ids) / max(n_repos, 1)
    if coverage < cfg.MIN_BASELINE_COVERAGE and not force:
        raise InsufficientData(
            f"Seulement {coverage:.0%} des {n_repos} repos sont encodés (minimum {cfg.MIN_BASELINE_COVERAGE:.0%}, "
            "MIN_BASELINE_COVERAGE) : l'encodeur n'a pas fini. Une baseline figée maintenant serait biaisée et tout "
            "le reste du backfill apparaîtrait comme de la dérive. Attendre la fin de l'encodage, ou forcer (force=true).")

    # Tous les repos encodés à cet instant font partie de l'état de référence : ils ne seront jamais "nouveaux"
    queries.sync_seen(conn, initial=True)

    rng = np.random.default_rng(cfg.RANDOM_SEED)
    size = min(cfg.REFERENCE_SIZE, len(ids))
    chosen = [ids[i] for i in rng.choice(len(ids), size=size, replace=False)]
    logger.info("Baseline : échantillon de %d repos sur %d embeddings.", size, len(ids))

    data = queries.fetch_hashes_vectors(conn, chosen)
    kept = [i for i in chosen if i in data]
    X = np.vstack([data[i][1] for i in kept]).astype(np.float32)
    hashes = np.array([data[i][0] for i in kept])
    if X.shape[1] != cfg.EMBEDDING_DIM:
        raise ValueError(f"Dimension des embeddings {X.shape[1]} != EMBEDDING_DIM={cfg.EMBEDDING_DIM}.")
    # Par sécurité : les vecteurs de l'encodeur sont déjà normalisés L2, les métriques cosinus en dépendent.
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    feats = queries.fetch_features(conn, kept)
    conn.commit()

    ts = queries.db_now(conn).strftime("%Y-%m-%d %H:%M")
    conn.commit()
    b = fit_baseline(
        name=name or f"baseline {ts} UTC", ids=np.array(kept), X=X, feats=feats, n_clusters=cfg.N_CLUSTERS,
        n_components=cfg.PCA_COMPONENTS, novelty_percentile=cfg.NOVELTY_PERCENTILE, seed=cfg.RANDOM_SEED, hashes=hashes,
    )

    # Repos-sondes : on fige leurs voisins d'aujourd'hui pour mesurer plus tard la stabilité des recommandations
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
        "Baseline #%d enregistrée : %d clusters, seuil de nouveauté=%.4f, %d sondes.",
        baseline_id, len(b.centroids), b.novelty_threshold, len(probes),
    )
    return b
