"""Baseline : structure apprise sur la référence (PCA, clusters, seuils) et sérialisation."""
import io
import json
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from drift.sample import Sample

# Caractéristiques d'entrée conservées pour l'échantillon d'évaluation de la baseline
EVAL_FEATURES = ("stars", "readme_len", "desc_len", "n_topics", "created_year", "language")
LANGUAGE_VOCAB_SIZE = 30
# Tranches de stars pour la stratification (le collecteur parcourt le corpus par paliers de stars)
STAR_BIN_EDGES = np.array([100, 200, 300, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000])


def star_bins(stars: np.ndarray) -> np.ndarray:
    return np.digitize(stars, STAR_BIN_EDGES)


@dataclass
class Baseline:
    name: str
    pca_mean: np.ndarray
    pca_components: np.ndarray       # k x d
    pca_var: np.ndarray              # variance expliquée par composante
    centroids: np.ndarray            # c x d, normalisés L2
    ref_shares: np.ndarray           # part de chaque cluster dans la référence (échantillon eval)
    novelty_threshold: float         # percentile des distances au centroïde le plus proche (échantillon eval)
    gamma: float                     # largeur du noyau RBF (heuristique de la médiane)
    fit_ids: np.ndarray
    eval_hashes: np.ndarray          # text_hash de l'encodeur pour chaque point de eval (détection de changement d'encodeur)
    eval: Sample                     # échantillon "propre" servant de côté référence et de calibration
    language_vocab: list[str]
    year_vocab: list[int]
    cluster_labels: list[dict] = field(default_factory=list)
    probes: list[dict] = field(default_factory=list)
    id: int | None = None

    @property
    def all_ids(self) -> set[str]:
        return set(self.fit_ids.tolist()) | set(self.eval.ids.tolist())

    def project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.pca_mean) @ self.pca_components.T

    def assign(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sims = X @ self.centroids.T
        cluster = sims.argmax(axis=1)
        return cluster, 1.0 - sims[np.arange(len(X)), cluster]

    def make_sample(self, ids, X: np.ndarray, feats: dict[str, np.ndarray]) -> Sample:
        cluster, nn_dist = self.assign(X)
        return Sample(ids=np.asarray(ids), X=X, Z=self.project(X), cluster=cluster, nn_dist=nn_dist, feats=feats)


def fit_baseline(
    name: str,
    ids: np.ndarray,
    X: np.ndarray,
    feats: dict[str, np.ndarray],
    n_clusters: int,
    n_components: int,
    novelty_percentile: float,
    seed: int,
    hashes: np.ndarray | None = None,
) -> Baseline:
    """Sépare la référence en deux moitiés : `fit` (apprentissage PCA / k-means) et `eval`.

    Toutes les comparaisons et la calibration se font sur `eval`, jamais vue à l'apprentissage :
    sans cela, les points de référence seraient "in-sample" et les nouveaux points "out-of-sample",
    ce qui fausserait (biais optimiste) toutes les distances au centroïde.
    """
    n = len(ids)
    if n < 200:
        raise ValueError(f"Référence trop petite ({n} vecteurs) pour apprendre une baseline.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    fit_idx, eval_idx = perm[:half], perm[half:]
    X_fit, X_eval = X[fit_idx], X[eval_idx]

    k_pca = min(n_components, X.shape[1], half - 1)
    pca = PCA(n_components=k_pca, random_state=seed).fit(X_fit)

    k_clusters = max(2, min(n_clusters, half // 20))
    km = KMeans(n_clusters=k_clusters, n_init=3, random_state=seed).fit(X_fit)
    centroids = km.cluster_centers_ / np.maximum(np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True), 1e-12)

    # Heuristique de la médiane pour la largeur du noyau RBF du MMD (distance² = 2 - 2cos sur vecteurs unitaires)
    sub = X_fit[rng.choice(half, size=min(1000, half), replace=False)]
    sq = np.clip(2.0 - 2.0 * (sub @ sub.T), 0.0, None)
    median_sq = float(np.median(sq[np.triu_indices_from(sq, k=1)]))
    gamma = 1.0 / (2.0 * max(median_sq, 1e-12))

    eval_feats = {k: feats[k][eval_idx] for k in EVAL_FEATURES}
    languages, counts = np.unique(eval_feats["language"].astype(str), return_counts=True)
    language_vocab = languages[np.argsort(-counts)][:LANGUAGE_VOCAB_SIZE].tolist()
    year_vocab = sorted({int(y) for y in eval_feats["created_year"]})

    proto = Baseline(
        name=name, pca_mean=pca.mean_.astype(np.float32), pca_components=pca.components_.astype(np.float32),
        pca_var=pca.explained_variance_.astype(np.float32), centroids=centroids.astype(np.float32),
        ref_shares=np.zeros(k_clusters), novelty_threshold=0.0, gamma=gamma, fit_ids=ids[fit_idx],
        eval_hashes=(hashes[eval_idx] if hashes is not None else np.array([""] * len(eval_idx))),
        eval=None, language_vocab=language_vocab, year_vocab=year_vocab,  # type: ignore[arg-type]
    )
    eval_sample = proto.make_sample(ids[eval_idx], X_eval, eval_feats)
    proto.eval = eval_sample
    proto.ref_shares = np.bincount(eval_sample.cluster, minlength=k_clusters) / len(eval_sample)
    proto.novelty_threshold = float(np.percentile(eval_sample.nn_dist, novelty_percentile))
    proto.cluster_labels = label_clusters(proto, ids, X, feats)
    return proto


def label_clusters(b: Baseline, ids: np.ndarray, X: np.ndarray, feats: dict[str, np.ndarray]) -> list[dict]:
    """Décrit chaque cluster (topics et langages dominants, repos les plus centraux) pour l'interprétation."""
    sims = X @ b.centroids.T
    cluster = sims.argmax(axis=1)
    labels = []
    for c in range(len(b.centroids)):
        members = np.where(cluster == c)[0]
        topics: dict[str, int] = {}
        langs: dict[str, int] = {}
        for i in members:
            for t in feats["topics"][i]:
                topics[t] = topics.get(t, 0) + 1
            langs[feats["language"][i]] = langs.get(feats["language"][i], 0) + 1
        central = members[np.argsort(-sims[members, c])][:3]
        labels.append({
            "cluster": c,
            "share": round(len(members) / len(ids), 4),
            "top_topics": [t for t, _ in sorted(topics.items(), key=lambda kv: -kv[1])[:5]],
            "top_languages": [lang for lang, _ in sorted(langs.items(), key=lambda kv: -kv[1])[:3]],
            "examples": [str(feats["full_name"][i]) for i in central],
        })
    return labels


# ----------------------------------------------------------------------------
# Sérialisation : tableaux numpy -> npz (BYTEA), métadonnées lisibles -> JSONB
# ----------------------------------------------------------------------------

def to_storage(b: Baseline) -> tuple[bytes, dict]:
    buf = io.BytesIO()
    arrays = {
        "pca_mean": b.pca_mean, "pca_components": b.pca_components, "pca_var": b.pca_var,
        "centroids": b.centroids, "ref_shares": b.ref_shares, "fit_ids": b.fit_ids.astype(str),
        "eval_ids": b.eval.ids.astype(str), "eval_hashes": b.eval_hashes.astype(str), "eval_X": b.eval.X.astype(np.float32),
    }
    for name in EVAL_FEATURES:
        v = b.eval.feats[name]
        arrays[f"eval_{name}"] = v.astype(str) if name == "language" else v
    np.savez_compressed(buf, **arrays)
    meta = {
        "novelty_threshold": b.novelty_threshold, "gamma": b.gamma, "language_vocab": b.language_vocab,
        "year_vocab": b.year_vocab, "cluster_labels": b.cluster_labels, "probes": b.probes,
        "n_fit": int(len(b.fit_ids)), "n_eval": int(len(b.eval)),
        "n_clusters": int(len(b.centroids)), "n_components": int(b.pca_components.shape[0]),
    }
    return buf.getvalue(), json.loads(json.dumps(meta))


def from_storage(name: str, blob: bytes, meta: dict, baseline_id: int | None = None) -> Baseline:
    npz = np.load(io.BytesIO(bytes(blob)), allow_pickle=False)
    b = Baseline(
        name=name, pca_mean=npz["pca_mean"], pca_components=npz["pca_components"], pca_var=npz["pca_var"],
        centroids=npz["centroids"], ref_shares=npz["ref_shares"], novelty_threshold=float(meta["novelty_threshold"]),
        gamma=float(meta["gamma"]), fit_ids=npz["fit_ids"], eval_hashes=npz["eval_hashes"], eval=None,  # type: ignore[arg-type]
        language_vocab=list(meta["language_vocab"]), year_vocab=[int(y) for y in meta["year_vocab"]],
        cluster_labels=meta.get("cluster_labels", []), probes=meta.get("probes", []), id=baseline_id,
    )
    feats = {name_: npz[f"eval_{name_}"] for name_ in EVAL_FEATURES}
    feats["language"] = feats["language"].astype(object)
    b.eval = b.make_sample(npz["eval_ids"], npz["eval_X"], feats)
    return b
