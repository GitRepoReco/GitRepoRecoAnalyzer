"""Métriques de dérive. Chaque métrique prend deux échantillons de même taille (A = référence, B = actuel)
et la baseline (PCA, clusters, seuil de nouveauté...), et renvoie un nombre : plus il est grand, plus les deux
échantillons diffèrent. Elles sont calibrées par drift/calibration.py."""
from typing import Callable

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from drift.sample import Sample
from drift.structure import Baseline

MetricFn = Callable[[Sample, Sample, Baseline], float]
SMOOTHING = 0.5  # lissage additif des histogrammes (évite les divisions par zéro dans la JS)


def _js(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    """Divergence de Jensen-Shannon (base 2, bornée dans [0, 1]) entre deux histogrammes."""
    p = counts_a + SMOOTHING
    q = counts_b + SMOOTHING
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------

def centroid_shift(a: Sample, b: Sample, ctx: Baseline) -> float:
    """1 - cos(moyenne A, moyenne B) : déplacement global du centre de gravité."""
    ma, mb = a.X.mean(axis=0), b.X.mean(axis=0)
    return float(1.0 - ma @ mb / max(np.linalg.norm(ma) * np.linalg.norm(mb), 1e-12))


def frechet(a: Sample, b: Sample, ctx: Baseline) -> float:
    """Distance de Fréchet (Wasserstein-2 entre gaussiennes ajustées) dans l'espace PCA :
    ||mu_a - mu_b||² + Tr(Sa + Sb - 2 (Sa Sb)^(1/2)). Tr((Sa Sb)^(1/2)) = somme des racines des valeurs propres de Sa Sb."""
    mu_a, mu_b = a.Z.mean(axis=0), b.Z.mean(axis=0)
    sa, sb = np.cov(a.Z, rowvar=False), np.cov(b.Z, rowvar=False)
    eig = np.linalg.eigvals(sa @ sb)
    trace_sqrt = np.sqrt(np.clip(eig.real, 0.0, None)).sum()
    return float(np.sum((mu_a - mu_b) ** 2) + np.trace(sa) + np.trace(sb) - 2.0 * trace_sqrt)


def mmd2(a: Sample, b: Sample, ctx: Baseline) -> float:
    """MMD² non biaisé, noyau RBF sur les vecteurs unitaires (distance² = 2 - 2cos)."""
    def gram(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.exp(-ctx.gamma * np.clip(2.0 - 2.0 * (x @ y.T), 0.0, None))

    n, m = len(a), len(b)
    kaa, kbb, kab = gram(a.X, a.X), gram(b.X, b.X), gram(a.X, b.X)
    term_a = (kaa.sum() - np.trace(kaa)) / (n * (n - 1))
    term_b = (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
    return float(term_a + term_b - 2.0 * kab.mean())


def c2st_auc(a: Sample, b: Sample, ctx: Baseline) -> float:
    """Test de classifieur : AUC (validation croisée 5 plis) d'une régression logistique qui doit
    distinguer A de B dans l'espace PCA normalisé. 0.5 = indiscernables ; 1.0 = totalement séparables."""
    scale = np.sqrt(np.maximum(ctx.pca_var, 1e-12))
    x = np.vstack([a.Z, b.Z]) / scale
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = LogisticRegression(C=1.0, max_iter=300)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_predict(clf, x, y, cv=cv, method="decision_function")
    return float(roc_auc_score(y, scores))


def cluster_js(a: Sample, b: Sample, ctx: Baseline) -> float:
    """JS entre la répartition de A et de B sur les clusters de référence."""
    k = len(ctx.centroids)
    return _js(np.bincount(a.cluster, minlength=k).astype(float), np.bincount(b.cluster, minlength=k).astype(float))


def novelty_rate(a: Sample, b: Sample, ctx: Baseline) -> float:
    """Part des points de B plus loin de leur centroïde que le percentile de référence (attendu : ~1 %)."""
    return float(np.mean(b.nn_dist > ctx.novelty_threshold))


EMBEDDING_METRICS: dict[str, MetricFn] = {
    "centroid_shift": centroid_shift,
    "frechet": frechet,
    "mmd2": mmd2,
    "c2st_auc": c2st_auc,
    "cluster_js": cluster_js,
    "novelty_rate": novelty_rate,
}


# ----------------------------------------------------------------------------
# Entrées brutes (couche 2)
# ----------------------------------------------------------------------------

def _ks(feature: str) -> MetricFn:
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        return float(ks_2samp(a.feats[feature], b.feats[feature]).statistic)
    return fn


def _hist_js(feature: str, vocab_of: Callable[[Baseline], list], cast: Callable) -> MetricFn:
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        vocab = {v: i for i, v in enumerate(vocab_of(ctx))}
        other = len(vocab)

        def hist(s: Sample) -> np.ndarray:
            idx = np.array([vocab.get(cast(v), other) for v in s.feats[feature]], dtype=int)
            return np.bincount(idx, minlength=other + 1).astype(float)

        return _js(hist(a), hist(b))
    return fn


INPUT_METRICS: dict[str, MetricFn] = {
    "ks_stars": _ks("stars"),
    "ks_readme_len": _ks("readme_len"),
    "ks_desc_len": _ks("desc_len"),
    "ks_n_topics": _ks("n_topics"),
    "js_language": _hist_js("language", lambda c: c.language_vocab, str),
    "js_created_year": _hist_js("created_year", lambda c: c.year_vocab, int),
}
