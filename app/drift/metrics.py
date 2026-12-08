"""Métriques de dérive. Chaque métrique prend deux échantillons de même taille (A = référence, B = actuel)
et la baseline (PCA, clusters, seuil de nouveauté...), et renvoie un nombre : plus il est grand, plus les deux
échantillons diffèrent. Elles sont calibrées par drift/calibration.py."""
from typing import Callable

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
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


def _psi(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    """Population Stability Index entre deux histogrammes : somme((q - p) * ln(q / p)), p = référence, q = actuel.
    0 = identiques ; repères usuels du scoring : < 0,1 stable, 0,1-0,25 modéré, > 0,25 fort."""
    p = counts_a + SMOOTHING
    q = counts_b + SMOOTHING
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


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


def sliced_w1(a: Sample, b: Sample, ctx: Baseline) -> float:
    """Wasserstein-1 (distance du « terrassier ») moyennée sur les axes PCA, chaque axe étant exprimé en écarts-types de A :
    de combien, en moyenne, faut-il déplacer la distribution de A sur chaque axe pour obtenir celle de B."""
    sd = np.maximum(a.Z.std(axis=0), 1e-12)
    return float(np.mean([wasserstein_distance(a.Z[:, j], b.Z[:, j]) / sd[j] for j in range(a.Z.shape[1])]))


EMBEDDING_METRICS: dict[str, MetricFn] = {
    "centroid_shift": centroid_shift,
    "frechet": frechet,
    "mmd2": mmd2,
    "c2st_auc": c2st_auc,
    "cluster_js": cluster_js,
    "novelty_rate": novelty_rate,
    "sliced_w1": sliced_w1,
}


# ----------------------------------------------------------------------------
# Entrées brutes (couche 2)
# ----------------------------------------------------------------------------

def _ks(feature: str) -> MetricFn:
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        return float(ks_2samp(a.feats[feature], b.feats[feature]).statistic)
    return fn


def _psi_num(feature: str, bins: int = 10) -> MetricFn:
    """PSI sur une variable numérique : tranches = déciles de la référence (A)."""
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        xa, xb = np.asarray(a.feats[feature], dtype=float), np.asarray(b.feats[feature], dtype=float)
        edges = np.unique(np.quantile(xa, np.linspace(0, 1, bins + 1)[1:-1]))
        k = len(edges) + 1
        ca = np.bincount(np.searchsorted(edges, xa, side="right"), minlength=k).astype(float)
        cb = np.bincount(np.searchsorted(edges, xb, side="right"), minlength=k).astype(float)
        return _psi(ca, cb)
    return fn


def _w1(feature: str, log: bool) -> MetricFn:
    """Wasserstein-1 sur une variable numérique (en log1p pour les grandeurs à queue lourde : stars, longueurs)."""
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        xa, xb = np.asarray(a.feats[feature], dtype=float), np.asarray(b.feats[feature], dtype=float)
        if log:
            xa, xb = np.log1p(np.clip(xa, 0, None)), np.log1p(np.clip(xb, 0, None))
        return float(wasserstein_distance(xa, xb))
    return fn


def _hist_metric(feature: str, vocab_of: Callable[[Baseline], list], cast: Callable, dist: Callable) -> MetricFn:
    """Distance (JS ou PSI) entre les histogrammes d'une variable catégorielle, sur le vocabulaire de la baseline
    (+ une case « autres »)."""
    def fn(a: Sample, b: Sample, ctx: Baseline) -> float:
        vocab = {v: i for i, v in enumerate(vocab_of(ctx))}
        other = len(vocab)

        def hist(s: Sample) -> np.ndarray:
            idx = np.array([vocab.get(cast(v), other) for v in s.feats[feature]], dtype=int)
            return np.bincount(idx, minlength=other + 1).astype(float)

        return dist(hist(a), hist(b))
    return fn


def _hist_js(feature: str, vocab_of: Callable[[Baseline], list], cast: Callable) -> MetricFn:
    return _hist_metric(feature, vocab_of, cast, _js)


INPUT_METRICS: dict[str, MetricFn] = {
    "ks_stars": _ks("stars"),
    "ks_readme_len": _ks("readme_len"),
    "ks_desc_len": _ks("desc_len"),
    "ks_n_topics": _ks("n_topics"),
    "js_language": _hist_js("language", lambda c: c.language_vocab, str),
    "js_created_year": _hist_js("created_year", lambda c: c.year_vocab, int),
    # PSI (indice de stabilité de population) et Wasserstein-1, en complément des KS / JS
    "psi_stars": _psi_num("stars"),
    "psi_readme_len": _psi_num("readme_len"),
    "psi_desc_len": _psi_num("desc_len"),
    "psi_n_topics": _psi_num("n_topics"),
    "psi_language": _hist_metric("language", lambda c: c.language_vocab, str, _psi),
    "psi_created_year": _hist_metric("created_year", lambda c: c.year_vocab, int, _psi),
    "w1_stars": _w1("stars", log=True),
    "w1_readme_len": _w1("readme_len", log=True),
    "w1_desc_len": _w1("desc_len", log=True),
    "w1_n_topics": _w1("n_topics", log=True),
    "w1_created_year": _w1("created_year", log=False),
}
