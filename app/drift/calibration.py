"""Calibration : quelle valeur de métrique est "normale" quand il n'y a PAS de dérive ?

On répond empiriquement : on tire des paires d'échantillons disjoints dans la référence (qui suivent par
construction la même distribution) et on mesure la métrique sur chaque paire. La moyenne et l'écart-type de ces
valeurs forment la loi nulle ; l'écart de la valeur observée à cette loi (z-score) fixe le statut.
La calibration se fait à la même taille d'échantillon que la comparaison réelle (les métriques en dépendent).
"""
from dataclasses import dataclass

import numpy as np

from scipy.stats import gamma as gamma_dist

from config import P_ALERT, P_WARN
from drift.metrics import MetricFn
from drift.sample import Sample
from drift.structure import Baseline, star_bins


@dataclass
class Graded:
    value: float
    null_mean: float
    null_std: float
    z_score: float       # informatif seulement (voir grade) : ne sert PAS à décider du statut
    p_value: float
    status: str


def _gamma_pvalue(value: float, null_values: np.ndarray) -> float:
    """P(statistique >= value | pas de dérive), loi Gamma ajustée par moments sur les valeurs du null.

    Les métriques utilisées (JS, KS, MMD², Fréchet, décalage de centroïde...) sont des écarts quadratiques de type
    chi² : positifs, asymétriques, à queue lourde. Un z-score gaussien y surestime fortement la significativité
    (mesuré par simulation : ~19 % de runs avec warning sans aucune dérive, contre ~5 % avec cette loi Gamma).
    Un décalage (loc) autorise les valeurs négatives (MMD² non biaisé)."""
    std = float(np.std(null_values, ddof=1)) if len(null_values) > 1 else 0.0
    loc = float(np.min(null_values)) - std
    x = null_values - loc
    mean, var = float(np.mean(x)), max(float(np.var(x, ddof=1)) if len(x) > 1 else 0.0, 1e-18)
    if mean <= 0:
        return 1.0
    shape, scale = mean * mean / var, var / mean
    return float(gamma_dist.sf(value - loc, a=shape, scale=scale))


def grade(value: float, null_values: np.ndarray) -> Graded:
    mean = float(np.mean(null_values))
    std = float(np.std(null_values, ddof=1)) if len(null_values) > 1 else 0.0
    z = (value - mean) / max(std, 0.1 * abs(mean), 1e-9)
    p = _gamma_pvalue(value, null_values)
    # Garde-fou : une valeur qui reste dans la plage observée sous H0 n'est jamais une alerte
    if value <= float(np.max(null_values)):
        status = "ok"
    else:
        status = "alert" if p < P_ALERT else "warning" if p < P_WARN else "ok"
    return Graded(float(value), mean, std, float(z), p, status)


def draw_pair(rng: np.random.Generator, pool_size: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Deux sous-échantillons disjoints de taille n (aléatoires simples)."""
    perm = rng.permutation(pool_size)
    return perm[:n], perm[n:2 * n]


def draw_pair_stratified(
    rng: np.random.Generator, pool_bins: np.ndarray, counts: dict[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Deux sous-échantillons disjoints avec `counts[b]` points chacun dans la tranche de stars b."""
    a_parts, b_parts = [], []
    for b, c in counts.items():
        members = rng.permutation(np.where(pool_bins == b)[0])
        a_parts.append(members[:c])
        b_parts.append(members[c:2 * c])
    return np.concatenate(a_parts), np.concatenate(b_parts)


def plan_matching(
    rng: np.random.Generator, window: Sample, ref: Sample, min_size: int, max_size: int, max_unmatched: float = 0.2
) -> tuple[np.ndarray, dict[int, int], float] | None:
    """Prépare la comparaison "à popularité égale" : sous-échantillonne la fenêtre pour que, dans chaque tranche
    de stars, la référence ait au moins 2x plus de points (une paire disjointe pour la calibration + un tirage réel).

    Renvoie (indices de la fenêtre retenus, effectifs par tranche, part de la fenêtre sans équivalent dans la
    référence) ou None si le support de la référence est insuffisant."""
    w_bins, r_bins = star_bins(window.feats["stars"]), star_bins(ref.feats["stars"])
    avail = {int(b): int((r_bins == b).sum()) for b in np.unique(r_bins)}
    matchable = np.array([int(b) in avail for b in w_bins])
    unmatched = 1.0 - float(matchable.mean()) if len(matchable) else 1.0
    if unmatched > max_unmatched:
        return None
    candidates = np.where(matchable)[0]

    n = min(len(candidates), max_size)
    while n >= min_size:
        pick = rng.choice(candidates, size=n, replace=False)
        bins, cnt = np.unique(w_bins[pick], return_counts=True)
        counts = {int(b): int(c) for b, c in zip(bins, cnt)}
        if all(2 * c <= avail[b] for b, c in counts.items()):
            return pick, counts, unmatched
        n = int(n * 0.85)
    return None


def null_distribution(
    ref: Sample, ctx: Baseline, metrics: dict[str, MetricFn], reps: int, rng: np.random.Generator,
    n: int | None = None, counts: dict[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Valeurs des métriques sur `reps` paires disjointes de la référence (simples si `counts` est None,
    stratifiées par tranche de stars sinon)."""
    out: dict[str, list[float]] = {name: [] for name in metrics}
    ref_bins = star_bins(ref.feats["stars"]) if counts is not None else None
    for _ in range(reps):
        if counts is None:
            ia, ib = draw_pair(rng, len(ref), int(n))
        else:
            ia, ib = draw_pair_stratified(rng, ref_bins, counts)
        a, b = ref.take(ia), ref.take(ib)
        for name, fn in metrics.items():
            out[name].append(fn(a, b, ctx))
    return {k: np.array(v) for k, v in out.items()}
