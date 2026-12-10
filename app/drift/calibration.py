"""Calibration: which metric value is "normal" when there is NO drift?

We answer empirically: we draw pairs of disjoint samples from the reference (which by
construction follow the same distribution) and measure the metric on each pair. The mean and standard deviation of these
values form the null distribution; the gap of the observed value to this distribution (z-score) sets the status.
Calibration is done at the same sample size as the real comparison (the metrics depend on it).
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
    z_score: float       # informative only (see grade): is NOT used to decide the status
    p_value: float
    status: str


def _gamma_pvalue(value: float, null_values: np.ndarray) -> float:
    """P(statistic >= value | no drift), Gamma distribution fitted by moments on the null values.

    The metrics used (JS, KS, MMD², Fréchet, centroid shift...) are quadratic deviations of the
    chi² type: positive, asymmetric, heavy-tailed. A Gaussian z-score strongly overestimates the significance
    (measured by simulation: ~19% of runs with a warning without any drift, versus ~5% with this Gamma distribution).
    A shift (loc) allows negative values (unbiased MMD²)."""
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
    # Safeguard: a value that stays within the range observed under H0 is never an alert
    if value <= float(np.max(null_values)):
        status = "ok"
    else:
        status = "alert" if p < P_ALERT else "warning" if p < P_WARN else "ok"
    return Graded(float(value), mean, std, float(z), p, status)


def draw_pair(rng: np.random.Generator, pool_size: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Two disjoint subsamples of size n (simple random)."""
    perm = rng.permutation(pool_size)
    return perm[:n], perm[n:2 * n]


def draw_pair_stratified(
    rng: np.random.Generator, pool_bins: np.ndarray, counts: dict[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Two disjoint subsamples with `counts[b]` points each in the stars bin b."""
    a_parts, b_parts = [], []
    for b, c in counts.items():
        members = rng.permutation(np.where(pool_bins == b)[0])
        a_parts.append(members[:c])
        b_parts.append(members[c:2 * c])
    return np.concatenate(a_parts), np.concatenate(b_parts)


def plan_matching(
    rng: np.random.Generator, window: Sample, ref: Sample, min_size: int, max_size: int, max_unmatched: float = 0.2
) -> tuple[np.ndarray, dict[int, int], float] | None:
    """Prepares the "equal popularity" comparison: subsamples the window so that, in each stars
    bin, the reference has at least 2x more points (a disjoint pair for the calibration + a real draw).

    Returns (indices of the window kept, counts per bin, share of the window with no equivalent in the
    reference) or None if the reference's support is insufficient."""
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
    """Metric values on `reps` disjoint pairs of the reference (simple if `counts` is None,
    stratified by stars bin otherwise)."""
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
