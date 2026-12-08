"""Tests unitaires du coeur statistique (aucune base de données requise)."""
import numpy as np
import pytest

from drift.calibration import grade, null_distribution, plan_matching
from drift.emerging import find_emerging_clusters
from drift.metrics import EMBEDDING_METRICS, INPUT_METRICS
from drift.structure import fit_baseline, from_storage, to_storage

DIM = 32


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_data(n, seed, topics, weights=None, extra_dir=None, extra_share=0.0):
    r = np.random.default_rng(seed)
    t = r.choice(len(topics), size=n, p=weights)
    X = _unit(topics[t] + 0.5 * r.normal(size=(n, DIM)) / np.sqrt(DIM) * 2)
    if extra_dir is not None:
        m = int(extra_share * n)
        X[:m] = _unit(extra_dir + 0.5 * r.normal(size=(m, DIM)) / np.sqrt(DIM) * 2)
    stars = (100 + np.exp(r.normal(5.5, 1.3, n))).astype(int)
    feats = {
        "full_name": np.array([f"o/r{i}" for i in range(n)], dtype=object),
        "stars": stars.astype(float), "readme_len": np.exp(r.normal(6.5, 0.8, n)),
        "desc_len": r.integers(10, 150, n).astype(float), "n_topics": r.integers(0, 6, n).astype(float),
        "created_year": r.integers(2015, 2026, n), "language": np.array(["Python", "Go", "Rust"], dtype=object)[r.integers(0, 3, n)],
        "topics": np.array([["t%d" % k] for k in t], dtype=object),
    }
    return np.array([f"id{seed}_{i}" for i in range(n)]), X.astype(np.float32), feats


@pytest.fixture(scope="module")
def world():
    r = np.random.default_rng(0)
    topics = _unit(r.normal(size=(12, DIM)))
    ids, X, feats = make_data(4000, 1, topics)
    b = fit_baseline("t", ids, X, feats, n_clusters=12, n_components=16, novelty_percentile=99, seed=0,
                     hashes=np.array(["h"] * len(ids)))
    return topics, b


def test_baseline_split_and_threshold(world):
    _, b = world
    assert len(b.fit_ids) == 2000 and len(b.eval) == 2000
    assert not set(b.fit_ids) & set(b.eval.ids), "fit et eval doivent être disjoints"
    # par construction, ~1 % de l'échantillon d'évaluation dépasse le seuil de nouveauté
    assert abs(np.mean(b.eval.nn_dist > b.novelty_threshold) - 0.01) < 0.005


def test_storage_roundtrip(world):
    _, b = world
    blob, meta = to_storage(b)
    b2 = from_storage("t", blob, meta, 1)
    assert np.allclose(b.centroids, b2.centroids) and np.array_equal(b.eval.ids, b2.eval.ids)
    assert np.allclose(b.eval.Z, b2.eval.Z, atol=1e-4)
    assert b2.novelty_threshold == pytest.approx(b.novelty_threshold)


def test_same_distribution_is_not_flagged(world):
    topics, b = world
    ids, X, feats = make_data(800, 5, topics)
    win = b.make_sample(ids, X, feats)
    rng = np.random.default_rng(0)
    metrics = {**INPUT_METRICS, **EMBEDDING_METRICS}
    null = null_distribution(b.eval, b, metrics, 15, rng, n=800)
    ref = b.eval.take(rng.choice(len(b.eval), 800, replace=False))
    alerts = [name for name, fn in metrics.items() if grade(fn(ref, win, b), null[name]).status == "alert"]
    assert alerts == []


def test_shifted_distribution_is_flagged(world):
    topics, b = world
    w = np.ones(len(topics)); w[:3] = 8; w /= w.sum()           # certains sujets deviennent dominants
    ids, X, feats = make_data(800, 6, topics, weights=w)
    win = b.make_sample(ids, X, feats)
    rng = np.random.default_rng(0)
    null = null_distribution(b.eval, b, EMBEDDING_METRICS, 15, rng, n=800)
    ref = b.eval.take(rng.choice(len(b.eval), 800, replace=False))
    assert grade(EMBEDDING_METRICS["cluster_js"](ref, win, b), null["cluster_js"]).status == "alert"
    assert grade(EMBEDDING_METRICS["mmd2"](ref, win, b), null["mmd2"]).status == "alert"


def test_emerging_cluster_is_found_with_full_extent(world):
    topics, b = world
    new_dir = _unit(np.random.default_rng(99).normal(size=DIM))
    ids, X, feats = make_data(800, 7, topics, extra_dir=new_dir, extra_share=0.15)
    win = b.make_sample(ids, X, feats)
    res = find_emerging_clusters(win, b, min_points=50, min_cluster_size=15)
    assert res["analyzed"] and len(res["clusters"]) >= 1
    assert res["clusters"][0]["size"] >= 0.8 * 120            # ~120 repos injectés : le groupe est retrouvé en entier


def test_no_emerging_cluster_without_new_topic(world):
    topics, b = world
    ids, X, feats = make_data(800, 8, topics)
    win = b.make_sample(ids, X, feats)
    assert find_emerging_clusters(win, b, min_points=50, min_cluster_size=15)["clusters"] == []


def test_grade_requires_leaving_the_null_range():
    null = np.array([0.10, 0.11, 0.12, 0.10, 0.11])
    assert grade(0.115, null).status == "ok"                   # dans la plage observée sous H0 : jamais d'alerte
    assert grade(0.5, null).status == "alert"


def test_plan_matching_balances_star_tiers(world):
    topics, b = world
    ids, X, feats = make_data(600, 9, topics)
    feats["stars"] = np.full(600, 150.0)                        # tout dans une seule tranche de stars
    win = b.make_sample(ids, X, feats)
    plan = plan_matching(np.random.default_rng(0), win, b.eval, min_size=100, max_size=500)
    assert plan is not None
    pick, counts, unmatched = plan
    assert len(pick) <= 500 and sum(counts.values()) == len(pick) and unmatched == 0.0



def test_psi_and_w1_react_to_a_shift_in_stars(world):
    topics, b = world
    ids, X, feats = make_data(800, 7, topics)
    same = b.make_sample(ids, X, feats)
    shifted = b.make_sample(ids, X, {**feats, "stars": np.asarray(feats["stars"]) * 30 + 5})
    ref = b.eval.take(np.random.default_rng(1).choice(len(b.eval), 800, replace=False))
    for name in ("psi_stars", "w1_stars"):
        fn = INPUT_METRICS[name]
        assert fn(ref, shifted, b) > 5 * max(fn(ref, same, b), 1e-3), name
    assert INPUT_METRICS["psi_language"](ref, same, b) < 0.1
    assert 0 <= EMBEDDING_METRICS["sliced_w1"](ref, same, b) < 0.5
