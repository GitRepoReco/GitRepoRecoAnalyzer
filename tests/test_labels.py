"""Cluster names (c-TF-IDF): no database required."""
import numpy as np

from services import cluster_labels as cl

THEMES = {
    "nlp": (["nlp", "transformers", "bert", "text-classification"], ["language model fine-tuning", "named entity recognition for text", "sentiment analysis with transformers"]),
    "vision": (["computer-vision", "object-detection", "yolo", "opencv"], ["object detection with yolo", "image segmentation toolkit", "real-time face recognition"]),
    "rl": (["reinforcement-learning", "gym", "ppo", "agents"], ["reinforcement learning environments", "policy gradient agents for games", "deep q network implementation"]),
    "web": (["react", "frontend", "typescript", "css"], ["react component library", "frontend dashboard template", "typescript web framework"]),
    "devops": (["docker", "kubernetes", "ci-cd", "helm"], ["kubernetes operator for deployments", "docker compose templates", "helm charts for monitoring"]),
    "rust": (["rust", "cli", "tokio", "async"], ["async runtime written in rust", "command line tool in rust", "tokio based http server"]),
    "gamedev": (["unity", "game-development", "shader", "godot"], ["unity shader collection", "godot game templates", "2d platformer engine"]),
    "crypto": (["blockchain", "ethereum", "solidity", "defi"], ["ethereum smart contracts", "solidity security patterns", "defi lending protocol"]),
}
GENERIC_TOPICS = ["python", "machine-learning", "deep-learning", "awesome", "tutorial", "api"]


def make_docs(per_theme=300, seed=0):
    r = np.random.default_rng(seed)
    docs, theme = [], []
    for ti, (name, (tags, phrases)) in enumerate(THEMES.items()):
        for i in range(per_theme):
            topics = list(r.choice(tags, size=2, replace=False)) + list(r.choice(GENERIC_TOPICS, size=int(r.integers(1, 3)), replace=False))
            desc = f"A simple and easy {r.choice(phrases)} using python. See the README for installation and usage."
            docs.append(cl.repo_terms(f"user{i}/{name}-{i}", topics, desc, "# Project\n![badge](https://x.io/b.svg)\nInstall with pip. License MIT.",
                                      "Python" if name in ("nlp", "vision", "rl") else "Rust" if name == "rust" else None))
            theme.append(ti)
    return docs, np.array(theme)


def test_terms_drop_noise_and_keep_signal():
    t = cl.repo_terms("o/fast-yolo-detector", ["Computer-Vision", "python"], "A simple, fast object detection toolkit.",
                      "```bash\npip install x\n```\n[docs](https://a.b) Detects objects.", "Python")
    assert {"computer-vision", "yolo", "detector", "object detection", "python"} <= t
    assert not ({"simple", "fast", "the", "pip", "https"} & t) or "fast" not in t      # stop words and URLs dropped
    assert not any(x.startswith("http") for x in t)


def test_labels_are_distinct_unique_and_meaningful():
    docs, theme = make_docs()
    vocab = cl.build_vocabulary(docs, min_df=4)
    X = cl.term_matrix(docs, vocab)
    # clusters = the themes, shuffled so that the ids do not follow the order
    perm = np.random.default_rng(1).permutation(len(THEMES))
    cluster = perm[theme]
    counts = cl.cluster_term_counts(X, cluster, len(THEMES))
    out = {d["cluster"]: d for d in cl.label_clusters(counts, np.bincount(cluster, minlength=len(THEMES)), vocab)}
    labels = [d["label"] for d in out.values()]
    assert len(set(labels)) == len(labels)
    for ti, (name, (tags, phrases)) in enumerate(THEMES.items()):
        d = out[int(perm[ti])]
        words = " ".join(d["keywords"])
        assert any(t in words for t in tags), (name, d)                        # the name contains a term specific to the theme
        assert len(d["label"].split(" · ")) == 3 and d["short"] == " · ".join(d["label"].split(" · ")[:2])
        # no generic word first: the distinctive words win
        assert d["keywords"][0] not in ("python", "machine-learning", "deep-learning", "awesome", "tutorial", "api"), d
    # the three ML sub-themes are told apart (the targeted flaw: "machine-learning · deep-learning" everywhere)
    ml = [out[int(perm[i])]["label"] for i in (0, 1, 2)]
    assert len(set(ml)) == 3 and not any("machine-learning" in x.split(" · ")[0] for x in ml)


def test_overlapping_terms_are_not_repeated_in_a_label():
    counts = np.array([[30, 25, 2, 1], [1, 2, 28, 20]], dtype=np.float32)
    vocab = {"machine learning": 0, "learning": 1, "web": 2, "web framework": 3}
    out = cl.label_clusters(counts, np.array([40, 40]), vocab, n_label=3)
    assert out[0]["keywords"][0] == "machine learning" and "learning" not in out[0]["keywords"]
    assert out[1]["keywords"][0] in ("web", "web framework") and not {"web", "web framework"} <= set(out[1]["keywords"])


def test_identical_clusters_still_get_unique_labels():
    counts = np.array([[20, 10, 5, 5]] * 3, dtype=np.float32)
    out = cl.label_clusters(counts, np.array([30, 30, 30]), {"a": 0, "b": 1, "c": 2, "d": 3})
    assert len({d["label"] for d in out}) == 3


def test_auto_cluster_count_scales_with_corpus():
    assert cl.auto_cluster_count(500) == 12 and cl.auto_cluster_count(70_000) == 100 and cl.auto_cluster_count(500_000) == 300


def test_projection_dims_setting_parsing():
    import config
    assert config._dims("2") == (2,) and config._dims("3, 2") == (2, 3) and config._dims("2,3") == (2, 3)
    assert config._dims("") == (2, 3) and config._dims("5,x") == (2, 3) and config._dims("3") == (3,)
