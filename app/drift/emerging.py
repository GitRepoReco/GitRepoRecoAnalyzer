"""Détection de clusters émergents : parmi les repos de la fenêtre qui sont "hors référence" (plus loin de leur
centroïde que le percentile de référence), HDBSCAN cherche des groupes denses. Quelques points isolés hors
référence sont normaux (~1 % par construction) ; un groupe dense signale un nouveau sujet qui apparaît."""
import numpy as np
from sklearn.cluster import HDBSCAN

from drift.sample import Sample
from drift.structure import Baseline

COHESION_RATIO = 0.9   # cohésion minimale du noyau = 90 % de la compacité typique d'un cluster de référence
GROW_RATIO = 0.8       # un point rejoint le groupe s'il en est aussi proche que 80 % de cette compacité typique


def find_emerging_clusters(
    window: Sample, ctx: Baseline, min_points: int, min_cluster_size: int, max_clusters: int = 10
) -> dict:
    novel_idx = np.where(window.nn_dist > ctx.novelty_threshold)[0]
    result = {
        "n_novel": int(len(novel_idx)),
        "novel_share": float(len(novel_idx) / max(len(window), 1)),
        "analyzed": False,
        "clusters": [],
        "clustered_share": 0.0,
    }
    if len(novel_idx) < min_points:
        return result

    result["analyzed"] = True
    # Espace complet (vecteurs unitaires : distance euclidienne ~ cosinus). On NE passe PAS par la PCA de la baseline :
    # elle est apprise sur la référence et écrase justement les directions d'un sujet jamais vu.
    # Peu de points (quelques centaines) : le coût est négligeable.
    # allow_single_cluster : les points hors référence forment souvent UN seul groupe dominant (un nouveau sujet)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, allow_single_cluster=True, copy=True).fit_predict(window.X[novel_idx])
    # Compacité typique d'un cluster de référence : similarité cosinus moyenne au centroïde le plus proche
    ref_compactness = float(np.mean(1.0 - ctx.eval.nn_dist))
    clustered = int((labels >= 0).sum())
    result["clustered_share"] = float(clustered / len(novel_idx))

    result["reference_compactness"] = ref_compactness
    result["rejected_loose"] = 0

    # 1) noyaux denses trouvés par HDBSCAN -> centroïdes, écartés s'ils sont diffus
    seeds = []
    for lab in sorted(set(labels.tolist()) - {-1}):
        members = novel_idx[labels == lab]
        c = window.X[members].mean(axis=0)
        c /= max(np.linalg.norm(c), 1e-12)
        if float(np.mean(window.X[members] @ c)) < COHESION_RATIO * ref_compactness:
            result["rejected_loose"] += 1
            continue
        seeds.append(c)
    if not seeds:
        return result

    # 2) extension : HDBSCAN ne garde que le coeur dense. Chaque point hors référence est rattaché au centroïde le plus
    #    proche s'il lui est aussi proche qu'un repo typique l'est de son cluster de référence (avec 20 % de marge).
    cents = np.vstack(seeds)
    sims = window.X[novel_idx] @ cents.T
    owner = sims.argmax(axis=1)
    attached = sims[np.arange(len(novel_idx)), owner] >= GROW_RATIO * ref_compactness
    result["clustered_share"] = float(attached.mean())

    out = []
    for j in range(len(cents)):
        members = novel_idx[attached & (owner == j)]
        if len(members) < min_cluster_size:
            continue
        centroid = window.X[members].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        topics: dict[str, int] = {}
        langs: dict[str, int] = {}
        for i in members:
            for t in window.feats["topics"][i]:
                topics[t] = topics.get(t, 0) + 1
            langs[window.feats["language"][i]] = langs.get(window.feats["language"][i], 0) + 1
        ref_sims = ctx.centroids @ centroid
        nearest = int(ref_sims.argmax())
        central = members[np.argsort(-(window.X[members] @ centroid))][:3]
        out.append({
            "size": int(len(members)),
            "share_of_window": float(len(members) / len(window)),
            "cohesion": float(np.mean(window.X[members] @ centroid)),
            "mean_distance_to_reference": float(window.nn_dist[members].mean()),
            "nearest_reference_cluster": nearest,
            "nearest_reference_similarity": float(ref_sims[nearest]),
            "top_topics": [t for t, _ in sorted(topics.items(), key=lambda kv: -kv[1])[:5]],
            "top_languages": [lang for lang, _ in sorted(langs.items(), key=lambda kv: -kv[1])[:3]],
            "examples": [str(window.feats["full_name"][i]) for i in central],
        })
    out.sort(key=lambda c: -c["size"])
    result["clusters"] = out[:max_clusters]
    return result
