from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    """Un ensemble de repos avec leurs vecteurs et les quantités dérivées de la baseline.

    X        : embeddings (n x d), normalisés L2 par l'encodeur
    Z        : projection PCA (n x k)
    cluster  : cluster de référence le plus proche (similarité cosinus maximale)
    nn_dist  : distance cosinus (1 - cos) au centroïde le plus proche -> score de nouveauté
    feats    : caractéristiques d'entrée (stars, readme_len, language, ...)
    """

    ids: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    cluster: np.ndarray
    nn_dist: np.ndarray
    feats: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)

    def take(self, idx: np.ndarray) -> "Sample":
        return Sample(
            ids=self.ids[idx],
            X=self.X[idx],
            Z=self.Z[idx],
            cluster=self.cluster[idx],
            nn_dist=self.nn_dist[idx],
            feats={k: v[idx] for k, v in self.feats.items()},
        )
