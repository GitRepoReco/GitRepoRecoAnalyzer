from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    """A set of repos with their vectors and the quantities derived from the baseline.

    X        : embeddings (n x d), L2-normalized by the encoder
    Z        : projection PCA (n x k)
    cluster  : nearest reference cluster (maximum cosine similarity)
    nn_dist  : cosine distance (1 - cos) to the nearest centroid -> novelty score
    feats    : input features (stars, readme_len, language, ...)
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
