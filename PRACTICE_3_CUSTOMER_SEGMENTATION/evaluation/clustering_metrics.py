"""Silhouette coefficient calculated directly from pairwise distances."""
import numpy as np


def silhouette_samples(X, labels):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2 or len(X) != len(labels) or not np.isfinite(X).all():
        raise ValueError("X must be finite 2D data and labels must match rows")
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        raise ValueError("Silhouette requires 2 to n_samples-1 clusters")
    sq = np.sum(X * X, axis=1)
    distances = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0))
    scores = np.zeros(len(X), dtype=float)
    for i in range(len(X)):
        own = labels == labels[i]
        own_count = int(own.sum())
        if own_count <= 1:
            scores[i] = 0.0
            continue
        a = float(distances[i, own].sum() / (own_count - 1))
        b = min(float(distances[i, labels == other].mean()) for other in unique if other != labels[i])
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return scores


def silhouette_score(X, labels):
    return float(silhouette_samples(X, labels).mean())
