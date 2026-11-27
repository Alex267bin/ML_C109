"""DBSCAN density expansion implemented with NumPy."""
import numpy as np


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        if eps <= 0 or min_samples < 1:
            raise ValueError("eps must be positive and min_samples at least 1")
        self.eps, self.min_samples = float(eps), int(min_samples)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a non-empty finite 2D array")
        distances = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
        neighbors = [np.flatnonzero(distances[i] <= self.eps).tolist() for i in range(len(X))]
        UNVISITED, NOISE = -2, -1
        labels = np.full(len(X), UNVISITED, dtype=int)
        cluster = 0
        for point in range(len(X)):
            if labels[point] != UNVISITED:
                continue
            if len(neighbors[point]) < self.min_samples:
                labels[point] = NOISE
                continue
            labels[point] = cluster
            queue = list(neighbors[point])
            queued = set(queue)
            cursor = 0
            while cursor < len(queue):
                q = queue[cursor]
                cursor += 1
                if labels[q] == NOISE:
                    labels[q] = cluster
                if labels[q] != UNVISITED:
                    continue
                labels[q] = cluster
                if len(neighbors[q]) >= self.min_samples:
                    for item in neighbors[q]:
                        if item not in queued:
                            queue.append(item)
                            queued.add(item)
            cluster += 1
        labels[labels == UNVISITED] = NOISE
        self.labels_ = labels
        self.core_sample_indices_ = np.asarray(
            [i for i, ns in enumerate(neighbors) if len(ns) >= self.min_samples], dtype=int)
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
