"""Agglomerative clustering with Ward linkage, implemented with NumPy."""
import numpy as np


class AgglomerativeClustering:
    def __init__(self, n_clusters=2):
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        self.n_clusters = int(n_clusters)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a non-empty finite 2D array")
        n = len(X)
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed n_samples")
        groups = {i: [i] for i in range(n)}
        means = {i: X[i].copy() for i in range(n)}
        sizes = {i: 1 for i in range(n)}
        next_id, self.children_ = n, []
        while len(groups) > self.n_clusters:
            ids = list(groups)
            best, cost = None, float("inf")
            for pos, a in enumerate(ids[:-1]):
                for b in ids[pos + 1:]:
                    delta = sizes[a] * sizes[b] / (sizes[a] + sizes[b]) * np.sum((means[a] - means[b]) ** 2)
                    if delta < cost:
                        best, cost = (a, b), delta
            a, b = best
            members = groups.pop(a) + groups.pop(b)
            size = sizes[a] + sizes[b]
            mean = (sizes[a] * means[a] + sizes[b] * means[b]) / size
            del means[a], means[b], sizes[a], sizes[b]
            groups[next_id], means[next_id], sizes[next_id] = members, mean, size
            self.children_.append((a, b))
            next_id += 1
        labels = np.empty(n, dtype=int)
        for label, members in enumerate(groups.values()):
            labels[members] = label
        self.labels_, self.n_features_in_ = labels, X.shape[1]
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
