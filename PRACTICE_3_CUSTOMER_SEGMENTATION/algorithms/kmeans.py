"""K-Means (Lloyd algorithm + K-Means++ initialization), implemented with NumPy."""
import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, n_init=10, random_state=42):
        if n_clusters < 1 or max_iter < 1 or n_init < 1:
            raise ValueError("n_clusters, max_iter and n_init must be positive")
        self.n_clusters, self.max_iter = int(n_clusters), int(max_iter)
        self.tol, self.n_init, self.random_state = float(tol), int(n_init), random_state

    @staticmethod
    def _check(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a non-empty finite 2D array")
        return X

    def _initialize(self, X, rng):
        centers = [X[rng.integers(len(X))]]
        closest = np.sum((X - centers[0]) ** 2, axis=1)
        for _ in range(1, self.n_clusters):
            total = closest.sum()
            if total == 0:
                idx = next((i for i in range(len(X)) if not any(np.array_equal(X[i], c) for c in centers)), 0)
            else:
                idx = rng.choice(len(X), p=closest / total)
            centers.append(X[idx])
            closest = np.minimum(closest, np.sum((X - X[idx]) ** 2, axis=1))
        return np.asarray(centers, dtype=float)

    def _run(self, X, seed):
        rng = np.random.default_rng(seed)
        centers = self._initialize(X, rng)
        for iteration in range(1, self.max_iter + 1):
            d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(d2, axis=1)
            nearest = np.min(d2, axis=1)
            updated = centers.copy()
            for c in range(self.n_clusters):
                members = X[labels == c]
                if len(members):
                    updated[c] = members.mean(axis=0)
                else:
                    idx = int(np.argmax(nearest))
                    updated[c] = X[idx]
                    nearest[idx] = -1
            shift = np.linalg.norm(updated - centers)
            centers = updated
            if shift <= self.tol:
                break
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        return centers, labels, float(np.min(d2, axis=1).sum()), iteration

    def fit(self, X):
        X = self._check(X)
        if self.n_clusters > len(X):
            raise ValueError("n_clusters cannot exceed n_samples")
        best = None
        for run in range(self.n_init):
            seed = None if self.random_state is None else int(self.random_state) + run
            candidate = self._run(X, seed)
            if best is None or candidate[2] < best[2]:
                best = candidate
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Call fit before predict")
        X = self._check(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match training data")
        d2 = np.sum((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
        return np.argmin(d2, axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_
