"""PCA via covariance matrix and symmetric eigen-decomposition."""
import numpy as np


class PCA:
    def __init__(self, n_components=2):
        if n_components < 1:
            raise ValueError("n_components must be positive")
        self.n_components = int(n_components)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("PCA requires at least two finite samples")
        if self.n_components > min(X.shape):
            raise ValueError("n_components exceeds available dimensions")
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        cov = centered.T @ centered / (len(X) - 1)
        values, vectors = np.linalg.eigh(cov)
        order = np.argsort(values)[::-1]
        self.explained_variance_ = values[order][:self.n_components]
        self.components_ = vectors[:, order[:self.n_components]].T
        total = values.sum()
        self.explained_variance_ratio_ = self.explained_variance_ / total if total > 0 else np.zeros(self.n_components)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise RuntimeError("Call fit before transform")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Incompatible feature shape")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
