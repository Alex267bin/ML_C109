from pathlib import Path
import numpy as np
import pandas as pd
from algorithms import KMeans, DBSCAN, AgglomerativeClustering
from evaluation import silhouette_score
from preprocessing import StandardScaler, PCA
from scripts.customer_clustering import FEATURES, load_customer_data
from scripts.image_segmentation import segment_image


def test_load_customer_data_accepts_expected_features(tmp_path: Path):
    path = tmp_path / "customers.csv"
    pd.DataFrame({"Age": [20, 30, 40], "Annual Income (k$)": [20, 30, 40],
                  "Spending Score (1-100)": [70, 50, 30]}).to_csv(path, index=False)
    df = load_customer_data(path)
    assert all(c in df.columns for c in FEATURES) and len(df) == 3


def test_standard_scaler():
    X = np.array([[1., 10.], [2., 20.], [3., 30.]])
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0)
    assert np.allclose(scaler.inverse_transform(Z), X)


def test_kmeans_fit_and_predict():
    X = np.array([[0., 0.], [.1, 0.], [10., 10.], [10.1, 10.]])
    model = KMeans(2, random_state=1, n_init=3).fit(X)
    assert len(np.unique(model.labels_)) == 2
    assert model.predict([[0., .2]]).shape == (1,)


def test_dbscan_noise():
    X = np.array([[0., 0.], [.1, 0.], [0., .1], [5., 5.]])
    labels = DBSCAN(eps=.3, min_samples=2).fit_predict(X)
    assert labels[-1] == -1 and len(set(labels) - {-1}) == 1


def test_agglomerative_count():
    X = np.array([[0.], [.1], [10.], [10.1]])
    assert len(np.unique(AgglomerativeClustering(2).fit_predict(X))) == 2


def test_silhouette():
    X = np.array([[0.], [.1], [10.], [10.1]])
    assert silhouette_score(X, [0, 0, 1, 1]) > .9


def test_pca():
    X = np.array([[1., 2., 3.], [2., 4., 6.], [3., 6., 9.], [4., 8., 12.]])
    assert PCA(2).fit_transform(X).shape == (4, 2)


def test_image_segmentation(tmp_path: Path):
    result = segment_image(None, tmp_path, k=3, max_size=64)
    assert result.exists() and (tmp_path / "segmented_k3.png").exists()
