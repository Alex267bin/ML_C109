"""Customer segmentation using custom clustering, scaling, PCA and silhouette code."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from algorithms import KMeans, DBSCAN, AgglomerativeClustering
from preprocessing import StandardScaler, PCA
from evaluation import silhouette_score

FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def load_customer_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    aliases = {"age": "Age", "annual income (k$)": "Annual Income (k$)",
               "annual income": "Annual Income (k$)", "spending score (1-100)": "Spending Score (1-100)",
               "spending score": "Spending Score (1-100)", "genre": "Gender", "gender": "Gender"}
    rename = {}
    for col in df.columns:
        key = " ".join(col.strip().lower().replace("_", " ").split())
        if key in aliases:
            rename[col] = aliases[key]
    df = df.rename(columns=rename)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _score(X, labels, ignore_noise=False):
    labels = np.asarray(labels)
    mask = labels != -1 if ignore_noise else np.ones(len(labels), dtype=bool)
    valid = labels[mask]
    unique = np.unique(valid)
    if len(unique) < 2 or len(unique) >= len(valid):
        return np.nan, int(mask.sum())
    return silhouette_score(X[mask], valid), int(mask.sum())


def run_clustering(data_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures, metrics = output_dir / "figures", output_dir / "metrics"
    figures.mkdir(exist_ok=True)
    metrics.mkdir(exist_ok=True)
    df = load_customer_data(data_path)
    quality = []
    for col in FEATURES:
        q1, q3 = df[col].quantile(.25), df[col].quantile(.75)
        iqr = q3 - q1
        quality.append({"feature": col, "missing_values": int(df[col].isna().sum()),
                        "outlier_count_IQR": int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())})
    pd.DataFrame(quality).to_csv(metrics / "data_quality.csv", index=False)
    df = df.dropna(subset=FEATURES).copy()
    if len(df) < 3:
        raise ValueError("At least 3 complete customer records are required")
    raw = df[FEATURES].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, FEATURES):
        ax.hist(df[col], bins=20, edgecolor="white")
        ax.set_title(col)
    fig.tight_layout()
    fig.savefig(figures / "feature_distributions.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(df[FEATURES[0]], df[FEATURES[1]], alpha=.7)
    axes[0].set(xlabel=FEATURES[0], ylabel=FEATURES[1])
    axes[1].scatter(df[FEATURES[1]], df[FEATURES[2]], alpha=.7)
    axes[1].set(xlabel=FEATURES[1], ylabel=FEATURES[2])
    fig.tight_layout()
    fig.savefig(figures / "eda_scatterplots.png", dpi=160)
    plt.close(fig)

    X = StandardScaler().fit_transform(raw)
    rows = []
    for k in range(2, min(10, len(X) - 1) + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        score, evaluated = _score(X, model.labels_)
        rows.append({"algorithm": "KMeans", "parameters": f"k={k}", "n_clusters": k,
                     "silhouette": score, "inertia": model.inertia_, "noise_points": 0,
                     "noise_ratio": 0.0, "evaluated_points": evaluated})
    for eps in (.5, .8, 1.0, 1.2):
        labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
        n_clusters = len(set(labels) - {-1})
        score, evaluated = _score(X, labels, ignore_noise=True)
        if np.isfinite(score):
            noise = int(np.sum(labels == -1))
            rows.append({"algorithm": "DBSCAN", "parameters": f"eps={eps}, min_samples=5",
                         "n_clusters": n_clusters, "silhouette": score, "inertia": np.nan,
                         "noise_points": noise, "noise_ratio": noise / len(X), "evaluated_points": evaluated})
    for k in (2, 3, 4, 5):
        if k < len(X):
            labels = AgglomerativeClustering(n_clusters=k).fit_predict(X)
            score, evaluated = _score(X, labels)
            rows.append({"algorithm": "Agglomerative (Ward)", "parameters": f"k={k}", "n_clusters": k,
                         "silhouette": score, "inertia": np.nan, "noise_points": 0,
                         "noise_ratio": 0.0, "evaluated_points": evaluated})
    comparison = pd.DataFrame(rows).dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False)
    if comparison.empty:
        raise RuntimeError("No valid clustering result to evaluate")
    comparison.to_csv(metrics / "clustering_comparison.csv", index=False)
    kmeans = comparison[comparison.algorithm == "KMeans"]
    best = kmeans.sort_values("silhouette", ascending=False).iloc[0]
    best_k = int(best.n_clusters)
    final = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X)
    df["Cluster"] = final.labels_
    coords = PCA(n_components=2).fit_transform(X)
    df["PCA 1"], df["PCA 2"] = coords[:, 0], coords[:, 1]
    df.to_csv(output_dir / "customer_segments.csv", index=False)
    profile = df.groupby("Cluster")[FEATURES].mean().round(2)
    profile["Customer Count"] = df.groupby("Cluster").size()
    profile.to_csv(metrics / "cluster_profiles.csv")
    if "Gender" in df:
        pd.crosstab(df["Cluster"], df["Gender"], normalize="index").round(3).to_csv(
            metrics / "gender_distribution_by_cluster.csv")
    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster in sorted(df.Cluster.unique()):
        part = df[df.Cluster == cluster]
        ax.scatter(part["PCA 1"], part["PCA 2"], label=f"Cluster {cluster}", s=45, alpha=.8)
    ax.set(title=f"Customer Segments – K-Means from scratch (K={best_k})",
           xlabel="Principal Component 1", ylabel="Principal Component 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "customer_clusters_pca.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(kmeans.n_clusters, kmeans.silhouette, marker="o")
    ax.set(xlabel="K", ylabel="Silhouette coefficient", title="Silhouette by K (K-Means)")
    fig.tight_layout()
    fig.savefig(figures / "silhouette_by_k.png", dpi=160)
    plt.close(fig)
    result = {"rows_used": len(df), "best_kmeans_k": best_k,
              "best_kmeans_silhouette": round(float(best.silhouette), 4),
              "best_overall_algorithm": str(comparison.iloc[0].algorithm),
              "best_overall_silhouette": round(float(comparison.iloc[0].silhouette), 4)}
    pd.DataFrame([result]).to_json(metrics / "run_summary.json", orient="records", indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run customer clustering from scratch.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/Mall_Customers.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    print(run_clustering(args.data, args.output))


if __name__ == "__main__":
    main()
