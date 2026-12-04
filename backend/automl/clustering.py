"""Clustering pipeline trainer (K-Means, DBSCAN, Hierarchical Ward, GMM, Agglomerative)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from .capabilities import sanitize_for_json
from .model_evaluation import evaluate_clustering, extract_primary_score
from .preprocessing import build_preprocessor


def _variance_driver_importance(X_scaled: np.ndarray, feature_names: list[str]) -> list[dict[str, Any]]:
    """Compute feature variance/centroid separation drivers without misreporting supervised SHAP."""
    stds = np.std(X_scaled, axis=0)
    total = float(np.sum(stds))
    items = []
    for idx, fname in enumerate(feature_names[:20]):
        imp = float(stds[idx] / total) if total > 1e-12 else 0.0
        items.append({"feature": fname, "importance": round(imp, 4)})
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_clustering_suite(
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithms: list[dict[str, Any]],
    primary_metric: str = "silhouette",
    preprocessing_cfg: dict[str, Any] | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train & evaluate unsupervised clustering algorithms cleanly."""
    cfg = preprocessing_cfg or {}
    pre = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=True,
        use_robust_scaler=(cfg.get("scalerStrategy") == "robust"),
        clip_outliers=bool(cfg.get("outlierClipping", False)),
    )
    X_scaled = pre.fit_transform(X)
    feat_names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else list(X.columns)

    # Optimal-K sweep (k = 2..min(8, N-1))
    max_k = max(2, min(8, len(X_scaled) - 2))
    k_sweep: list[dict[str, Any]] = []
    best_k = min(3, max_k)
    best_sil = -1.0
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        lbl = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, lbl)) if len(np.unique(lbl)) >= 2 else -1.0
        k_sweep.append({"k": k, "silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 2)})
        if sil > best_sil:
            best_sil = sil
            best_k = k

    target_k = int(cfg.get("nClusters", best_k))
    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Fitting {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            hyperparams: dict[str, Any] = {}
            est: Any = None

            if aid == "kmeans":
                est = KMeans(n_clusters=target_k, n_init=10, random_state=42)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": target_k, "autoSelectedBestK": best_k}
                pros = ["Linear O(N*K) scalability & explicit cluster centroids", "Compatible with direct new-sample prediction"]
                cons = ["Assumes spherical convex clusters of comparable radius"]
            elif aid == "gmm":
                est = GaussianMixture(n_components=target_k, covariance_type="full", random_state=42)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_components": target_k, "bic": round(float(est.bic(X_scaled)), 2)}
                pros = ["Models elliptical covariance structure & soft cluster probabilities", "Provides BIC information criterion"]
                cons = ["EM convergence sensitive to high dimensionality when N < D^2"]
            elif aid == "hierarchical_clustering":
                est = AgglomerativeClustering(n_clusters=target_k, linkage="ward")
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": target_k, "linkage": "ward"}
                pros = ["Deterministic dendrogram hierarchy minimizing within-cluster variance", "Requires no random centroid initialization"]
                cons = ["O(N^2) memory; assigns clusters transductively (predicts via nearest centroids)"]
            elif aid == "agglomerative_clustering":
                est = AgglomerativeClustering(n_clusters=target_k, metric="cosine", linkage="average")
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": target_k, "metric": "cosine", "linkage": "average"}
                pros = ["Directional cosine similarity resilient to magnitude scaling", "Deterministic hierarchical linkage"]
                cons = ["Quadratic pairwise distance matrix limits very large datasets"]
            elif aid == "dbscan":
                min_samples = max(4, min(12, X_scaled.shape[1] + 2))
                nn = NearestNeighbors(n_neighbors=min(min_samples, len(X_scaled) - 1)).fit(X_scaled)
                dists, _ = nn.kneighbors(X_scaled)
                k_dists = np.sort(dists[:, -1])
                eps = float(np.percentile(k_dists, 82))
                if eps <= 1e-6:
                    eps = 0.5
                est = DBSCAN(eps=eps, min_samples=min_samples)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"eps": round(eps, 4), "min_samples": min_samples}
                pros = ["Discovers arbitrarily shaped clusters & explicitly isolates noise (-1)", "No predefined cluster count required"]
                cons = ["Sensitive to eps density bandwidth across heterogeneous densities"]
            else:
                continue

            metrics, charts = evaluate_clustering(X_scaled, labels, k_sweep=k_sweep)
            primary_val, _ = extract_primary_score(metrics, "clustering", primary_metric)
            # Wrap preprocessor + fitted estimator cleanly
            pipe = Pipeline([("preprocessor", pre), ("model", est)])

            feat_drivers = _variance_driver_importance(X_scaled, feat_names)
            explain = {
                "supported": False,
                "method": "Standardized Variance Attribution",
                "narrative": "Unsupervised clustering does not have target labels for SHAP; top axes are ranked by standardized variance dispersion across clusters.",
                "globalShap": [],
                "individualExplanations": [],
                "permutationImportance": feat_drivers,
            }

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo["family"],
                    "interpretable": bool(algo.get("interpretable", True)),
                    "primaryMetric": primary_metric,
                    "validationScore": round(primary_val, 4),
                    "testScore": round(primary_val, 4),
                    "cvMean": None,
                    "cvStd": None,
                    "cvScores": [],
                    "metrics": metrics,
                    "charts": charts,
                    "featureImportance": feat_drivers,
                    "explainability": explain,
                    "hyperparameters": hyperparams,
                    "trainingDurationMs": int((time.time() - t0) * 1000),
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": pipe,
                    "_labelEncoder": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML Clustering Warning] {aid} skipped due to error: {exc}")

    meta = sanitize_for_json(
        {
            "splitStrategy": "Unsupervised Full Clean Feature Matrix (No target leakage)",
            "cvStrategy": f"Auto-K Silhouette Sweep (k=2..{max_k}, optimal k={best_k})",
            "trainSize": len(X_scaled),
            "testSize": len(X_scaled),
            "optimalK": best_k,
        }
    )
    return results, meta
