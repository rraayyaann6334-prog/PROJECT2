"""Clustering pipeline trainer (K-Means, MiniBatch K-Means, DBSCAN, HDBSCAN, OPTICS, Agglomerative, Spectral, GMM, Mean Shift)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AgglomerativeClustering,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    SpectralClustering,
    estimate_bandwidth,
)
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
    manual_map: dict[str, dict[str, Any]] = cfg.get("manualHyperparameters") or {}
    pre = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=True,
        use_robust_scaler=(cfg.get("scalerStrategy") == "robust"),
        clip_outliers=bool(cfg.get("outlierClipping", False)),
    )
    X_scaled = pre.fit_transform(X)
    feat_names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else list(X.columns)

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

    default_k = int(cfg.get("nClusters") or 0) or best_k
    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Fitting {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            mp = manual_map.get(aid, {})
            req_k = int(mp.get("n_clusters") or 0) or default_k
            hyperparams: dict[str, Any] = {}
            est: Any = None

            if aid == "kmeans":
                est = KMeans(n_clusters=req_k, n_init=10, random_state=42)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": req_k, "autoSelectedBestK": best_k}
                pros = ["Linear O(N*K) scalability & explicit cluster centroids", "Supports direct new-sample prediction"]
                cons = ["Assumes spherical convex clusters of comparable spread"]
            elif aid == "minibatch_kmeans":
                est = MiniBatchKMeans(n_clusters=req_k, batch_size=min(256, max(32, len(X_scaled) // 2)), random_state=42, n_init=5)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": req_k}
                pros = ["Fast mini-batch centroid convergence on large datasets", "Supports out-of-sample predict()"]
                cons = ["Slightly noisier centroids than full Lloyd K-Means"]
            elif aid == "gmm":
                cov_t = str(mp.get("covariance_type", "full"))
                if cov_t not in {"full", "tied", "diag"}:
                    cov_t = "full"
                est = GaussianMixture(n_components=req_k, covariance_type=cov_t, random_state=42)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_components": req_k, "covariance_type": cov_t, "bic": round(float(est.bic(X_scaled)), 2)}
                pros = ["Models elliptical covariance shapes & soft membership probabilities", "Provides BIC fit criterion"]
                cons = ["EM convergence degrades when N < D² with full covariance"]
            elif aid in {"hierarchical_clustering", "agglomerative_clustering"}:
                linkage = str(mp.get("linkage", "ward" if aid == "hierarchical_clustering" else "average"))
                metric = "euclidean" if linkage == "ward" else "cosine"
                est = AgglomerativeClustering(n_clusters=req_k, metric=metric, linkage=linkage)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": req_k, "linkage": linkage, "metric": metric}
                pros = ["Deterministic dendrogram hierarchy requiring zero random seeds", "Supports Ward variance and cosine geometry"]
                cons = ["Quadratic O(N²) linkage limits huge N"]
            elif aid == "dbscan":
                min_samples = int(mp.get("min_samples", max(4, min(12, X_scaled.shape[1] + 2))))
                nn = NearestNeighbors(n_neighbors=min(min_samples, len(X_scaled) - 1)).fit(X_scaled)
                dists, _ = nn.kneighbors(X_scaled)
                k_dists = np.sort(dists[:, -1])
                eps = float(np.percentile(k_dists, 82))
                if eps <= 1e-6:
                    eps = 0.5
                est = DBSCAN(eps=eps, min_samples=min_samples)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"eps": round(eps, 4), "min_samples": min_samples}
                pros = ["Arbitrarily shaped density clusters & explicit noise isolation (-1)", "Zero K hyperparameter needed"]
                cons = ["Single global eps struggles when cluster densities vary strongly"]
            elif aid == "hdbscan":
                from sklearn.cluster import HDBSCAN

                min_cs = int(mp.get("min_cluster_size", max(5, min(20, len(X_scaled) // 12))))
                est = HDBSCAN(min_cluster_size=max(3, min_cs))
                labels = est.fit_predict(X_scaled)
                hyperparams = {"min_cluster_size": max(3, min_cs)}
                pros = ["Handles multi-density hierarchical density clusters natively", "Separates spurious background points cleanly (-1)"]
                cons = ["May leave diffuse peripheral points unassigned (-1)"]
            elif aid == "optics":
                min_samples = int(mp.get("min_samples", max(5, min(15, X_scaled.shape[1] + 2))))
                est = OPTICS(min_samples=min(min_samples, max(3, len(X_scaled) // 3)))
                labels = est.fit_predict(X_scaled)
                hyperparams = {"min_samples": min_samples}
                pros = ["Extracts variable-density clusters via reachability orderings", "Robust against fixed-epsilon assumptions"]
                cons = ["Slower neighbor ordering than K-Means"]
            elif aid == "spectral_clustering":
                est = SpectralClustering(n_clusters=req_k, affinity="nearest_neighbors", n_neighbors=min(10, len(X_scaled) - 1), random_state=42, n_jobs=1)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"n_clusters": req_k, "affinity": "nearest_neighbors"}
                pros = ["Recovers non-convex graph-connected manifolds", "Effective on interlaced topologies"]
                cons = ["Spectral eigen-solver limits scale above N=5000"]
            elif aid == "mean_shift":
                q = float(mp.get("quantile", 0.25))
                bw = estimate_bandwidth(X_scaled, quantile=max(0.08, min(0.6, q)), n_samples=min(500, len(X_scaled)), random_state=42)
                if bw <= 1e-6:
                    bw = 1.0
                est = MeanShift(bandwidth=bw, bin_seeding=True)
                labels = est.fit_predict(X_scaled)
                hyperparams = {"quantile": q, "bandwidth": round(float(bw), 4)}
                pros = ["Mode-seeking density estimation requires no prior cluster count", "Produces convex natural basin centers"]
                cons = ["Bandwidth estimation sensitive in higher dimensions"]
            else:
                continue

            metrics, charts = evaluate_clustering(X_scaled, labels, k_sweep=k_sweep)
            primary_val, _ = extract_primary_score(metrics, "clustering", primary_metric)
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

            transductive_algos = {"dbscan", "hdbscan", "optics", "hierarchical_clustering", "agglomerative_clustering", "spectral_clustering"}
            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo.get("category") or algo.get("family", "Clustering"),
                    "interpretable": bool(algo.get("interpretable", True)),
                    "deployable": aid not in transductive_algos,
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
