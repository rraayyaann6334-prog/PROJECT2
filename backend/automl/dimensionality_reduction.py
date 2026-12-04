"""Dimensionality Reduction pipeline trainer (PCA, t-SNE, UMAP)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline

from .capabilities import sanitize_for_json, try_import
from .model_evaluation import evaluate_dimensionality_reduction, extract_primary_score
from .preprocessing import build_preprocessor

umap_mod, _, _ = try_import("umap")


def train_dim_reduction_suite(
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithms: list[dict[str, Any]],
    labels: pd.Series | None = None,
    primary_metric: str = "trustworthiness",
    preprocessing_cfg: dict[str, Any] | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run PCA, t-SNE, and UMAP projections cleanly and evaluate manifold trustworthiness."""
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
    label_list = [str(v) for v in labels.tolist()] if labels is not None else None

    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Fitting {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            explained_ratio = None
            recon_err = None
            loadings_imp: list[dict[str, Any]] = []

            if aid == "pca":
                n_comp = min(2, X_scaled.shape[1], X_scaled.shape[0])
                est = PCA(n_components=n_comp, random_state=42)
                embedding = est.fit_transform(X_scaled)
                explained_ratio = [round(float(v), 4) for v in est.explained_variance_ratio_]
                recon = est.inverse_transform(embedding)
                recon_err = round(float(np.mean((X_scaled - recon) ** 2)), 5)
                loading_mag = np.sum(np.abs(est.components_), axis=0)
                tot_l = float(np.sum(loading_mag))
                for fidx, fname in enumerate(feat_names[:20]):
                    loadings_imp.append({"feature": fname, "importance": round(float(loading_mag[fidx] / tot_l) if tot_l > 1e-12 else 0.0, 4)})
                loadings_imp.sort(key=lambda x: x["importance"], reverse=True)
                hyperparams = {"n_components": n_comp}
                pros = ["Orthogonal linear components with exact variance explained & feature loadings", "Supports inverse transform and new-sample .transform() projection"]
                cons = ["Linear subspace cannot unroll curved non-linear manifolds"]
            elif aid == "tsne":
                perp = max(5.0, min(30.0, (len(X_scaled) - 1) / 3.0))
                est = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42)
                embedding = est.fit_transform(X_scaled)
                hyperparams = {"n_components": 2, "perplexity": round(perp, 1)}
                pros = ["High local neighborhood preservation revealing subtle clusters", "Standard visual exploratory manifold embedding"]
                cons = ["No out-of-sample transform(); global distances between distant clusters are not metric"]
            elif aid == "umap" and umap_mod is not None:
                n_nbrs = max(5, min(15, len(X_scaled) - 2))
                est = umap_mod.UMAP(n_components=2, n_neighbors=n_nbrs, min_dist=0.15, random_state=42)
                embedding = est.fit_transform(X_scaled)
                hyperparams = {"n_components": 2, "n_neighbors": n_nbrs, "min_dist": 0.15}
                pros = ["Preserves both local clusters and global topological geometry", "Supports fast transform() on new batches"]
                cons = ["Stochastic non-linear axes lack linear feature loadings"]
            else:
                continue

            metrics, charts = evaluate_dimensionality_reduction(
                X_scaled=X_scaled,
                embedding=embedding,
                explained_variance_ratio=explained_ratio,
                labels=label_list,
                reconstruction_error=recon_err,
            )
            primary_val, _ = extract_primary_score(metrics, "dimensionality_reduction", primary_metric)
            pipe = Pipeline([("preprocessor", pre), ("model", est)])

            explain = {
                "supported": bool(loadings_imp),
                "method": "PCA Component Loadings" if aid == "pca" else "Non-Linear Manifold Distance Preservation",
                "narrative": (
                    f"PCA PC1+PC2 capture {round(sum(explained_ratio or [0]) * 100, 1)}% of total dataset variance."
                    if explained_ratio
                    else f"{algo['name']} achieved neighborhood trustworthiness of {round(float(metrics.get('trustworthiness') or 0), 3)}."
                ),
                "globalShap": [],
                "individualExplanations": [],
                "permutationImportance": loadings_imp,
            }

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo["family"],
                    "interpretable": bool(algo.get("interpretable", False)),
                    "primaryMetric": primary_metric,
                    "validationScore": round(primary_val, 4),
                    "testScore": round(primary_val, 4),
                    "cvMean": None,
                    "cvStd": None,
                    "cvScores": [],
                    "metrics": metrics,
                    "charts": charts,
                    "featureImportance": loadings_imp,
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
            print(f"[AutoML DimReduction Warning] {aid} skipped due to error: {exc}")

    meta = sanitize_for_json(
        {
            "splitStrategy": "Full Scaled Feature Manifold",
            "cvStrategy": "Neighborhood Trustworthiness & Reconstruction Error",
            "trainSize": len(X_scaled),
            "testSize": len(X_scaled),
        }
    )
    return results, meta
