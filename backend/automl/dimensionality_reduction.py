"""Dimensionality Reduction pipeline trainer (PCA, Kernel PCA, Truncated SVD, Incremental PCA, t-SNE, UMAP, LDA, Deep Autoencoder)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline

from .capabilities import sanitize_for_json, try_import
from .deep_learning import TorchAutoencoderReducer
from .model_evaluation import evaluate_dimensionality_reduction, extract_primary_score
from .preprocessing import build_preprocessor

umap_mod, _, _ = try_import("umap")
torch_mod, _, _ = try_import("torch")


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
    """Run linear, supervised discriminant, non-linear manifold & deep autoencoder projections cleanly."""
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
    label_list = [str(v) for v in labels.tolist()] if labels is not None else None

    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Fitting {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            mp = manual_map.get(aid, {})
            explained_ratio = None
            recon_err = None
            loadings_imp: list[dict[str, Any]] = []
            est: Any = None
            n_comp = min(2, X_scaled.shape[1], X_scaled.shape[0])

            if aid == "pca":
                req_comp = max(2, min(int(mp.get("n_components", 2)), X_scaled.shape[1], X_scaled.shape[0]))
                est = PCA(n_components=req_comp, random_state=42)
                embedding = est.fit_transform(X_scaled)
                explained_ratio = [round(float(v), 4) for v in est.explained_variance_ratio_]
                recon = est.inverse_transform(embedding)
                recon_err = round(float(np.mean((X_scaled - recon) ** 2)), 5)
                loading_mag = np.sum(np.abs(est.components_), axis=0)
                tot_l = float(np.sum(loading_mag))
                for fidx, fname in enumerate(feat_names[:20]):
                    loadings_imp.append({"feature": fname, "importance": round(float(loading_mag[fidx] / tot_l) if tot_l > 1e-12 else 0.0, 4)})
                loadings_imp.sort(key=lambda x: x["importance"], reverse=True)
                hyperparams = {"n_components": req_comp}
                pros = ["Orthogonal linear components with exact variance explained & feature loadings", "Supports inverse reconstruction and .transform()"]
                cons = ["Linear subspace cannot unroll curved non-linear manifolds"]
            elif aid == "kernel_pca":
                kern = str(mp.get("kernel", "rbf"))
                if kern not in {"rbf", "poly", "cosine"}:
                    kern = "rbf"
                est = KernelPCA(n_components=n_comp, kernel=kern, fit_inverse_transform=True, random_state=42)
                embedding = est.fit_transform(X_scaled)
                try:
                    recon = est.inverse_transform(embedding)
                    recon_err = round(float(np.mean((X_scaled - recon) ** 2)), 5)
                except Exception:
                    recon_err = None
                hyperparams = {"n_components": n_comp, "kernel": kern}
                pros = ["Captures curved non-linear manifolds inside reproducing kernel Hilbert space", "Supports new sample transform()"]
                cons = ["O(N³) Gram decomposition limits huge datasets"]
            elif aid == "truncated_svd":
                req_comp = max(2, min(int(mp.get("n_components", 2)), X_scaled.shape[1] - 1 or 1, X_scaled.shape[0] - 1 or 1))
                est = TruncatedSVD(n_components=req_comp, random_state=42)
                embedding = est.fit_transform(X_scaled)
                explained_ratio = [round(float(v), 4) for v in est.explained_variance_ratio_]
                loading_mag = np.sum(np.abs(est.components_), axis=0)
                tot_l = float(np.sum(loading_mag))
                for fidx, fname in enumerate(feat_names[:20]):
                    loadings_imp.append({"feature": fname, "importance": round(float(loading_mag[fidx] / tot_l) if tot_l > 1e-12 else 0.0, 4)})
                loadings_imp.sort(key=lambda x: x["importance"], reverse=True)
                hyperparams = {"n_components": req_comp}
                pros = ["Handles sparse matrices directly without dense covariance centering", "Fast randomized SVD"]
                cons = ["Components capture offset variance if features are uncentered"]
            elif aid == "incremental_pca":
                batch_sz = max(n_comp + 2, min(128, len(X_scaled) // 2))
                est = IncrementalPCA(n_components=n_comp, batch_size=batch_sz)
                embedding = est.fit_transform(X_scaled)
                explained_ratio = [round(float(v), 4) for v in est.explained_variance_ratio_]
                loading_mag = np.sum(np.abs(est.components_), axis=0)
                tot_l = float(np.sum(loading_mag))
                for fidx, fname in enumerate(feat_names[:20]):
                    loadings_imp.append({"feature": fname, "importance": round(float(loading_mag[fidx] / tot_l) if tot_l > 1e-12 else 0.0, 4)})
                loadings_imp.sort(key=lambda x: x["importance"], reverse=True)
                hyperparams = {"n_components": n_comp, "batch_size": batch_sz}
                pros = ["Constant low memory independent of dataset row count", "Matches full PCA eigenvalues closely"]
                cons = ["Minor numerical variance across batch boundaries"]
            elif aid == "tsne":
                perp = float(mp.get("perplexity", max(5.0, min(30.0, (len(X_scaled) - 1) / 3.0))))
                perp = max(4.0, min(perp, max(4.0, (len(X_scaled) - 2) / 3.0)))
                est = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42)
                embedding = est.fit_transform(X_scaled)
                hyperparams = {"n_components": 2, "perplexity": round(perp, 1)}
                pros = ["High local neighborhood preservation revealing subtle clusters", "Visual manifold standard"]
                cons = ["No out-of-sample transform(); distant cluster gaps are not metric"]
            elif aid == "umap" and umap_mod is not None:
                n_nbrs = int(mp.get("n_neighbors", max(5, min(15, len(X_scaled) - 2))))
                min_dist = float(mp.get("min_dist", 0.15))
                est = umap_mod.UMAP(n_components=2, n_neighbors=n_nbrs, min_dist=min_dist, random_state=42)
                embedding = est.fit_transform(X_scaled)
                hyperparams = {"n_components": 2, "n_neighbors": n_nbrs, "min_dist": min_dist}
                pros = ["Preserves both local clusters and macro topological structure", "Fast transform() on unseen samples"]
                cons = ["Non-linear manifold lacks exact linear feature weights"]
            elif aid == "lda_reduction":
                if labels is None or labels.nunique(dropna=True) < 2:
                    continue
                n_cls = labels.nunique(dropna=True)
                lda_comp = min(2, max(1, n_cls - 1), X_scaled.shape[1])
                solver = str(mp.get("solver", "svd"))
                if solver not in {"svd", "lsqr"}:
                    solver = "svd"
                est = LinearDiscriminantAnalysis(n_components=lda_comp, solver=solver)
                embedding = est.fit_transform(X_scaled, labels.astype(str))
                if embedding.shape[1] == 1:
                    embedding = np.column_stack([embedding[:, 0], np.zeros(len(embedding))])
                explained_ratio = [round(float(v), 4) for v in getattr(est, "explained_variance_ratio_", [])] or None
                hyperparams = {"n_components": lda_comp, "solver": solver, "supervisedClasses": n_cls}
                pros = ["Supervised class-discriminant projection maximizing between-class separation", "Analytic linear axes"]
                cons = ["Bounded to at most C - 1 components"]
            elif aid == "autoencoder_dl" and torch_mod is not None:
                est = TorchAutoencoderReducer(n_components=2, epochs=int(mp.get("epochs", 45)), random_state=42)
                embedding = est.fit_transform(X_scaled)
                recon = est.inverse_transform(embedding)
                recon_err = round(float(np.mean((X_scaled - recon) ** 2)), 5)
                hyperparams = {"n_components": 2, "epochs": int(mp.get("epochs", 45))}
                pros = ["Learns smooth non-linear latent encoding with inverse reconstruction", "Supports .transform()"]
                cons = ["Non-orthogonal latent features without analytic variance ratios"]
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
                "method": "Component Linear Loadings" if loadings_imp else "Manifold & Distance Preservation",
                "narrative": (
                    f"{algo['name']} captured {round(sum(explained_ratio) * 100, 1)}% variance with trustworthiness {round(float(metrics.get('trustworthiness') or 0), 3)}."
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
                    "family": algo.get("category") or algo.get("family", "Dimensionality Reduction"),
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
