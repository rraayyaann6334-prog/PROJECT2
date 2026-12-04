"""Intelligent Algorithm Recommendation Engine across all 6 ML paradigms."""

from __future__ import annotations

from typing import Any

from .capabilities import detect_capabilities

# Complete 42-algorithm scientific catalog organized cleanly by paradigm
ALGORITHM_CATALOG: dict[str, list[dict[str, Any]]] = {
    "classification": [
        {"id": "logistic_regression", "name": "Logistic Regression (L2)", "family": "Linear", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "decision_tree_classifier", "name": "Decision Tree Classifier", "family": "Tree", "interpretable": True, "requires_scaling": False, "library": "sklearn"},
        {"id": "random_forest_classifier", "name": "Random Forest Classifier", "family": "Ensemble Bagging", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "svm_classifier", "name": "Support Vector Machine (RBF/Linear)", "family": "Kernel", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "knn_classifier", "name": "K-Nearest Neighbors Classifier", "family": "Instance-Based", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "naive_bayes", "name": "Gaussian Naive Bayes", "family": "Probabilistic", "interpretable": True, "requires_scaling": False, "library": "sklearn"},
        {"id": "gradient_boosting_classifier", "name": "Gradient Boosting Classifier", "family": "Boosting", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "adaboost_classifier", "name": "AdaBoost Classifier", "family": "Boosting", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "xgboost_classifier", "name": "XGBoost Classifier", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "xgboost"},
        {"id": "lightgbm_classifier", "name": "LightGBM Classifier", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "lightgbm"},
        {"id": "catboost_classifier", "name": "CatBoost Classifier", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "catboost"},
        {"id": "mlp_classifier", "name": "Neural Network Classifier (PyTorch MLP)", "family": "Deep Learning", "interpretable": False, "requires_scaling": True, "library": "torch"},
    ],
    "regression": [
        {"id": "linear_regression", "name": "Ordinary Least Squares Regression", "family": "Linear", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "ridge_regression", "name": "Ridge Regression (L2)", "family": "Linear Regularized", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "lasso_regression", "name": "Lasso Regression (L1 Sparse)", "family": "Linear Regularized", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "elastic_net", "name": "Elastic Net Regression (L1+L2)", "family": "Linear Regularized", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "decision_tree_regressor", "name": "Decision Tree Regressor", "family": "Tree", "interpretable": True, "requires_scaling": False, "library": "sklearn"},
        {"id": "random_forest_regressor", "name": "Random Forest Regressor", "family": "Ensemble Bagging", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "svr_regressor", "name": "Support Vector Regression (SVR)", "family": "Kernel", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "knn_regressor", "name": "K-Nearest Neighbors Regressor", "family": "Instance-Based", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "gradient_boosting_regressor", "name": "Gradient Boosting Regressor", "family": "Boosting", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "xgboost_regressor", "name": "XGBoost Regressor", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "xgboost"},
        {"id": "lightgbm_regressor", "name": "LightGBM Regressor", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "lightgbm"},
        {"id": "catboost_regressor", "name": "CatBoost Regressor", "family": "Gradient Boosting", "interpretable": False, "requires_scaling": False, "library": "catboost"},
        {"id": "mlp_regressor", "name": "Neural Network Regressor (PyTorch MLP)", "family": "Deep Learning", "interpretable": False, "requires_scaling": True, "library": "torch"},
    ],
    "clustering": [
        {"id": "kmeans", "name": "K-Means Clustering (Auto-K Silhouette)", "family": "Centroid", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "dbscan", "name": "DBSCAN Density Clustering", "family": "Density", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "hierarchical_clustering", "name": "Hierarchical Ward Clustering", "family": "Hierarchical", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "gmm", "name": "Gaussian Mixture Models (EM)", "family": "Probabilistic", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "agglomerative_clustering", "name": "Agglomerative Clustering (Cosine/Average)", "family": "Hierarchical", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
    ],
    "anomaly_detection": [
        {"id": "isolation_forest", "name": "Isolation Forest", "family": "Tree Isolation", "interpretable": False, "requires_scaling": False, "library": "sklearn"},
        {"id": "local_outlier_factor", "name": "Local Outlier Factor (LOF)", "family": "Density Neighborhood", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "one_class_svm", "name": "One-Class SVM (RBF)", "family": "Kernel Boundary", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "autoencoder_anomaly", "name": "PyTorch Autoencoder Anomaly Detector", "family": "Deep Reconstruction", "interpretable": False, "requires_scaling": True, "library": "torch"},
    ],
    "time_series": [
        {"id": "arima", "name": "ARIMA (Autoregressive Integrated MA)", "family": "Classical Statistical", "interpretable": True, "requires_scaling": False, "library": "statsmodels"},
        {"id": "sarima", "name": "SARIMA (Seasonal ARIMA)", "family": "Seasonal Statistical", "interpretable": True, "requires_scaling": False, "library": "statsmodels"},
        {"id": "exponential_smoothing", "name": "Holt-Winters Exponential Smoothing", "family": "State Space", "interpretable": True, "requires_scaling": False, "library": "statsmodels"},
        {"id": "prophet", "name": "Prophet Additive Time-Series Model", "family": "Generalized Additive", "interpretable": True, "requires_scaling": False, "library": "prophet"},
        {"id": "ml_lag_forecasting", "name": "ML Lag & Rolling Forecaster (LightGBM/Ridge)", "family": "Supervised Temporal ML", "interpretable": False, "requires_scaling": False, "library": "lightgbm"},
    ],
    "dimensionality_reduction": [
        {"id": "pca", "name": "Principal Component Analysis (PCA)", "family": "Linear Projection", "interpretable": True, "requires_scaling": True, "library": "sklearn"},
        {"id": "tsne", "name": "t-SNE Manifold Embedding", "family": "Nonlinear Local Manifold", "interpretable": False, "requires_scaling": True, "library": "sklearn"},
        {"id": "umap", "name": "UMAP Topological Manifold", "family": "Nonlinear Topological", "interpretable": False, "requires_scaling": True, "library": "umap"},
    ],
}


def recommend_algorithms(
    profile: dict[str, Any],
    task_type: str,
    research_objective: str = "",
    compute_budget: str = "balanced",
    selected_algorithms: list[str] | None = None,
) -> dict[str, Any]:
    """Select ONLY scientifically suitable algorithms based on dataset structure & constraints."""
    caps = detect_capabilities()
    libs = caps.get("libraries", {})

    n_rows = int(profile.get("rowCount", 0))
    fcounts = profile.get("featureCounts", {})
    n_num = int(fcounts.get("numerical", 0))
    n_cat = int(fcounts.get("categorical", 0)) + int(fcounts.get("binary", 0))
    n_features = max(1, n_num + n_cat)
    overall_missing = float(profile.get("overallMissingPct", 0.0))
    imbalance = profile.get("imbalance", {})
    is_imbalanced = bool(imbalance.get("isImbalanced", False))
    is_severely_imbalanced = bool(imbalance.get("isSeverelyImbalanced", False))
    n_high_corr = len(profile.get("highCorrelations", []))
    obj_lower = (research_objective or "").lower()
    prefer_interpretable = any(k in obj_lower for k in ("interpret", "explain", "transparent", "clinical", "linear", "coefficient"))

    catalog = ALGORITHM_CATALOG.get(task_type, [])
    evaluated: list[dict[str, Any]] = []

    for algo in catalog:
        aid = algo["id"]
        req_lib = algo["library"]
        lib_installed = bool(libs.get(req_lib, {}).get("installed", False))
        # Special fallback check for ml_lag_forecasting -> sklearn is always present even without lightgbm
        if aid == "ml_lag_forecasting" and not lib_installed:
            lib_installed = bool(libs.get("sklearn", {}).get("installed", False))

        suitable = True
        skip_reason: str | None = None
        score = 68.0
        reasons: list[str] = []

        if not lib_installed:
            suitable = False
            skip_reason = f"Required runtime dependency '{req_lib}' is not available."

        # Task- and dataset-specific suitability rules
        if suitable:
            if prefer_interpretable and algo["interpretable"]:
                score += 14.0
                reasons.append("High scientific interpretability matches your research objective")

            # Small dataset rules (N < 120)
            if n_rows < 120:
                if aid in {"mlp_classifier", "mlp_regressor", "autoencoder_anomaly"}:
                    suitable = False
                    skip_reason = f"Deep neural weights underfit / overfit at small sample size (N={n_rows} < 120)."
                elif aid in {"xgboost_classifier", "xgboost_regressor", "lightgbm_classifier", "lightgbm_regressor"} and n_rows < 45:
                    suitable = False
                    skip_reason = f"Histogram gradient boosting requires N >= 45 rows for reliable split binning (N={n_rows})."
                elif aid in {"logistic_regression", "ridge_regression", "lasso_regression", "elastic_net", "naive_bayes", "decision_tree_classifier", "decision_tree_regressor", "random_forest_classifier", "random_forest_regressor", "catboost_classifier", "catboost_regressor"}:
                    score += 12.0
                    reasons.append(f"Well-regularized on small-N cohort (N={n_rows})")

            # Large dataset scalability rules (N > 12000)
            if n_rows > 12000 and suitable:
                if aid in {"svm_classifier", "svr_regressor", "one_class_svm"}:
                    suitable = False
                    skip_reason = f"Exact kernel matrix scales O(N^2–N^3); excluded at N={n_rows} to avoid excessive compute."
                elif aid in {"knn_classifier", "knn_regressor", "local_outlier_factor", "hierarchical_clustering", "agglomerative_clustering"} and n_rows > 25000:
                    suitable = False
                    skip_reason = f"Pairwise O(N^2) distance/linkage computation exceeds budget at N={n_rows}."
                elif aid in {"lightgbm_classifier", "lightgbm_regressor", "xgboost_classifier", "xgboost_regressor", "catboost_classifier", "catboost_regressor"}:
                    score += 15.0
                    reasons.append(f"Histogram/GPU-friendly gradient boosting scales cleanly to N={n_rows}")

            # Multicollinearity & high-dimensionality (p/N or high |r|)
            if (n_high_corr >= 2 or n_features > max(20, n_rows // 4)) and suitable:
                if aid in {"naive_bayes"}:
                    suitable = False
                    skip_reason = "Gaussian Naive Bayes feature-independence assumption violated by strong inter-feature collinearity."
                elif aid in {"ridge_regression", "lasso_regression", "elastic_net", "logistic_regression", "pca"}:
                    score += 12.0
                    reasons.append("Regularization handles correlated or high-dimensional predictors stably")

            # Mixed numeric + high categorical ratio
            if n_cat >= 2 and suitable:
                if aid in {"catboost_classifier", "catboost_regressor", "lightgbm_classifier", "lightgbm_regressor"}:
                    score += 11.0
                    reasons.append(f"Handles mixed numerical ({n_num}) + categorical ({n_cat}) structure natively")
                elif aid in {"naive_bayes"} and n_cat > n_num:
                    suitable = False
                    skip_reason = "Gaussian likelihood is suboptimal when features are predominantly categorical one-hot indicators."

            # Severe imbalance handling
            if is_severely_imbalanced and task_type == "classification" and suitable:
                if aid in {"lightgbm_classifier", "xgboost_classifier", "catboost_classifier", "random_forest_classifier", "logistic_regression"}:
                    score += 12.0
                    reasons.append("Supports native class weighting / scale_pos_weight under severe imbalance")
                elif aid in {"adaboost_classifier", "knn_classifier"}:
                    score -= 10.0
                    reasons.append("Sensitive to majority-class dominance without calibrated resampling")

            # Anomaly detection specific
            if task_type == "anomaly_detection" and suitable:
                if aid == "autoencoder_anomaly" and n_num < 4:
                    suitable = False
                    skip_reason = f"Autoencoder bottleneck requires >= 4 numeric features (found {n_num})."
                elif aid == "isolation_forest":
                    score += 14.0
                    reasons.append("Invariant to feature scaling; robust baseline for multivariate anomaly isolation")
                elif aid == "local_outlier_factor":
                    score += 8.0
                    reasons.append("Detects local density deviationsMissed by global thresholds")

            # Time-series specific
            if task_type == "time_series" and suitable:
                if n_rows < 36 and aid == "sarima":
                    suitable = False
                    skip_reason = f"SARIMA seasonal lag estimation requires >= 36 observations (N={n_rows})."
                elif aid == "prophet":
                    score += 12.0
                    reasons.append("Captures trend changepoints and calendar seasonality with uncertainty intervals")
                elif aid == "ml_lag_forecasting":
                    score += 13.0
                    reasons.append("Captures non-linear exogenous + autoregressive lag patterns")

            # Dimensionality reduction specific
            if task_type == "dimensionality_reduction" and suitable:
                if aid == "tsne" and n_rows > 8000:
                    suitable = False
                    skip_reason = f"t-SNE pairwise perplexity scales quadratically beyond N=8000 (N={n_rows}); use PCA/UMAP."
                elif aid == "pca":
                    score += 10.0
                    reasons.append("Deterministic orthogonal variance decomposition with exact loadings")
                elif aid == "umap":
                    score += 12.0
                    reasons.append("Preserves both local and global non-linear manifold structure")

            # Missingness bonus for native NaN tree learners
            if overall_missing > 5.0 and suitable and aid in {
                "xgboost_classifier", "xgboost_regressor", "lightgbm_classifier", "lightgbm_regressor", "catboost_classifier", "catboost_regressor"
            }:
                score += 8.0
                reasons.append("Learns optimal default split directions even under missing values")

        if not reasons and suitable:
            reasons.append(f"Balanced {algo['family'].lower()} candidate for {task_type.replace('_', ' ')}")

        evaluated.append(
            {
                **algo,
                "suitable": suitable,
                "suitabilityScore": round(score, 1) if suitable else 0.0,
                "reasons": reasons,
                "skipReason": skip_reason,
                "available": lib_installed,
            }
        )

    suitable_algos = [a for a in evaluated if a["suitable"]]
    suitable_algos.sort(key=lambda a: a["suitabilityScore"], reverse=True)
    skipped_algos = [a for a in evaluated if not a["suitable"]]

    budget_cap = 3 if compute_budget == "fast" else (6 if compute_budget == "balanced" else len(suitable_algos))

    if selected_algorithms:
        chosen = [a for a in evaluated if a["id"] in selected_algorithms and a["available"]]
    else:
        chosen = suitable_algos[:budget_cap]

    # Always keep at least one fast interpretable baseline when supervised & budget allows
    if not selected_algorithms and task_type in {"classification", "regression"} and len(chosen) < len(suitable_algos):
        baseline_id = "logistic_regression" if task_type == "classification" else "ridge_regression"
        if not any(c["id"] == baseline_id for c in chosen):
            base_match = next((a for a in suitable_algos if a["id"] == baseline_id), None)
            if base_match:
                chosen = chosen[:-1] + [base_match] if len(chosen) >= budget_cap and budget_cap > 1 else chosen + [base_match]

    return {
        "taskType": task_type,
        "recommended": chosen,
        "allSuitable": suitable_algos,
        "skipped": skipped_algos,
        "catalog": evaluated,
        "computeBudget": compute_budget,
        "flamlAvailable": bool(libs.get("flaml", {}).get("installed", False)),
        "optunaAvailable": bool(libs.get("optuna", {}).get("installed", False)),
    }
