"""Intelligent 3-Tier Algorithm Recommendation Engine across 13 ML categories."""

from __future__ import annotations

from typing import Any

from .algorithm_catalog import get_algorithms_for_problem
from .capabilities import detect_capabilities


def _compatibility_label(score: float, suitable: bool) -> str:
    if not suitable:
        return "Incompatible"
    if score >= 85.0:
        return "High Compatibility"
    if score >= 70.0:
        return "Strong Match"
    return "Conditional Match"


def recommend_algorithms(
    profile: dict[str, Any],
    task_type: str,
    research_objective: str = "",
    compute_budget: str = "balanced",
    selected_algorithms: list[str] | None = None,
    has_target_labels: bool | None = None,
) -> dict[str, Any]:
    """Filter incompatible models first, then rank & group into Best / Alternative / Advanced tiers."""
    caps = detect_capabilities()
    libs = caps.get("libraries", {})

    n_rows = int(profile.get("rowCount", 0))
    fcounts = profile.get("featureCounts", {})
    n_num = int(fcounts.get("numerical", 0))
    n_cat = int(fcounts.get("categorical", 0)) + int(fcounts.get("binary", 0))
    n_features = max(1, n_num + n_cat)
    overall_missing = float(profile.get("overallMissingPct", 0.0))
    imbalance = profile.get("imbalance", {})
    is_severely_imbalanced = bool(imbalance.get("isSeverelyImbalanced", False))
    n_high_corr = len(profile.get("highCorrelations", []))
    obj_lower = (research_objective or "").lower()
    prefer_interpretable = any(
        k in obj_lower
        for k in ("interpret", "explain", "transparent", "clinical", "linear", "coefficient", "white-box")
    )
    prefer_deep = any(k in obj_lower for k in ("deep learning", "neural", "lstm", "transformer", "cnn", "rnn"))

    # Check if valid discrete target exists for supervised reduction (LDA)
    has_cls_target = has_target_labels if has_target_labels is not None else any(
        t.get("suggestedTask") == "classification" for t in profile.get("potentialTargets", [])
    )

    catalog = get_algorithms_for_problem(task_type)
    evaluated: list[dict[str, Any]] = []

    for algo in catalog:
        aid = algo["id"]
        req_lib = algo.get("library", "sklearn")
        req_meta = algo.get("inputRequirements", {})
        min_rows = int(req_meta.get("minRows", 10))
        lib_installed = bool(libs.get(req_lib, {}).get("installed", False))

        if aid in {"ts_gradient_boosting", "ts_random_forest", "hdbscan"} and libs.get("sklearn", {}).get("installed", False):
            lib_installed = True

        suitable = True
        skip_reason: str | None = None
        score = 68.0
        reasons: list[str] = []

        if not lib_installed:
            suitable = False
            skip_reason = f"Required framework '{req_lib}' is not installed in active runtime."

        # Minimum sample size check
        if suitable and n_rows < min_rows:
            suitable = False
            skip_reason = f"Requires at least {min_rows} observations (dataset has N={n_rows})."

        # Supervised labels check for LDA reduction
        if suitable and aid == "lda_reduction" and not has_cls_target:
            suitable = False
            skip_reason = "Linear Discriminant Analysis (LDA) requires discrete class labels."

        # Feature type check (numericRequired with 0 numeric columns)
        if suitable and req_meta.get("numericRequired") and n_num == 0:
            suitable = False
            skip_reason = "Requires continuous numeric predictors (0 numerical features detected)."

        # Dimension constraints for CNN/Autoencoder
        if suitable and aid in {"cnn_classifier", "cnn_regressor", "autoencoder_anomaly", "autoencoder_dl"} and n_num < 4:
            suitable = False
            skip_reason = f"Architecture requires >= 4 numerical features (found {n_num})."

        if suitable:
            if prefer_interpretable and algo.get("interpretable"):
                score += 15.0
                reasons.append("High scientific interpretability matches your research objective.")

            if prefer_deep and algo.get("categoryId") == "deep_learning":
                score += 14.0
                reasons.append("Neural architecture matches deep learning research objective.")

            # Small cohort suitability (N < 120)
            if n_rows < 120:
                if algo.get("categoryId") == "deep_learning":
                    suitable = False
                    skip_reason = f"Deep neural networks overfit small tabular cohorts (N={n_rows} < 120)."
                elif aid in {"xgboost_classifier", "xgboost_regressor", "lightgbm_classifier", "lightgbm_regressor", "hist_gradient_boosting_classifier", "hist_gradient_boosting_regressor"} and n_rows < 40:
                    suitable = False
                    skip_reason = f"Gradient boosted binning requires N >= 40 observations (found N={n_rows})."
                elif aid in {"stacking_classifier", "stacking_regressor"} and n_rows < 45:
                    suitable = False
                    skip_reason = f"Out-of-fold stacking requires N >= 45 samples (found N={n_rows})."
                elif aid in {
                    "logistic_regression", "ridge_regression", "lasso_regression", "elastic_net",
                    "naive_bayes", "decision_tree_classifier", "decision_tree_regressor",
                    "random_forest_classifier", "random_forest_regressor", "catboost_classifier", "catboost_regressor",
                }:
                    score += 13.0
                    reasons.append(f"Well-regularized generalization on compact cohorts (N={n_rows}).")

            # Large dataset scalability guard (N > 12000)
            if n_rows > 12000 and suitable:
                if aid in {"svm_classifier", "svr_regressor", "nu_svc", "nu_svr", "one_class_svm"}:
                    suitable = False
                    skip_reason = f"Exact O(N²–N³) kernel SVM excluded at N={n_rows} to avoid excessive memory/compute."
                elif aid in {"gaussian_process_classifier", "gaussian_process_regressor", "spectral_clustering", "kernel_pca"}:
                    suitable = False
                    skip_reason = f"Cubic O(N³) Cholesky/Laplacian decomposition unsuitable at N={n_rows}."
                elif aid in {"knn_classifier", "knn_regressor", "radius_neighbors_classifier", "radius_neighbors_regressor", "local_outlier_factor", "agglomerative_clustering", "optics", "mean_shift"} and n_rows > 25000:
                    suitable = False
                    skip_reason = f"Pairwise O(N²) neighborhood graph exceeds compute budget at N={n_rows}."
                elif aid in {"lightgbm_classifier", "lightgbm_regressor", "xgboost_classifier", "xgboost_regressor", "catboost_classifier", "catboost_regressor", "hist_gradient_boosting_classifier", "hist_gradient_boosting_regressor", "sgd_classifier", "sgd_regressor", "minibatch_kmeans", "incremental_pca"}:
                    score += 15.0
                    reasons.append(f"Scales sub-linearly / linearly cleanly to N={n_rows} observations.")

            if n_rows > 1500 and aid in {"gaussian_process_classifier", "gaussian_process_regressor"} and suitable:
                suitable = False
                skip_reason = f"Exact Gaussian Process O(N³) Cholesky matrix is restricted to N <= 1,500 (found N={n_rows})."

            if n_rows > 5000 and aid in {"spectral_clustering", "kernel_pca", "mean_shift"} and suitable:
                suitable = False
                skip_reason = f"Quadratic/cubic manifold eigensolver exceeds threshold at N={n_rows} > 5,000."

            # High correlation / collinearity handling
            if (n_high_corr >= 2 or n_features > max(20, n_rows // 4)) and suitable:
                if aid in {"naive_bayes"}:
                    suitable = False
                    skip_reason = "Gaussian independence assumption violated by strong feature collinearity."
                elif aid in {"ridge_regression", "elastic_net", "logistic_regression", "pca", "truncated_svd"}:
                    score += 12.0
                    reasons.append("Regularized / orthogonal weights remain stable under strong feature correlations.")

            # Distance & kernel curse of dimensionality
            if n_features > 35 and suitable and aid in {"knn_classifier", "knn_regressor", "radius_neighbors_classifier", "radius_neighbors_regressor"}:
                score -= 9.0
                reasons.append("Euclidean distance contrast attenuates slightly above D=35 features.")

            # Mixed numeric + categorical affinity
            if n_cat >= 2 and suitable:
                if aid in {"catboost_classifier", "catboost_regressor", "lightgbm_classifier", "lightgbm_regressor", "random_forest_classifier", "random_forest_regressor"}:
                    score += 10.0
                    reasons.append(f"Naturally integrates mixed numerical ({n_num}) and categorical ({n_cat}) structure.")
                elif aid == "naive_bayes" and n_cat > n_num:
                    suitable = False
                    skip_reason = "Gaussian likelihood unsuitable when categorical predictors outnumber continuous features."

            # Imbalance handling
            if is_severely_imbalanced and task_type == "classification" and suitable:
                if aid in {"lightgbm_classifier", "xgboost_classifier", "catboost_classifier", "random_forest_classifier", "logistic_regression", "complement_nb", "hist_gradient_boosting_classifier"}:
                    score += 12.0
                    reasons.append("Calibrated class weighting / gradient imbalance compensation.")
                elif aid in {"adaboost_classifier", "knn_classifier"}:
                    score -= 10.0
                    reasons.append("Sensitive to skewed class ratios without oversampling.")

            # Missingness tolerance bonus
            if overall_missing > 5.0 and suitable and req_meta.get("missingTolerant"):
                score += 9.0
                reasons.append("Natively learns optimal missing-value split paths alongside pipeline imputation.")

            # Task-specific boosts
            if task_type == "clustering" and suitable:
                if aid in {"kmeans", "hdbscan", "gmm"}:
                    score += 14.0
                    reasons.append("Strong clustering topology coverage across centroid, density & probabilistic shapes.")
                elif aid == "minibatch_kmeans" and n_rows >= 300:
                    score += 9.0
                    reasons.append("Low-latency mini-batch centroid convergence.")
            elif task_type == "anomaly_detection" and suitable:
                if aid in {"isolation_forest", "local_outlier_factor"}:
                    score += 14.0
                    reasons.append("High sensitivity to global isolation splits and local density anomalies.")
                elif aid == "elliptic_envelope" and (n_num < 2 or n_features > max(12, n_rows // 5)):
                    suitable = False
                    skip_reason = "MCD robust covariance requires continuous D >= 2 and N >> D."
            elif task_type == "time_series" and suitable:
                if aid == "sarima" and n_rows < 36:
                    suitable = False
                    skip_reason = f"Seasonal SARIMA requires >= 36 observations (found N={n_rows})."
                elif aid in {"sarimax", "ts_gradient_boosting", "exponential_smoothing", "arima", "prophet"}:
                    score += 12.0
                    reasons.append("Captures temporal autocorrelation, seasonality, or rolling dynamics rigorously.")
            elif task_type == "dimensionality_reduction" and suitable:
                if aid == "tsne" and n_rows > 8000:
                    suitable = False
                    skip_reason = f"Exact t-SNE O(N²) exceeds fast execution threshold at N={n_rows} > 8000."
                elif aid in {"pca", "umap", "lda_reduction"}:
                    score += 12.0
                    reasons.append("Strong global variance or local manifold geometry preservation.")
            elif task_type == "association_rule_mining" and suitable:
                if aid in {"fp_growth", "apriori", "eclat"}:
                    score += 14.0
                    reasons.append("Mines frequent co-occurrence itemsets cleanly using Support, Confidence & Lift.")

            # Natural bias by catalog tier
            if algo.get("tierBias") == "best":
                score += 8.0
            elif algo.get("tierBias") == "advanced":
                score -= 2.0

        if not reasons and suitable:
            reasons.extend(algo.get("suitabilityConditions", [f"Compatible {algo['category'].lower()} estimator."])[:2])

        final_score = round(max(10.0, min(99.0, score)), 1) if suitable else 0.0
        evaluated.append(
            {
                **algo,
                "suitable": suitable,
                "suitabilityScore": final_score,
                "compatibilityLevel": _compatibility_label(final_score, suitable),
                "reasons": reasons,
                "whyRecommended": " ".join(reasons) if suitable else (skip_reason or ""),
                "skipReason": skip_reason,
                "available": lib_installed,
            }
        )

    suitable_algos = [a for a in evaluated if a["suitable"]]
    suitable_algos.sort(key=lambda a: a["suitabilityScore"], reverse=True)
    skipped_algos = [a for a in evaluated if not a["suitable"]]

    # Partition into explicit Module 5 Groups A, B, C
    advanced_group = [
        a for a in suitable_algos
        if a.get("tierBias") == "advanced" or a.get("categoryId") == "deep_learning"
    ]
    non_advanced = [a for a in suitable_algos if a not in advanced_group]
    best_group = non_advanced[:4]
    alternative_group = non_advanced[4:12]

    for item in best_group:
        item["recommendationGroup"] = "best"
    for item in alternative_group:
        item["recommendationGroup"] = "alternative"
    for item in advanced_group:
        item["recommendationGroup"] = "advanced"

    # Compute budget shortlist for Automatic Mode (capped to prevent runaway runtimes)
    if selected_algorithms:
        chosen = [a for a in evaluated if a["id"] in selected_algorithms and a["available"]]
    else:
        if compute_budget == "fast":
            chosen = best_group[:3]
        elif compute_budget == "thorough":
            chosen = (best_group + alternative_group[:4] + advanced_group[:2])[:10]
        else:
            chosen = (best_group + alternative_group[:2])[:6]

        if task_type in {"classification", "regression"} and len(chosen) < len(suitable_algos):
            baseline_id = "logistic_regression" if task_type == "classification" else "ridge_regression"
            if not any(c["id"] == baseline_id for c in chosen):
                base_match = next((a for a in suitable_algos if a["id"] == baseline_id), None)
                if base_match:
                    chosen = (chosen[:-1] + [base_match]) if len(chosen) >= 4 else (chosen + [base_match])

    return {
        "taskType": task_type,
        "recommended": chosen,
        "bestRecommendations": best_group,
        "alternativeRecommendations": alternative_group,
        "advancedRecommendations": advanced_group,
        "allSuitable": suitable_algos,
        "skipped": skipped_algos,
        "catalog": evaluated,
        "computeBudget": compute_budget,
        "flamlAvailable": bool(libs.get("flaml", {}).get("installed", False)),
        "optunaAvailable": bool(libs.get("optuna", {}).get("installed", False)),
    }
