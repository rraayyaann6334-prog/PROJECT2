"""Automatic Machine Learning Task Detection with Ambiguity Resolution."""

from __future__ import annotations

from typing import Any

SUPPORTED_TASKS = [
    "classification",
    "regression",
    "clustering",
    "time_series",
    "anomaly_detection",
    "dimensionality_reduction",
    "association_rule_mining",
]

DEFAULT_PRIMARY_METRICS: dict[str, list[dict[str, str]]] = {
    "classification": [
        {"id": "f1_weighted", "label": "F1 Score (Weighted)"},
        {"id": "roc_auc", "label": "ROC-AUC"},
        {"id": "pr_auc", "label": "PR-AUC (Average Precision)"},
        {"id": "accuracy", "label": "Accuracy"},
        {"id": "balanced_accuracy", "label": "Balanced Accuracy"},
        {"id": "log_loss", "label": "Log Loss"},
    ],
    "regression": [
        {"id": "r2", "label": "R² Score"},
        {"id": "rmse", "label": "RMSE"},
        {"id": "mae", "label": "MAE"},
        {"id": "mse", "label": "MSE"},
        {"id": "mape", "label": "MAPE"},
    ],
    "clustering": [
        {"id": "silhouette", "label": "Silhouette Score"},
        {"id": "calinski_harabasz", "label": "Calinski-Harabasz Score"},
        {"id": "davies_bouldin", "label": "Davies-Bouldin Index"},
    ],
    "time_series": [
        {"id": "rmse", "label": "Forecast RMSE"},
        {"id": "mae", "label": "Forecast MAE"},
        {"id": "mape", "label": "Forecast MAPE"},
    ],
    "anomaly_detection": [
        {"id": "pr_auc", "label": "Anomaly PR-AUC / Separation"},
        {"id": "roc_auc", "label": "Anomaly ROC-AUC"},
        {"id": "f1", "label": "Anomaly F1"},
        {"id": "silhouette", "label": "Anomaly Score Contrast"},
    ],
    "dimensionality_reduction": [
        {"id": "trustworthiness", "label": "Neighborhood Trustworthiness"},
        {"id": "explained_variance", "label": "Explained Variance Ratio"},
    ],
    "association_rule_mining": [
        {"id": "mean_lift", "label": "Mean Rule Lift"},
        {"id": "max_lift", "label": "Peak Lift"},
        {"id": "mean_confidence", "label": "Mean Confidence"},
        {"id": "rule_count", "label": "Valid Rule Count"},
    ],
}

OBJECTIVE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "classification": ("classify", "classification", "predict category", "label", "diagnosis", "malignant", "benign", "species", "fraud", "binary", "multiclass", "detect class"),
    "regression": ("regress", "regression", "predict continuous", "house price", "magnitude", "estimate continuous", "numerical target", "medv"),
    "clustering": ("cluster", "clustering", "segment", "group", "unsupervised", "phenotype", "subpopulation", "zone", "discover groups"),
    "time_series": ("time series", "time-series", "forecast", "future", "temporal", "trend", "weather", "horizon", "daily", "monthly", "over time", "sequence"),
    "anomaly_detection": ("anomaly", "anomalies", "outlier", "outliers", "fraud", "abnormal", "unusual", "rare event", "novelty", "aftershock spike"),
    "dimensionality_reduction": ("dimensionality", "reduce dimension", "pca", "tsne", "t-sne", "umap", "compress", "visualize manifold", "embedding"),
    "association_rule_mining": ("association", "rule", "basket", "co-occurrence", "cooccurrence", "apriori", "fp-growth", "fpgrowth", "eclat", "frequent itemset", "market basket", "items"),
}


def detect_ml_tasks(
    profile: dict[str, Any],
    research_objective: str = "",
    task_override: str | None = None,
    target_override: str | None = None,
) -> dict[str, Any]:
    """Infer valid ML paradigms, rank suitability, and flag ambiguous objectives."""
    n_rows = int(profile.get("rowCount", 0))
    num_cols: list[str] = profile.get("numericalColumns", [])
    cat_cols: list[str] = profile.get("categoricalColumns", [])
    bin_cols: list[str] = profile.get("binaryColumns", [])
    dt_cols: list[str] = profile.get("datetimeColumns", [])
    potential_targets: list[dict[str, Any]] = profile.get("potentialTargets", [])
    imbalance = profile.get("imbalance", {})
    obj_lower = (research_objective or "").strip().lower()

    # Check if user objective matches specific tasks
    objective_matches: dict[str, float] = {t: 0.0 for t in SUPPORTED_TASKS}
    for task, kws in OBJECTIVE_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in obj_lower)
        if hits > 0:
            objective_matches[task] = min(48.0, 26.0 + 16.0 * hits)
    has_explicit_objective = any(v > 0 for v in objective_matches.values())

    candidates: list[dict[str, Any]] = []

    best_cls_target = next(
        (t for t in potential_targets if t["suggestedTask"] == "classification"),
        None,
    )
    best_reg_target = next(
        (t for t in potential_targets if t["suggestedTask"] == "regression"),
        None,
    )

    if target_override:
        override_meta = next((t for t in potential_targets if t["column"] == target_override), None)
        if override_meta:
            if override_meta["suggestedTask"] == "classification":
                best_cls_target = override_meta
            else:
                best_reg_target = override_meta
        else:
            col_meta = next((c for c in profile.get("columns", []) if c["name"] == target_override), None)
            if col_meta and col_meta.get("inferredType") in {"binary", "categorical"}:
                best_cls_target = {"column": target_override, "suggestedTask": "classification", "score": 80, "uniqueCount": col_meta.get("uniqueCount", 2), "reasons": ["User-selected target"]}
            elif col_meta and col_meta.get("inferredType") == "numerical":
                best_reg_target = {"column": target_override, "suggestedTask": "regression", "score": 80, "uniqueCount": col_meta.get("uniqueCount", 20), "reasons": ["User-selected target"]}

    # 1. Classification candidate
    if best_cls_target is not None:
        cls_base = min(92.0, 50.0 + float(best_cls_target.get("score", 40)) * 0.42)
        score = cls_base + objective_matches["classification"] - (16.0 if (has_explicit_objective and objective_matches["classification"] == 0) else 0.0)
        if imbalance.get("evaluatedColumn") == best_cls_target["column"] and imbalance.get("isSeverelyImbalanced"):
            metric_rec = "pr_auc"
            rationale = f"Supervised classification on '{best_cls_target['column']}' ({best_cls_target.get('uniqueCount')} classes) with severe class imbalance ({imbalance.get('imbalanceRatio')}:1); PR-AUC/F1 recommended."
        else:
            metric_rec = "f1_weighted"
            rationale = f"Predict discrete label '{best_cls_target['column']}' ({best_cls_target.get('uniqueCount')} classes) from {len(num_cols) + len(cat_cols) + len(bin_cols) - 1} predictors."
        candidates.append(
            {
                "task": "classification",
                "label": "Classification",
                "score": round(max(10.0, min(99.0, score)), 1),
                "recommendedTarget": best_cls_target["column"],
                "recommendedMetric": metric_rec,
                "rationale": rationale,
            }
        )

    # 2. Regression candidate
    if best_reg_target is not None:
        reg_base = min(92.0, 54.0 + float(best_reg_target.get("score", 35)) * 0.42)
        score = reg_base + objective_matches["regression"] - (16.0 if (has_explicit_objective and objective_matches["regression"] == 0) else 0.0)
        candidates.append(
            {
                "task": "regression",
                "label": "Regression",
                "score": round(max(10.0, min(99.0, score)), 1),
                "recommendedTarget": best_reg_target["column"],
                "recommendedMetric": "r2",
                "rationale": f"Predict continuous numeric target '{best_reg_target['column']}' across {max(1, len(num_cols) + len(cat_cols) + len(bin_cols) - 1)} features.",
            }
        )

    # 3. Time-Series Forecasting candidate
    if dt_cols and len(num_cols) >= 1 and n_rows >= 24:
        ts_target = target_override if target_override in num_cols else (
            best_reg_target["column"] if best_reg_target else num_cols[0]
        )
        # Boost time_series automatically if timestamp is monotonic daily/hourly regularity and no strong tabular ID competing
        dt_meta = next((c for c in profile.get("columns", []) if c["name"] == dt_cols[0]), None)
        is_mono_dt = bool(dt_meta and dt_meta.get("dateSummary", {}).get("isMonotonic"))
        ts_score = min(99.0, (76.0 if is_mono_dt else 66.0) + objective_matches["time_series"])
        candidates.append(
            {
                "task": "time_series",
                "label": "Time-Series Forecasting",
                "score": round(ts_score, 1),
                "recommendedTarget": ts_target,
                "timeColumn": dt_cols[0],
                "recommendedMetric": "rmse",
                "rationale": f"Detected timestamp column '{dt_cols[0]}' paired with continuous series '{ts_target}' ({n_rows} observations).",
            }
        )

    # 4. Anomaly Detection candidate
    anom_base = 34.0
    anom_target = None
    anom_rationale = "Unsupervised multivariate isolation of unusual records without assuming labels."
    anom_metric = "silhouette"
    if imbalance.get("isSeverelyImbalanced"):
        anom_base = 76.0
        anom_target = imbalance.get("evaluatedColumn")
        anom_metric = "pr_auc"
        anom_rationale = f"Minority event rate is {imbalance.get('minorityPct')}% ({imbalance.get('imbalanceRatio')}:1 imbalance) on '{anom_target}'; ideal for unsupervised/semi-supervised anomaly detectors evaluated via PR-AUC."
    elif len(profile.get("highOutlierColumns", [])) >= 2:
        anom_base = 56.0
        anom_rationale = f"Multiple columns exhibit >=5% extreme IQR tail values ({', '.join(profile.get('highOutlierColumns', [])[:4])})."

    if len(num_cols) >= 2:
        candidates.append(
            {
                "task": "anomaly_detection",
                "label": "Anomaly Detection",
                "score": round(min(96.0, anom_base + objective_matches["anomaly_detection"]), 1),
                "recommendedTarget": anom_target,
                "recommendedMetric": anom_metric,
                "rationale": anom_rationale,
            }
        )

    # 5. Clustering candidate
    if len(num_cols) >= 2 and n_rows >= 15:
        clust_base = 76.0 if not potential_targets else 62.0
        candidates.append(
            {
                "task": "clustering",
                "label": "Clustering & Subtype Discovery",
                "score": round(min(99.0, clust_base + objective_matches["clustering"]), 1),
                "recommendedTarget": None,
                "recommendedMetric": "silhouette",
                "rationale": f"Discover natural latent groupings across {len(num_cols)} continuous features without target labels.",
            }
        )

    # 6. Dimensionality Reduction candidate
    if len(num_cols) >= 3 and n_rows >= 15:
        dim_base = 72.0 if len(num_cols) >= 12 else 46.0
        candidates.append(
            {
                "task": "dimensionality_reduction",
                "label": "Dimensionality Reduction",
                "score": round(min(95.0, dim_base + objective_matches["dimensionality_reduction"]), 1),
                "recommendedTarget": best_cls_target["column"] if best_cls_target else None,
                "recommendedMetric": "trustworthiness",
                "rationale": f"Compress and visualize {len(num_cols)} features into low-dimensional embeddings (PCA / t-SNE / UMAP).",
            }
        )

    # 7. Association Rule Mining candidate
    n_discrete = len(cat_cols) + len(bin_cols)
    has_basket_col = any(
        any(tok in c["name"].lower() for tok in ("item", "basket", "product", "transaction", "symptom", "tag"))
        for c in profile.get("columns", [])
    )
    if (n_discrete >= 3 or has_basket_col or objective_matches["association_rule_mining"] > 0 or len(num_cols) >= 3) and n_rows >= 12:
        arm_base = 78.0 if (has_basket_col or (n_discrete >= 4 and len(num_cols) <= 1)) else (58.0 if n_discrete >= 3 else 36.0)
        candidates.append(
            {
                "task": "association_rule_mining",
                "label": "Association Rule Mining",
                "score": round(min(96.0, arm_base + objective_matches["association_rule_mining"]), 1),
                "recommendedTarget": None,
                "recommendedMetric": "mean_lift",
                "rationale": (
                    f"Discover frequent co-occurrence IF→THEN rules across {max(n_discrete, len(num_cols))} attributes "
                    "using Apriori, FP-Growth, and Eclat without needing target labels."
                ),
            }
        )

    if not candidates:
        candidates.append(
            {
                "task": "clustering",
                "label": "Exploratory Clustering",
                "score": 40.0,
                "recommendedTarget": None,
                "recommendedMetric": "silhouette",
                "rationale": "Fallback unsupervised exploration when no clear supervised outcome was detected.",
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Detect genuine multi-task ambiguity (when top two competing tasks are close in score and user did not manually override)
    top_score = candidates[0]["score"]
    competitive = [c for c in candidates if (top_score - c["score"]) <= 18.0]
    ambiguous = (not task_override) and (len(competitive) >= 2) and (not obj_lower)

    clarifying_prompts: list[dict[str, str]] = []
    if ambiguous or len(competitive) >= 2:
        for cand in competitive[:4]:
            clarifying_prompts.append(
                {
                    "task": cand["task"],
                    "label": cand["label"],
                    "questionPrompt": cand["rationale"],
                    "suggestedTarget": cand.get("recommendedTarget") or "Unlabeled / Multivariate",
                }
            )

    selected_task = task_override if task_override in SUPPORTED_TASKS else candidates[0]["task"]
    selected_entry = next((c for c in candidates if c["task"] == selected_task), candidates[0])
    recommended_target = target_override if target_override is not None else selected_entry.get("recommendedTarget")

    return {
        "detectedTask": selected_task,
        "recommendedTarget": recommended_target,
        "recommendedTimeColumn": selected_entry.get("timeColumn") or (dt_cols[0] if dt_cols else None),
        "recommendedPrimaryMetric": selected_entry.get("recommendedMetric") or DEFAULT_PRIMARY_METRICS[selected_task][0]["id"],
        "availablePrimaryMetrics": DEFAULT_PRIMARY_METRICS[selected_task],
        "ambiguous": ambiguous,
        "requiresObjectiveClarification": ambiguous,
        "clarifyingPrompts": clarifying_prompts,
        "candidates": candidates,
        "userOverridden": bool(task_override or target_override),
    }
