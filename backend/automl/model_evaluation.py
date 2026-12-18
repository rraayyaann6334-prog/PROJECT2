"""Comprehensive task-specific evaluation metrics, diagnostic curves & intelligent best-model selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import learning_curve
from sklearn.preprocessing import label_binarize

from .capabilities import sanitize_for_json


def compute_learning_curve_points(
    estimator: Any,
    X: Any,
    y: Any,
    cv: Any,
    scoring: Any,
) -> list[dict[str, Any]]:
    """Compute leak-free learning curve points across training subsets."""
    if len(X) < 30:
        return []
    try:
        train_sizes, train_scores, val_scores = learning_curve(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring,
            train_sizes=np.linspace(0.25, 1.0, 5),
            n_jobs=1,
            error_score=np.nan,
        )
        pts: list[dict[str, Any]] = []
        for idx, n_samples in enumerate(train_sizes):
            tr = train_scores[idx]
            va = val_scores[idx]
            tr_valid = tr[~np.isnan(tr)]
            va_valid = va[~np.isnan(va)]
            if len(tr_valid) == 0 or len(va_valid) == 0:
                continue
            # Flip negative error metrics so higher looks consistent or report exact magnitude
            tr_val = float(np.mean(tr_valid))
            va_val = float(np.mean(va_valid))
            if isinstance(scoring, str) and scoring.startswith("neg_"):
                tr_val = abs(tr_val)
                va_val = abs(va_val)
            pts.append(
                {
                    "trainSamples": int(n_samples),
                    "trainScore": round(tr_val, 4),
                    "valScore": round(va_val, 4),
                }
            )
        return pts
    except Exception:
        return []


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    class_labels: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute full binary/multiclass metrics plus ROC, PR-curve, Confusion Matrix."""
    is_binary = len(class_labels) == 2
    avg_mode = "binary" if is_binary else "weighted"

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, average=avg_mode, pos_label=1 if is_binary else None, zero_division=0)) if is_binary else f1_w

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_labels))))
    cm_payload: dict[str, Any] = {
        "labels": [str(l) for l in class_labels],
        "matrix": cm.tolist(),
        "total": int(len(y_true)),
    }
    if is_binary and cm.shape == (2, 2):
        cm_payload.update(
            {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

    per_class_report: list[dict[str, Any]] = []
    total_support = int(cm.sum()) or 1
    for idx_c, lbl in enumerate(class_labels):
        row_sum = int(cm[idx_c, :].sum())
        col_sum = int(cm[:, idx_c].sum())
        tp_c = int(cm[idx_c, idx_c])
        p_c = float(tp_c / col_sum) if col_sum > 0 else 0.0
        r_c = float(tp_c / row_sum) if row_sum > 0 else 0.0
        f_c = float((2 * p_c * r_c) / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class_report.append(
            {
                "label": str(lbl),
                "precision": round(p_c, 4),
                "recall": round(r_c, 4),
                "f1Score": round(f_c, 4),
                "support": row_sum,
            }
        )
    macro_prec = float(np.mean([r["precision"] for r in per_class_report])) if per_class_report else 0.0
    macro_rec = float(np.mean([r["recall"] for r in per_class_report])) if per_class_report else 0.0
    macro_f1 = float(np.mean([r["f1Score"] for r in per_class_report])) if per_class_report else 0.0
    classification_report_payload = {
        "perClass": per_class_report,
        "macroAvg": {"precision": round(macro_prec, 4), "recall": round(macro_rec, 4), "f1Score": round(macro_f1, 4), "support": total_support},
        "weightedAvg": {"precision": round(prec, 4), "recall": round(rec, 4), "f1Score": round(f1_w, 4), "support": total_support},
    }

    roc_auc_val: float | None = None
    pr_auc_val: float | None = None
    logloss_val: float | None = None
    roc_points: list[dict[str, float]] = []
    pr_points: list[dict[str, float]] = []

    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            logloss_val = float(log_loss(y_true, y_prob, labels=list(range(len(class_labels)))))
        except Exception:
            logloss_val = None

        if is_binary and y_prob.shape[1] >= 2:
            pos_probs = y_prob[:, 1]
            try:
                roc_auc_val = float(roc_auc_score(y_true, pos_probs))
                fpr, tpr, thr = roc_curve(y_true, pos_probs)
                step = max(1, len(fpr) // 30)
                for i in range(0, len(fpr), step):
                    t_val = float(thr[i]) if not np.isinf(thr[i]) else 1.0
                    roc_points.append({"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4), "threshold": round(t_val, 4)})
                if roc_points and (roc_points[-1]["fpr"] < 1.0 or roc_points[-1]["tpr"] < 1.0):
                    roc_points.append({"fpr": 1.0, "tpr": 1.0, "threshold": 0.0})
            except Exception:
                pass
            try:
                pr_auc_val = float(average_precision_score(y_true, pos_probs))
                precs, recs, thr = precision_recall_curve(y_true, pos_probs)
                step = max(1, len(precs) // 30)
                for i in range(0, len(precs), step):
                    t_val = float(thr[i]) if i < len(thr) else 1.0
                    pr_points.append({"recall": round(float(recs[i]), 4), "precision": round(float(precs[i]), 4), "threshold": round(t_val, 4)})
            except Exception:
                pass
        else:
            try:
                roc_auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
                y_bin = label_binarize(y_true, classes=list(range(len(class_labels))))
                if y_bin.shape[1] == y_prob.shape[1]:
                    pr_auc_val = float(average_precision_score(y_bin, y_prob, average="weighted"))
            except Exception:
                pass

    sample_preds = []
    for idx in range(min(40, len(y_true))):
        prob = float(np.max(y_prob[idx])) if y_prob is not None else None
        sample_preds.append(
            {
                "actual": str(class_labels[int(y_true[idx])]),
                "predicted": str(class_labels[int(y_pred[idx])]),
                "correct": int(y_true[idx]) == int(y_pred[idx]),
                "probability": round(prob, 4) if prob is not None else None,
            }
        )

    metrics = sanitize_for_json(
        {
            "accuracy": acc,
            "balancedAccuracy": bal_acc,
            "precision": prec,
            "recall": rec,
            "f1Score": f1_pos if is_binary else f1_w,
            "f1Weighted": f1_w,
            "rocAuc": roc_auc_val,
            "prAuc": pr_auc_val,
            "logLoss": logloss_val,
            "confusionMatrix": cm_payload,
            "classificationReport": classification_report_payload,
        }
    )
    charts = sanitize_for_json(
        {
            "confusionMatrix": cm_payload,
            "rocCurve": roc_points,
            "prCurve": pr_points,
            "testPredictions": sample_preds,
        }
    )
    return metrics, charts


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact regression metrics + actual-vs-predicted + residual diagnostics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    n = len(y_t)

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(1, n - n_features - 1)) if n > n_features + 2 else r2

    # Compute MAPE only when targets are safely away from 0
    mape_val: float | None = None
    mape_note = None
    if np.all(np.abs(y_t) > 1e-6):
        mape_val = float(mean_absolute_percentage_error(y_t, y_p) * 100.0)
    else:
        mape_note = "Omitted because target contains zero or near-zero values."

    residuals = y_t - y_p
    step = max(1, n // 120)
    idx_sample = np.arange(0, n, step)[:120]

    metrics = sanitize_for_json(
        {
            "r2": r2,
            "adjustedR2": adj_r2,
            "rmse": rmse,
            "mae": mae,
            "mse": mse,
            "mape": mape_val,
            "mapeNote": mape_note,
            "residualMean": float(np.mean(residuals)),
            "residualStd": float(np.std(residuals)),
        }
    )
    charts = sanitize_for_json(
        {
            "actualVsPredicted": [
                {"actual": float(y_t[i]), "predicted": float(y_p[i])} for i in idx_sample
            ],
            "residualPlot": [
                {"predicted": float(y_p[i]), "residual": float(residuals[i])} for i in idx_sample
            ],
        }
    )
    return metrics, charts


def evaluate_clustering(X_scaled: np.ndarray, labels: np.ndarray, k_sweep: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate unsupervised cluster separation & compute 2D PCA projection."""
    unique_labels = set(int(l) for l in labels)
    non_noise_mask = labels != -1
    valid_clusters = len([l for l in unique_labels if l != -1])
    noise_count = int(np.sum(labels == -1))

    sil: float | None = None
    db: float | None = None
    ch: float | None = None

    if valid_clusters >= 2 and int(np.sum(non_noise_mask)) > valid_clusters + 1:
        X_v = X_scaled[non_noise_mask]
        l_v = labels[non_noise_mask]
        try:
            sil = float(silhouette_score(X_v, l_v))
            db = float(davies_bouldin_score(X_v, l_v))
            ch = float(calinski_harabasz_score(X_v, l_v))
        except Exception:
            pass

    counts: dict[str, int] = {}
    for l in labels:
        key = "Noise (-1)" if int(l) == -1 else f"Cluster {int(l)}"
        counts[key] = counts.get(key, 0) + 1

    # 2D PCA projection for scatter inspection
    n_comp = min(2, X_scaled.shape[1], X_scaled.shape[0])
    coords_2d = PCA(n_components=n_comp, random_state=42).fit_transform(X_scaled) if n_comp >= 2 else np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])
    step = max(1, len(coords_2d) // 250)
    scatter = [
        {"x": float(coords_2d[i, 0]), "y": float(coords_2d[i, 1]), "cluster": int(labels[i])}
        for i in range(0, len(coords_2d), step)[:250]
    ]

    metrics = sanitize_for_json(
        {
            "silhouetteScore": sil,
            "daviesBouldinIndex": db,
            "calinskiHarabaszScore": ch,
            "nClusters": valid_clusters,
            "noisePoints": noise_count,
            "clusterSizes": counts,
        }
    )
    charts = sanitize_for_json(
        {
            "clusterScatter2D": scatter,
            "kSweep": k_sweep or [],
        }
    )
    return metrics, charts


def evaluate_anomaly(
    X_scaled: np.ndarray,
    is_anomaly: np.ndarray,
    anomaly_scores: np.ndarray,
    y_true_binary: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute unsupervised score contrast + supervised precision/recall/F1/ROC/PR when labels exist."""
    n = len(X_scaled)
    anom_count = int(np.sum(is_anomaly == 1))
    anom_rate = round(anom_count / max(1, n), 4)

    # Separation contrast between normal & flagged points
    normal_scores = anomaly_scores[is_anomaly == 0]
    flagged_scores = anomaly_scores[is_anomaly == 1]
    contrast = float(abs(np.mean(flagged_scores) - np.mean(normal_scores)) / (np.std(anomaly_scores) + 1e-8)) if len(flagged_scores) > 0 and len(normal_scores) > 0 else 0.0

    metrics: dict[str, Any] = {
        "anomalyCount": anom_count,
        "anomalyRate": anom_rate,
        "scoreContrast": round(contrast, 4),
        "hasGroundTruth": y_true_binary is not None,
    }
    charts: dict[str, Any] = {}

    if y_true_binary is not None and len(np.unique(y_true_binary)) == 2:
        prec = float(precision_score(y_true_binary, is_anomaly, zero_division=0))
        rec = float(recall_score(y_true_binary, is_anomaly, zero_division=0))
        f1 = float(f1_score(y_true_binary, is_anomaly, zero_division=0))
        roc_val = float(roc_auc_score(y_true_binary, anomaly_scores))
        pr_val = float(average_precision_score(y_true_binary, anomaly_scores))
        cm = confusion_matrix(y_true_binary, is_anomaly, labels=[0, 1])

        fpr, tpr, thr = roc_curve(y_true_binary, anomaly_scores)
        step = max(1, len(fpr) // 30)
        roc_pts = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4), "threshold": round(float(thr[i]) if not np.isinf(thr[i]) else 1.0, 4)}
            for i in range(0, len(fpr), step)
        ]

        metrics.update(
            {
                "precision": prec,
                "recall": rec,
                "f1Score": f1,
                "rocAuc": roc_val,
                "prAuc": pr_val,
                "confusionMatrix": {
                    "labels": ["Normal (0)", "Anomaly (1)"],
                    "matrix": cm.tolist(),
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                    "total": int(len(y_true_binary)),
                },
            }
        )
        charts["confusionMatrix"] = metrics["confusionMatrix"]
        charts["rocCurve"] = roc_pts

    # 2D PCA anomaly map
    n_comp = min(2, X_scaled.shape[1], X_scaled.shape[0])
    coords_2d = PCA(n_components=n_comp, random_state=42).fit_transform(X_scaled) if n_comp >= 2 else np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])
    # Always include flagged anomalies first up to 80 + sampled normals
    anom_idx = np.where(is_anomaly == 1)[0][:80]
    norm_idx = np.where(is_anomaly == 0)[0]
    step = max(1, len(norm_idx) // 170)
    chosen_idx = np.concatenate([anom_idx, norm_idx[::step][:170]])
    charts["anomalyScatter2D"] = [
        {"x": float(coords_2d[i, 0]), "y": float(coords_2d[i, 1]), "anomaly": int(is_anomaly[i]), "score": round(float(anomaly_scores[i]), 4)}
        for i in chosen_idx
    ]
    return sanitize_for_json(metrics), sanitize_for_json(charts)


def evaluate_dimensionality_reduction(
    X_scaled: np.ndarray,
    embedding: np.ndarray,
    explained_variance_ratio: list[float] | None = None,
    labels: list[str] | None = None,
    reconstruction_error: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate projection trustworthiness & explained variance."""
    n_neighbors = max(2, min(12, len(X_scaled) // 5))
    try:
        trust = float(trustworthiness(X_scaled, embedding, n_neighbors=n_neighbors))
    except Exception:
        trust = 0.0

    cum_var = float(np.sum(explained_variance_ratio)) if explained_variance_ratio else None
    step = max(1, len(embedding) // 250)
    pts = [
        {
            "x": float(embedding[i, 0]),
            "y": float(embedding[i, 1]) if embedding.shape[1] > 1 else 0.0,
            "label": str(labels[i]) if labels else "Sample",
        }
        for i in range(0, len(embedding), step)[:250]
    ]

    metrics = sanitize_for_json(
        {
            "trustworthiness": trust,
            "explainedVariance": cum_var,
            "explainedVariancePerComponent": explained_variance_ratio,
            "reconstructionError": reconstruction_error,
        }
    )
    charts = sanitize_for_json({"embedding2D": pts})
    return metrics, charts


def extract_primary_score(metrics: dict[str, Any], task_type: str, primary_metric: str) -> tuple[float, bool]:
    """Return (numeric_score, higher_is_better)."""
    lower_is_better = primary_metric in {"rmse", "mae", "mse", "mape", "log_loss", "davies_bouldin"}
    key_map = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balancedAccuracy",
        "f1_weighted": "f1Weighted",
        "f1": "f1Score",
        "roc_auc": "rocAuc",
        "pr_auc": "prAuc",
        "log_loss": "logLoss",
        "r2": "r2",
        "rmse": "rmse",
        "mae": "mae",
        "mse": "mse",
        "mape": "mape",
        "silhouette": "silhouetteScore",
        "calinski_harabasz": "calinskiHarabaszScore",
        "davies_bouldin": "daviesBouldinIndex",
        "trustworthiness": "trustworthiness",
        "explained_variance": "explainedVariance",
        "mean_lift": "meanLift",
        "max_lift": "maxLift",
        "mean_confidence": "meanConfidence",
        "rule_count": "ruleCount",
    }
    if task_type == "anomaly_detection" and primary_metric == "silhouette":
        return float(metrics.get("scoreContrast") or 0.0), True

    mkey = key_map.get(primary_metric, primary_metric)
    val = metrics.get(mkey)
    if val is None:
        fallback_order = (
            ["f1Weighted", "accuracy", "rocAuc"]
            if task_type == "classification"
            else (["r2", "rmse"] if task_type in {"regression", "time_series"} else (["scoreContrast", "f1Score", "prAuc"] if task_type == "anomaly_detection" else (["meanLift", "meanConfidence", "ruleCount"] if task_type == "association_rule_mining" else ["trustworthiness", "explainedVariance", "silhouetteScore"])))
        )
        for fk in fallback_order:
            if metrics.get(fk) is not None:
                val = metrics[fk]
                lower_is_better = fk in {"rmse", "mae", "mse", "logLoss", "daviesBouldinIndex"}
                break
    return (float(val) if val is not None else (-999.0 if not lower_is_better else 999999.0)), (not lower_is_better)


def select_best_model_recommendation(
    trained_results: list[dict[str, Any]],
    task_type: str,
    primary_metric: str,
    dataset_profile: dict[str, Any],
) -> dict[str, Any]:
    """Select best model with multi-criteria tie-breaking, stability audit & limitation warnings."""
    if not trained_results:
        return {"recommendedId": None, "summary": "No models completed training successfully."}

    scored_rows: list[tuple[float, dict[str, Any]]] = []
    higher_better_flag = True

    for res in trained_results:
        score, hib = extract_primary_score(res["metrics"], task_type, primary_metric)
        higher_better_flag = hib
        # Prefer validationScore (or CV mean) adjusted gently for extreme train-test gap when supervised
        val_score = res.get("validationScore")
        rank_base = float(val_score) if val_score is not None else score
        if (
            (task_type in {"regression", "time_series"} and primary_metric in {"rmse", "mae", "mse", "mape"})
            or (task_type == "classification" and primary_metric == "log_loss")
        ) and res.get("validationScore") is not None:
            # Cross-val scoring in sklearn stores negative for error metrics / log_loss; compare positive magnitudes cleanly
            rank_base = abs(float(res["validationScore"]))
        res["_rankScore"] = rank_base
        scored_rows.append((rank_base, res))

    scored_rows.sort(key=lambda item: item[0], reverse=higher_better_flag)
    ordered = [r for _, r in scored_rows]

    winner = ordered[0]
    close_ties: list[dict[str, Any]] = []
    if len(ordered) >= 2:
        w_score = winner["_rankScore"]
        for cand in ordered[1:]:
            c_score = cand["_rankScore"]
            diff = abs(w_score - c_score)
            rel_threshold = 0.015 if abs(w_score) <= 1.5 else abs(w_score) * 0.02
            if diff <= rel_threshold:
                close_ties.append(cand)

        # If tied closely within noise, prefer simpler interpretable or faster model if winner is black-box slow
        if close_ties and not winner.get("interpretable", False):
            prefer = next((c for c in close_ties if c.get("interpretable", False)), None)
            if prefer is not None:
                # Promote equally performing interpretable baseline & record swap
                ordered.remove(prefer)
                ordered.insert(0, prefer)
                winner = prefer

    # Assign final ranks cleanly
    for idx, item in enumerate(ordered):
        item["rank"] = idx + 1
        item.pop("_rankScore", None)

    n_rows = int(dataset_profile.get("rowCount", 0))
    limitations: list[str] = list(winner.get("limitations", []))
    if n_rows < 80:
        limitations.append(f"Small sample size (N={n_rows}) increases holdout variance; treat point estimates cautiously until externally validated.")
    if dataset_profile.get("imbalance", {}).get("isSeverelyImbalanced") and task_type == "classification":
        limitations.append("Dataset has severe class imbalance; verify decision thresholds on prospective prevalence before deployment.")
    if close_ties:
        tie_names = ", ".join(c["algorithmLabel"] for c in close_ties[:3] if c["algorithm"] != winner["algorithm"])
        if tie_names:
            limitations.append(f"Statistically comparable performance observed with: {tie_names}. Multiple candidates perform similarly on this cohort.")

    winner_val = winner.get("validationScore")
    winner_test = winner.get("testScore")
    cv_std = winner.get("cvStd")
    stability_label = "High Stability" if (cv_std is not None and cv_std < 0.04) else ("Moderate Stability" if (cv_std is not None and cv_std < 0.1) else "Evaluated on Single/Small Split")

    runner_up = next((c for c in ordered[1:] if c["algorithm"] != winner["algorithm"]), None)
    tradeoff_summary = None
    if close_ties and runner_up:
        w_ms = winner.get("trainingDurationMs", 0)
        r_ms = runner_up.get("trainingDurationMs", 0)
        speed_note = "faster" if w_ms <= r_ms else f"{w_ms - r_ms} ms slower"
        interp_note = (
            "more transparent and directly interpretable"
            if (winner.get("interpretable") and not runner_up.get("interpretable"))
            else ("slightly more complex" if (not winner.get("interpretable") and runner_up.get("interpretable")) else "similarly expressive")
        )
        tradeoff_summary = (
            f"Close performance detected between {winner['algorithmLabel']} ({primary_metric}={winner_test}) "
            f"and {runner_up['algorithmLabel']} ({primary_metric}={runner_up.get('testScore')}). "
            f"{winner['algorithmLabel']} is {interp_note} and {speed_note} to fit ({w_ms} ms vs {r_ms} ms)."
        )

    reason = (
        f"{winner['algorithmLabel']} achieved the strongest validation profile "
        f"({primary_metric.upper()}: test={winner_test if winner_test is not None else 'N/A'}, "
        f"cv={winner.get('cvMean') if winner.get('cvMean') is not None else 'N/A'}"
        f"{f' ± {cv_std}' if cv_std is not None else ''}) "
        f"in {winner.get('trainingDurationMs', 0)} ms."
    )
    if close_ties:
        reason += " Note: top candidates performed within marginal statistical tolerance, so computational efficiency and interpretability were weighted alongside accuracy."

    return sanitize_for_json(
        {
            "recommendedModelId": winner["id"],
            "recommendedAlgorithm": winner["algorithm"],
            "recommendedLabel": winner["algorithmLabel"],
            "primaryMetric": primary_metric,
            "validationScore": winner_val,
            "testScore": winner_test,
            "cvMean": winner.get("cvMean"),
            "cvStd": cv_std,
            "stabilityLabel": stability_label,
            "trainingDurationMs": winner.get("trainingDurationMs", 0),
            "hyperparameters": winner.get("hyperparameters", {}),
            "advantages": winner.get("advantages", []),
            "limitations": limitations,
            "reason": reason,
            "closeContest": bool(close_ties),
            "closeTies": [c["algorithmLabel"] for c in close_ties[:3]],
            "tradeoffSummary": tradeoff_summary,
            "runnerUp": {
                "algorithm": runner_up["algorithm"],
                "algorithmLabel": runner_up["algorithmLabel"],
                "testScore": runner_up.get("testScore"),
                "validationScore": runner_up.get("validationScore"),
                "cvStd": runner_up.get("cvStd"),
                "interpretable": runner_up.get("interpretable"),
                "trainingDurationMs": runner_up.get("trainingDurationMs", 0),
            } if runner_up else None,
            "disclaimer": "Model superiority is cohort- and metric-specific; no single estimator is universally optimal across external distributions.",
        }
    )
