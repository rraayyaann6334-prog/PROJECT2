"""Explainable AI (SHAP Tree/Linear/Kernel Explainers & Permutation Importance)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.inspection import permutation_importance

from .capabilities import sanitize_for_json, try_import

shap_mod, _, _ = try_import("shap")
lime_mod, _, _ = try_import("lime")


def compute_supervised_explanations(
    pipeline: Any,
    X_train: Any,
    X_test: Any,
    y_test: Any,
    task_type: str,
    algo_id: str,
    feature_names_raw: list[str],
    class_labels: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute leak-free permutation importance on test split + SHAP global & local attributions."""
    # 1. Permutation Importance on untouched test set (measured at original input columns)
    perm_importance_list: list[dict[str, Any]] = []
    if len(X_test) >= 8:
        try:
            scoring = "f1_weighted" if task_type == "classification" else "r2"
            X_perm = X_test
            y_perm = y_test
            repeats_perm = 5
            if len(X_test) > 800:
                step_p = max(1, len(X_test) // 750)
                X_perm = X_test.iloc[::step_p].copy() if hasattr(X_test, "iloc") else X_test[::step_p]
                y_perm = y_test[::step_p]
                repeats_perm = 3
            r = permutation_importance(
                pipeline,
                X_perm,
                y_perm,
                n_repeats=repeats_perm,
                random_state=42,
                scoring=scoring,
                n_jobs=1,
            )
            means = np.maximum(0.0, r.importances_mean)
            total = float(np.sum(means))
            for idx, fname in enumerate(feature_names_raw):
                norm_imp = float(means[idx] / total) if total > 1e-12 else 0.0
                perm_importance_list.append(
                    {
                        "feature": fname,
                        "importance": round(norm_imp, 4),
                        "rawMean": round(float(r.importances_mean[idx]), 5),
                        "rawStd": round(float(r.importances_std[idx]), 5),
                    }
                )
            perm_importance_list.sort(key=lambda x: x["importance"], reverse=True)
        except Exception:
            pass

    # 2. Extract transformed matrix for SHAP inside the pipeline steps cleanly
    explainability: dict[str, Any] = {
        "supported": False,
        "method": "Permutation Importance Only",
        "globalShap": [],
        "beeswarmSample": [],
        "individualExplanations": [],
        "permutationImportance": perm_importance_list[:20],
        "narrative": "",
    }

    if shap_mod is None or len(X_test) < 3:
        top_feats = ", ".join(p["feature"] for p in perm_importance_list[:3]) if perm_importance_list else "input predictors"
        explainability["narrative"] = (
            f"Global feature sensitivity ranked via Permutation Importance on untouched holdout data highlights {top_feats} as primary drivers."
        )
        return perm_importance_list[:20], sanitize_for_json(explainability)

    try:
        preprocessor = pipeline.named_steps.get("preprocessor")
        variance = pipeline.named_steps.get("variance")
        selector = pipeline.named_steps.get("selector")
        model = pipeline.named_steps.get("model")

        X_tr_t = preprocessor.transform(X_train) if preprocessor is not None else np.asarray(X_train)
        X_te_t = preprocessor.transform(X_test) if preprocessor is not None else np.asarray(X_test)
        try:
            feat_names = (
                list(preprocessor.get_feature_names_out())
                if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out")
                else list(feature_names_raw)
            )
        except Exception:
            feat_names = list(feature_names_raw)

        if variance is not None:
            mask = variance.get_support()
            X_tr_t = X_tr_t[:, mask]
            X_te_t = X_te_t[:, mask]
            feat_names = [f for f, keep in zip(feat_names, mask) if keep]

        if selector is not None:
            mask = selector.get_support()
            X_tr_t = X_tr_t[:, mask]
            X_te_t = X_te_t[:, mask]
            feat_names = [f for f, keep in zip(feat_names, mask) if keep]

        X_bg = X_tr_t[: min(45, len(X_tr_t))]
        X_explain = X_te_t[: min(50, len(X_te_t))]

        shap_values_2d: np.ndarray | None = None
        base_value: float = 0.0
        method_used = "Permutation Importance"

        # Tree-based models -> TreeExplainer
        tree_algos = {
            "decision_tree_classifier", "random_forest_classifier", "extra_trees_classifier",
            "hist_gradient_boosting_classifier", "gradient_boosting_classifier",
            "xgboost_classifier", "lightgbm_classifier", "catboost_classifier",
            "decision_tree_regressor", "random_forest_regressor", "extra_trees_regressor",
            "hist_gradient_boosting_regressor", "gradient_boosting_regressor",
            "xgboost_regressor", "lightgbm_regressor", "catboost_regressor",
        }
        linear_algos = {
            "logistic_regression", "sgd_classifier",
            "linear_regression", "ridge_regression", "lasso_regression", "elastic_net", "sgd_regressor", "linear_svr",
        }

        if algo_id in tree_algos:
            try:
                explainer = shap_mod.TreeExplainer(model)
                sv = explainer.shap_values(X_explain)
                ev = explainer.expected_value
                method_used = "TreeSHAP"
            except Exception:
                explainer = None
                sv = None
                ev = 0.0
        elif algo_id in linear_algos:
            try:
                explainer = shap_mod.LinearExplainer(model, X_bg)
                sv = explainer.shap_values(X_explain)
                ev = explainer.expected_value
                method_used = "LinearSHAP"
            except Exception:
                sv = None
                ev = 0.0
        else:
            # KernelExplainer fallback on compact background sample for SVM/KNN/AdaBoost/PyTorch MLP
            try:
                fn = model.predict_proba if (task_type == "classification" and hasattr(model, "predict_proba")) else model.predict
                bg_small = shap_mod.kmeans(X_bg, min(10, len(X_bg))) if len(X_bg) > 10 else X_bg
                explainer = shap_mod.KernelExplainer(fn, bg_small)
                sv = explainer.shap_values(X_explain[: min(16, len(X_explain))], nsamples=60)
                ev = explainer.expected_value
                X_explain = X_explain[: min(16, len(X_explain))]
                method_used = "KernelSHAP"
            except Exception:
                sv = None
                ev = 0.0

        if sv is not None:
            # Normalize various SHAP return shapes: list per class OR 3D array (N, F, C) OR 2D (N, F)
            if isinstance(sv, list):
                cls_idx = 1 if len(sv) > 1 else 0
                shap_values_2d = np.asarray(sv[cls_idx], dtype=float)
                if isinstance(ev, (list, np.ndarray)) and len(ev) > cls_idx:
                    base_value = float(np.asarray(ev[cls_idx]).item())
                else:
                    base_value = float(np.asarray(ev).ravel()[0]) if np.size(ev) > 0 else 0.0
            else:
                arr = np.asarray(sv, dtype=float)
                if arr.ndim == 3:
                    cls_idx = 1 if arr.shape[2] > 1 else 0
                    shap_values_2d = arr[:, :, cls_idx]
                    if isinstance(ev, (list, np.ndarray)) and np.size(ev) > cls_idx:
                        base_value = float(np.asarray(ev).ravel()[cls_idx])
                elif arr.ndim == 2:
                    shap_values_2d = arr
                    if np.size(ev) > 0:
                        base_value = float(np.asarray(ev).ravel()[0])

        if shap_values_2d is not None and shap_values_2d.shape[1] == len(feat_names):
            mean_abs = np.mean(np.abs(shap_values_2d), axis=0)
            total_shap = float(np.sum(mean_abs))
            global_shap = []
            for idx, fname in enumerate(feat_names):
                global_shap.append(
                    {
                        "feature": fname,
                        "meanAbsShap": round(float(mean_abs[idx]), 5),
                        "normalizedImportance": round(float(mean_abs[idx] / total_shap) if total_shap > 1e-12 else 0.0, 4),
                    }
                )
            global_shap.sort(key=lambda x: x["meanAbsShap"], reverse=True)

            # Top 6 features beeswarm/contribution sample
            top_indices = [feat_names.index(g["feature"]) for g in global_shap[:6]]
            beeswarm = []
            for fidx in top_indices:
                vals_f = X_explain[:, fidx]
                fmin, fmax = float(np.min(vals_f)), float(np.max(vals_f))
                span = (fmax - fmin) if (fmax - fmin) > 1e-9 else 1.0
                for ridx in range(min(30, len(X_explain))):
                    beeswarm.append(
                        {
                            "feature": feat_names[fidx],
                            "shapValue": round(float(shap_values_2d[ridx, fidx]), 5),
                            "featureValue": round(float(vals_f[ridx]), 4),
                            "normalizedValue": round(float((vals_f[ridx] - fmin) / span), 3),
                        }
                    )

            # 3 Individual local predictions (highest abs prediction shift, lowest, median)
            row_sums = np.sum(shap_values_2d, axis=1)
            order = np.argsort(row_sums)
            sample_indices = sorted(list({int(order[0]), int(order[len(order) // 2]), int(order[-1])}))
            local_exps = []
            for sidx in sample_indices:
                contribs = []
                for fidx in range(len(feat_names)):
                    contribs.append(
                        {
                            "feature": feat_names[fidx],
                            "value": round(float(X_explain[sidx, fidx]), 4),
                            "shapContribution": round(float(shap_values_2d[sidx, fidx]), 5),
                            "direction": "positive" if shap_values_2d[sidx, fidx] >= 0 else "negative",
                        }
                    )
                contribs.sort(key=lambda c: abs(c["shapContribution"]), reverse=True)
                pred_val = model.predict(X_explain[sidx : sidx + 1])[0]
                pred_label = (
                    str(class_labels[int(pred_val)])
                    if (task_type == "classification" and class_labels and int(pred_val) < len(class_labels))
                    else round(float(pred_val), 4)
                )
                top_pos = next((c for c in contribs if c["shapContribution"] > 0), None)
                top_neg = next((c for c in contribs if c["shapContribution"] < 0), None)
                plain_text = f"Predicted {pred_label} (SHAP baseline={round(base_value, 3)}, net feature shift={round(float(row_sums[sidx]), 3)})."
                if top_pos:
                    plain_text += f" Driven upward primarily by '{top_pos['feature']}' ({top_pos['value']})."
                if top_neg:
                    plain_text += f" Offset downward by '{top_neg['feature']}' ({top_neg['value']})."

                local_exps.append(
                    {
                        "sampleIndex": int(sidx),
                        "predictedOutput": pred_label,
                        "baseValue": round(base_value, 4),
                        "netShapSum": round(float(row_sums[sidx]), 4),
                        "topContributions": contribs[:8],
                        "explanation": plain_text,
                    }
                )

            top_names = ", ".join(g["feature"] for g in global_shap[:3])
            narrative = (
                f"Computed via {method_used}: predictions rely most heavily on {top_names}. "
                f"Together, top-3 features account for {round(sum(g['normalizedImportance'] for g in global_shap[:3]) * 100, 1)}% of total attributed model sensitivity."
            )

            # Fallback importance list if permutation failed
            if not perm_importance_list:
                perm_importance_list = [
                    {
                        "feature": g["feature"],
                        "importance": g["normalizedImportance"],
                        "rawMean": g["meanAbsShap"],
                        "rawStd": 0.0,
                    }
                    for g in global_shap[:20]
                ]

            explainability = {
                "supported": True,
                "method": method_used,
                "baseValue": round(base_value, 4),
                "globalShap": global_shap[:20],
                "beeswarmSample": beeswarm,
                "individualExplanations": local_exps,
                "permutationImportance": perm_importance_list[:20],
                "narrative": narrative,
            }
            return perm_importance_list[:20], sanitize_for_json(explainability)
    except Exception:
        pass

    return perm_importance_list[:20], sanitize_for_json(explainability)
