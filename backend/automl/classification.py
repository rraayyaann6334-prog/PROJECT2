"""Classification pipeline trainer covering 12 algorithms + Optuna + CV + Explainability."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .capabilities import sanitize_for_json, try_import
from .deep_learning import TorchMLPClassifier
from .explainability import compute_supervised_explanations
from .hyperparameter_tuning import map_cv_scoring, run_flaml_search, tune_estimator_with_optuna
from .model_evaluation import compute_learning_curve_points, evaluate_classification, extract_primary_score
from .preprocessing import wrap_model_pipeline

xgb_mod, _, _ = try_import("xgboost")
lgb_mod, _, _ = try_import("lightgbm")
cat_mod, _, _ = try_import("catboost")


def build_classifier_estimator(
    algo_id: str,
    params: dict[str, Any],
    n_classes: int,
    scale_pos_weight: float = 1.0,
) -> tuple[Any, bool]:
    """Instantiate classification estimator + flag indicating whether scaling is needed."""
    if algo_id == "logistic_regression":
        return LogisticRegression(
            C=float(params.get("C", 1.0)),
            max_iter=int(params.get("max_iter", 1000)),
            class_weight="balanced",
            random_state=42,
        ), True
    if algo_id == "decision_tree_classifier":
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", 8),
            min_samples_split=int(params.get("min_samples_split", 4)),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            class_weight="balanced",
            random_state=42,
        ), False
    if algo_id == "random_forest_classifier":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=params.get("max_depth", 12),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ), False
    if algo_id == "svm_classifier":
        return SVC(
            C=float(params.get("C", 1.0)),
            kernel=str(params.get("kernel", "rbf")),
            probability=True,
            class_weight="balanced",
            random_state=42,
        ), True
    if algo_id == "knn_classifier":
        return KNeighborsClassifier(
            n_neighbors=int(params.get("n_neighbors", 5)),
            weights=str(params.get("weights", "distance")),
        ), True
    if algo_id == "naive_bayes":
        return GaussianNB(), True
    if algo_id == "gradient_boosting_classifier":
        return GradientBoostingClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            max_depth=int(params.get("max_depth", 3)),
            random_state=42,
        ), False
    if algo_id == "adaboost_classifier":
        return AdaBoostClassifier(
            n_estimators=int(params.get("n_estimators", 80)),
            learning_rate=float(params.get("learning_rate", 0.5)),
            random_state=42,
        ), False
    if algo_id == "xgboost_classifier" and xgb_mod is not None:
        return xgb_mod.XGBClassifier(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params.get("max_depth", 5)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            subsample=float(params.get("subsample", 0.85)),
            scale_pos_weight=scale_pos_weight if n_classes == 2 else 1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        ), False
    if algo_id == "lightgbm_classifier" and lgb_mod is not None:
        return lgb_mod.LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params.get("max_depth", -1)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            num_leaves=int(params.get("num_leaves", 31)),
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        ), False
    if algo_id == "catboost_classifier" and cat_mod is not None:
        return cat_mod.CatBoostClassifier(
            iterations=int(params.get("iterations", 140)),
            depth=int(params.get("depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            auto_class_weights="Balanced",
            random_seed=42,
            train_dir="/tmp/catboost_info",
            verbose=False,
        ), False
    if algo_id == "mlp_classifier":
        return TorchMLPClassifier(hidden_dim=64, epochs=55, random_state=42), True

    raise ValueError(f"Unsupported or unavailable classifier algorithm: {algo_id}")


ALGO_PROS_CONS: dict[str, tuple[list[str], list[str]]] = {
    "logistic_regression": (["Calibrated probabilities & transparent log-odds weights", "Fast convergence & L2 resistance to noise"], ["Assumes linear log-odds boundary unless features engineered"]),
    "decision_tree_classifier": (["Exact interpretable decision rules", "Handles non-linear thresholds automatically"], ["Single trees can suffer higher split variance than ensembles"]),
    "random_forest_classifier": (["Strong out-of-the-box variance reduction", "Insensitive to monotonic feature scaling"], ["Less calibrated probabilities than logistic/ Platt-scaled models"]),
    "svm_classifier": (["Effective margin maximization in high-dimensional spaces", "RBF kernel captures smooth curved boundaries"], ["Slow O(N^2) training on very large datasets; slower probability calibration"]),
    "knn_classifier": (["Zero parametric assumptions on boundary shape", "Simple local neighborhood interpretation"], ["Degrades under irrelevant noisy features and large N latency"]),
    "naive_bayes": (["Extremely fast baseline fit & small-sample tolerance", "Low memory footprint"], ["Conditional independence assumption broken by correlated predictors"]),
    "gradient_boosting_classifier": (["High predictive accuracy via sequential residual correction", "Captures subtle non-linear interactions"], ["Sequential training slower than LightGBM; sensitive to noisy outliers"]),
    "adaboost_classifier": (["Focuses adaptively on hard-to-classify examples", "Simple weak learner combination"], ["Sensitive to label noise and extreme class imbalance"]),
    "xgboost_classifier": (["State-of-the-art L1/L2 regularized tree boosting", "Native missing value split routing & TreeSHAP speed"], ["Requires careful tuning of depth & learning rate on tiny datasets"]),
    "lightgbm_classifier": (["Fast histogram splitting & strong large-N efficiency", "Handles categorical & imbalanced targets reliably"], ["Leaf-wise growth can overfit when N < 80 without min_child_samples constraint"]),
    "catboost_classifier": (["Ordered boosting reduces target/prediction shift leakage", "Strong default hyperparameters & mixed feature accuracy"], ["Slightly larger serialized binary size"]),
    "mlp_classifier": (["Learns deep hierarchical representation boundaries", "Smooth non-linear feature compositions via PyTorch"], ["Requires standardized inputs & lacks simple coefficient interpretability"]),
}


def train_classification_suite(
    X: pd.DataFrame,
    y_raw: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithms: list[dict[str, Any]],
    primary_metric: str = "f1_weighted",
    preprocessing_cfg: dict[str, Any] | None = None,
    group_series: pd.Series | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train selected classification models with strict leakage-free holdout + CV."""
    cfg = preprocessing_cfg or {}
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw.astype(str))
    class_labels = [str(c) for c in le.classes_]
    n_classes = len(class_labels)

    # Check minimum class counts for stratification
    class_counts = np.bincount(y_encoded)
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
    is_imbalanced = (np.max(class_counts) / max(1, min_class_count)) >= 3.0 if n_classes >= 2 else False
    scale_pos_w = float(class_counts[0] / max(1, class_counts[1])) if n_classes == 2 else 1.0

    # Holdout train/test split (group-aware if group column exists, otherwise stratified)
    test_size = float(cfg.get("testSize", 0.2))
    groups_train = None
    if group_series is not None and group_series.nunique() >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        tr_idx, te_idx = next(gss.split(X, y_encoded, groups=group_series))
        X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
        y_train, y_test = y_encoded[tr_idx], y_encoded[te_idx]
        groups_train = group_series.iloc[tr_idx]
        split_strategy = f"GroupShuffleSplit ({int((1 - test_size)*100)}/{int(test_size*100)} group-isolated)"
    elif min_class_count >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        split_strategy = f"Stratified Train/Test Holdout ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size, random_state=42)
        split_strategy = f"Random Train/Test Holdout ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"

    # Choose appropriate CV strategy inside training partition
    train_counts = np.bincount(y_train, minlength=n_classes)
    min_tr = int(np.min(train_counts))
    k_folds = int(cfg.get("kFolds", 5))
    n_splits = max(2, min(k_folds, min_tr)) if min_tr >= 2 else 2

    if groups_train is not None and groups_train.nunique() >= n_splits:
        cv = GroupKFold(n_splits=n_splits)
        cv_label = f"{n_splits}-Fold GroupKFold"
    elif len(X_train) < 75 and min_tr >= n_splits:
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=2, random_state=42)
        cv_label = f"Repeated {n_splits}-Fold Stratified CV (2 repeats)"
    elif min_tr >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_label = f"{n_splits}-Fold Stratified CV"
    else:
        cv = n_splits
        cv_label = f"{n_splits}-Fold CV"

    use_robust = cfg.get("scalerStrategy") == "robust"
    clip_outliers = bool(cfg.get("outlierClipping", False))
    min_fold_minority = min_tr // max(2, n_splits)
    use_smote = bool(cfg.get("enableSmote", is_imbalanced)) and (min_fold_minority >= 3) and (n_classes == 2)
    smote_k = max(1, min(3, min_fold_minority - 1))
    enable_fs = bool(cfg.get("featureSelection", False))
    n_trials = int(cfg.get("optunaTrials", 6))
    timeout_per_model = int(cfg.get("maxTimePerModelSec", 20))

    scoring = map_cv_scoring("classification", primary_metric, n_classes == 2)
    results: list[dict[str, Any]] = []

    total_algos = max(1, len(algorithms))
    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(
                45 + int((idx / total_algos) * 40),
                f"Tuning & validating {algo['name']} ({idx + 1}/{total_algos})",
            )
        t_start = time.time()
        try:
            def _builder(p: dict[str, Any]) -> tuple[Any, bool]:
                return build_classifier_estimator(aid, p, n_classes, scale_pos_w)

            best_params, tuning_info = tune_estimator_with_optuna(
                algo_id=aid,
                build_estimator_fn=_builder,
                X_train=X_train,
                y_train=y_train,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                task_type="classification",
                cv_splitter=cv,
                primary_metric=primary_metric,
                is_binary=(n_classes == 2),
                use_robust_scaler=use_robust,
                clip_outliers=clip_outliers,
                use_smote=use_smote,
                enable_feature_selection=enable_fs,
                groups=groups_train,
                n_trials=n_trials,
                timeout_sec=timeout_per_model,
            )

            estimator, needs_scaling = _builder(best_params)
            pipe = wrap_model_pipeline(
                estimator=estimator,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                task_type="classification",
                scale_numeric=needs_scaling,
                use_robust_scaler=use_robust,
                clip_outliers=clip_outliers,
                use_smote=use_smote,
                smote_k_neighbors=smote_k,
                enable_feature_selection=enable_fs,
                max_selected_features=min(20, max(5, len(numeric_features) + len(categorical_features))),
            )

            cv_scores = cross_val_score(
                pipe,
                X_train,
                y_train,
                cv=cv,
                groups=groups_train,
                scoring=scoring,
                error_score=np.nan,
            )
            valid_cv = cv_scores[~np.isnan(cv_scores)]
            cv_mean = float(np.mean(valid_cv)) if len(valid_cv) > 0 else None
            cv_std = float(np.std(valid_cv)) if len(valid_cv) > 0 else None

            # Fit final model ONLY on X_train, then evaluate on untouched X_test
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

            metrics, charts = evaluate_classification(y_test, y_pred, y_prob, class_labels)
            test_primary, _ = extract_primary_score(metrics, "classification", primary_metric)
            metrics["crossValidation"] = {
                "strategy": cv_label,
                "kFolds": n_splits,
                "metricName": primary_metric,
                "meanMetric": round(cv_mean, 4) if cv_mean is not None else None,
                "stdMetric": round(cv_std, 4) if cv_std is not None else None,
                "foldScores": [round(float(s), 4) for s in valid_cv],
            }

            lc_pts = (
                compute_learning_curve_points(pipe, X_train, y_train, cv, scoring)
                if (idx < 3 and not use_smote)
                else []
            )
            charts["learningCurve"] = lc_pts

            feat_imp, explain = compute_supervised_explanations(
                pipeline=pipe,
                X_train=X_train,
                X_test=X_test,
                y_test=y_test,
                task_type="classification",
                algo_id=aid,
                feature_names_raw=list(X.columns),
                class_labels=class_labels,
            )

            pros, cons = ALGO_PROS_CONS.get(aid, (["Trained inside leak-free CV pipeline"], []))
            duration_ms = int((time.time() - t_start) * 1000)

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo["family"],
                    "interpretable": bool(algo.get("interpretable", False)),
                    "primaryMetric": primary_metric,
                    "validationScore": round(cv_mean, 4) if cv_mean is not None else round(test_primary, 4),
                    "testScore": round(test_primary, 4),
                    "cvMean": round(cv_mean, 4) if cv_mean is not None else None,
                    "cvStd": round(cv_std, 4) if cv_std is not None else None,
                    "cvScores": [round(float(s), 4) for s in valid_cv],
                    "metrics": metrics,
                    "charts": charts,
                    "featureImportance": feat_imp,
                    "explainability": explain,
                    "hyperparameters": {**best_params, **tuning_info},
                    "trainingDurationMs": duration_ms,
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": pipe,
                    "_labelEncoder": le,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML Classification Warning] {aid} skipped due to error: {exc}")

    # Optional FLAML AutoML benchmark reference if clean preprocessed arrays fit
    flaml_ref = None
    if len(results) > 0:
        try:
            pre_ref = results[0]["_pipeline"].named_steps["preprocessor"]
            flaml_ref = run_flaml_search(
                pre_ref.transform(X_train),
                y_train,
                task_type="classification",
                metric=primary_metric,
                time_budget_sec=int(cfg.get("flamlBudgetSec", 5)),
            )
        except Exception:
            flaml_ref = None

    meta = sanitize_for_json(
        {
            "splitStrategy": split_strategy,
            "cvStrategy": cv_label,
            "trainSize": len(X_train),
            "testSize": len(X_test),
            "classLabels": class_labels,
            "smoteApplied": use_smote,
            "flamlBenchmark": flaml_ref,
        }
    )
    return results, meta
