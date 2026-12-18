"""Classification pipeline trainer covering Linear, Tree, Ensemble, Boosting, Distance, SVM, Probabilistic & Deep Learning estimators + CV + Optuna + XAI."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier

from .algorithm_catalog import get_algorithm_by_id
from .capabilities import sanitize_for_json, try_import
from .deep_learning import (
    TorchCNN1DClassifier,
    TorchMLPClassifier,
    TorchSequenceClassifier,
    TorchTabularTransformerClassifier,
)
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
    """Instantiate classification estimator + flag indicating whether standardization is needed."""
    if algo_id == "logistic_regression":
        return LogisticRegression(C=float(params.get("C", 1.0)), max_iter=int(params.get("max_iter", 1000)), class_weight="balanced", random_state=42), True
    if algo_id == "sgd_classifier":
        loss = str(params.get("loss", "log_loss"))
        if loss not in {"log_loss", "modified_huber"}:
            loss = "log_loss"
        return SGDClassifier(loss=loss, alpha=float(params.get("alpha", 1e-4)), max_iter=1500, class_weight="balanced", random_state=42), True
    if algo_id == "decision_tree_classifier":
        return DecisionTreeClassifier(max_depth=int(params.get("max_depth", 8)), min_samples_split=int(params.get("min_samples_split", 4)), min_samples_leaf=int(params.get("min_samples_leaf", 2)), class_weight="balanced", random_state=42), False
    if algo_id == "random_forest_classifier":
        return RandomForestClassifier(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", 12)), min_samples_leaf=int(params.get("min_samples_leaf", 1)), class_weight="balanced", random_state=42, n_jobs=1), False
    if algo_id == "extra_trees_classifier":
        return ExtraTreesClassifier(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", 14)), class_weight="balanced", random_state=42, n_jobs=1), False
    if algo_id == "hist_gradient_boosting_classifier":
        return HistGradientBoostingClassifier(max_iter=int(params.get("max_iter", 120)), learning_rate=float(params.get("learning_rate", 0.08)), class_weight="balanced", random_state=42), False
    if algo_id == "bagging_classifier":
        return BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42), n_estimators=int(params.get("n_estimators", 40)), random_state=42, n_jobs=1), False
    if algo_id == "voting_classifier":
        voting_mode = str(params.get("voting", "soft"))
        if voting_mode not in {"soft", "hard"}:
            voting_mode = "soft"
        return VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=80, class_weight="balanced", random_state=42, n_jobs=1)),
                ("et", ExtraTreesClassifier(n_estimators=80, class_weight="balanced", random_state=42, n_jobs=1)),
            ],
            voting=voting_mode,
        ), True
    if algo_id == "stacking_classifier":
        inner_cv = max(2, min(int(params.get("cv", 3)), int(params.get("_min_class_count", 3))))
        return StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=70, class_weight="balanced", random_state=42, n_jobs=1)),
                ("et", ExtraTreesClassifier(n_estimators=70, class_weight="balanced", random_state=42, n_jobs=1)),
                ("gb", GradientBoostingClassifier(n_estimators=60, random_state=42)),
            ],
            final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            cv=inner_cv,
            n_jobs=1,
        ), True
    if algo_id == "adaboost_classifier":
        return AdaBoostClassifier(n_estimators=int(params.get("n_estimators", 80)), learning_rate=float(params.get("learning_rate", 0.5)), random_state=42), False
    if algo_id == "gradient_boosting_classifier":
        return GradientBoostingClassifier(n_estimators=int(params.get("n_estimators", 100)), learning_rate=float(params.get("learning_rate", 0.1)), max_depth=int(params.get("max_depth", 3)), random_state=42), False
    if algo_id == "xgboost_classifier" and xgb_mod is not None:
        return xgb_mod.XGBClassifier(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", 5)), learning_rate=float(params.get("learning_rate", 0.08)), subsample=float(params.get("subsample", 0.85)), scale_pos_weight=scale_pos_weight if n_classes == 2 else 1.0, eval_metric="logloss", random_state=42, n_jobs=1), False
    if algo_id == "lightgbm_classifier" and lgb_mod is not None:
        return lgb_mod.LGBMClassifier(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", -1)), learning_rate=float(params.get("learning_rate", 0.08)), num_leaves=int(params.get("num_leaves", 31)), class_weight="balanced", random_state=42, n_jobs=1, verbose=-1), False
    if algo_id == "catboost_classifier" and cat_mod is not None:
        return cat_mod.CatBoostClassifier(iterations=int(params.get("iterations", 140)), depth=int(params.get("depth", 6)), learning_rate=float(params.get("learning_rate", 0.08)), auto_class_weights="Balanced", random_seed=42, train_dir="/tmp/catboost_info", verbose=False), False
    if algo_id == "knn_classifier":
        return KNeighborsClassifier(n_neighbors=int(params.get("n_neighbors", 5)), weights=str(params.get("weights", "distance"))), True
    if algo_id == "radius_neighbors_classifier":
        return RadiusNeighborsClassifier(radius=float(params.get("radius", 3.5)), outlier_label="most_frequent", weights="distance"), True
    if algo_id == "svm_classifier":
        return SVC(C=float(params.get("C", 1.0)), kernel=str(params.get("kernel", "rbf")), probability=True, class_weight="balanced", random_state=42), True
    if algo_id == "linear_svc":
        cal_cv = max(2, min(3, int(params.get("_min_class_count", 3))))
        return CalibratedClassifierCV(LinearSVC(C=float(params.get("C", 1.0)), class_weight="balanced", dual="auto", max_iter=3000, random_state=42), cv=cal_cv), True
    if algo_id == "nu_svc":
        return NuSVC(nu=min(0.45, float(params.get("nu", 0.25))), probability=True, class_weight="balanced", random_state=42), True
    if algo_id == "naive_bayes":
        return GaussianNB(var_smoothing=float(params.get("var_smoothing", 1e-9))), True
    if algo_id == "multinomial_nb":
        return SkPipeline([("mm", MinMaxScaler()), ("nb", MultinomialNB(alpha=float(params.get("alpha", 1.0))))]), False
    if algo_id == "bernoulli_nb":
        return BernoulliNB(alpha=float(params.get("alpha", 1.0)), binarize=0.0), True
    if algo_id == "complement_nb":
        return SkPipeline([("mm", MinMaxScaler()), ("nb", ComplementNB(alpha=float(params.get("alpha", 1.0))))]), False
    if algo_id == "gaussian_process_classifier":
        return GaussianProcessClassifier(max_iter_predict=int(params.get("max_iter_predict", 100)), random_state=42), True
    if algo_id == "mlp_classifier":
        return TorchMLPClassifier(hidden_dim=int(params.get("hidden_dim", 64)), epochs=int(params.get("epochs", 60)), random_state=42), True
    if algo_id == "cnn_classifier":
        return TorchCNN1DClassifier(epochs=int(params.get("epochs", 45)), random_state=42), True
    if algo_id == "rnn_classifier":
        return TorchSequenceClassifier(rnn_type="rnn", hidden_dim=int(params.get("hidden_dim", 48)), epochs=int(params.get("epochs", 45)), random_state=42), True
    if algo_id == "lstm_classifier":
        return TorchSequenceClassifier(rnn_type="lstm", hidden_dim=int(params.get("hidden_dim", 48)), epochs=int(params.get("epochs", 50)), random_state=42), True
    if algo_id == "gru_classifier":
        return TorchSequenceClassifier(rnn_type="gru", hidden_dim=int(params.get("hidden_dim", 48)), epochs=int(params.get("epochs", 45)), random_state=42), True
    if algo_id == "transformer_classifier":
        return TorchTabularTransformerClassifier(d_model=int(params.get("d_model", 32)), epochs=int(params.get("epochs", 45)), random_state=42), True

    raise ValueError(f"Unsupported or unavailable classifier algorithm: {algo_id}")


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

    class_counts = np.bincount(y_encoded)
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
    is_imbalanced = (np.max(class_counts) / max(1, min_class_count)) >= 3.0 if n_classes >= 2 else False
    scale_pos_w = float(class_counts[0] / max(1, class_counts[1])) if n_classes == 2 else 1.0

    val_strategy = str(cfg.get("validationStrategy", "auto"))
    test_size = float(cfg.get("testSize", 0.2))
    groups_train = None
    if val_strategy == "time_series":
        split_idx = max(8, int(len(X) * (1 - test_size)))
        X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
        y_train, y_test = y_encoded[:split_idx], y_encoded[split_idx:]
        split_strategy = f"Chronological Order Holdout ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"
    elif (val_strategy == "group" or group_series is not None) and group_series is not None and group_series.nunique() >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        tr_idx, te_idx = next(gss.split(X, y_encoded, groups=group_series))
        X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
        y_train, y_test = y_encoded[tr_idx], y_encoded[te_idx]
        groups_train = group_series.iloc[tr_idx]
        split_strategy = f"GroupShuffleSplit ({int((1 - test_size)*100)}/{int(test_size*100)} group-isolated)"
    elif min_class_count >= 2:
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded)
        split_strategy = f"Stratified Train/Test Holdout ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size, random_state=42)
        split_strategy = f"Random Train/Test Holdout ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"

    train_counts = np.bincount(y_train, minlength=n_classes)
    min_tr = int(np.min(train_counts))
    k_folds = int(cfg.get("kFolds", 5))
    if len(X_train) >= 6000 and val_strategy == "auto":
        k_folds = min(k_folds, 3)
    n_splits = max(2, min(k_folds, min_tr)) if min_tr >= 2 else 2

    if val_strategy == "time_series":
        cv = TimeSeriesSplit(n_splits=max(2, min(n_splits, len(X_train) // 5)))
        cv_label = f"{n_splits}-Split TimeSeriesSplit"
    elif (val_strategy == "group" or groups_train is not None) and groups_train is not None and groups_train.nunique() >= n_splits:
        cv = GroupKFold(n_splits=n_splits)
        cv_label = f"{n_splits}-Fold GroupKFold"
    elif val_strategy == "kfold":
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_label = f"{n_splits}-Fold Standard KFold"
    elif len(X_train) < 75 and min_tr >= n_splits:
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=2, random_state=42)
        cv_label = f"Repeated {n_splits}-Fold Stratified CV (2 repeats)"
    elif min_tr >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_label = f"{n_splits}-Fold Stratified CV"
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_label = f"{n_splits}-Fold KFold"

    use_robust = cfg.get("scalerStrategy") == "robust"
    clip_outliers = bool(cfg.get("outlierClipping", False))
    min_fold_minority = min_tr // max(2, n_splits)
    # On large imbalanced datasets (>= 6k train rows), native balanced class weighting outperforms slow kNN-SMOTE
    use_smote = bool(cfg.get("enableSmote", is_imbalanced and len(X_train) < 6000)) and (min_fold_minority >= 3) and (n_classes == 2)
    smote_k = max(1, min(3, min_fold_minority - 1))
    enable_fs = bool(cfg.get("featureSelection", False))
    n_trials = int(cfg.get("optunaTrials", 6))
    timeout_per_model = int(cfg.get("maxTimePerModelSec", 20))
    manual_map: dict[str, dict[str, Any]] = cfg.get("manualHyperparameters") or {}

    scoring = map_cv_scoring("classification", primary_metric, n_classes == 2)
    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    min_fold_minority = max(2, min_tr // max(2, n_splits))
    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Tuning & validating {algo['name']} ({idx + 1}/{total_algos})")
        t_start = time.time()
        try:
            def _builder(p: dict[str, Any]) -> tuple[Any, bool]:
                p_with_meta = {**p, "_min_class_count": min_fold_minority}
                return build_classifier_estimator(aid, p_with_meta, n_classes, scale_pos_w)

            manual_p = manual_map.get(aid)
            if isinstance(manual_p, dict) and len(manual_p) > 0:
                best_params = dict(manual_p)
                tuning_info = {"tuningEngine": "Manual Override", "trialsRun": 1}
            else:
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

            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, groups=groups_train, scoring=scoring, error_score=np.nan)
            valid_cv = cv_scores[~np.isnan(cv_scores)]
            raw_cv_mean = float(np.mean(valid_cv)) if len(valid_cv) > 0 else None
            # Sklearn returns neg_log_loss as negative values; expose positive log_loss consistently
            cv_mean = abs(raw_cv_mean) if (raw_cv_mean is not None and primary_metric == "log_loss") else raw_cv_mean
            cv_std = float(np.std(valid_cv)) if len(valid_cv) > 0 else None
            display_cv_scores = [round(abs(float(s)) if primary_metric == "log_loss" else float(s), 4) for s in valid_cv]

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

            if idx < 2 and not use_smote and val_strategy != "time_series":
                if len(X_train) > 3500:
                    step_lc = max(1, len(X_train) // 3000)
                    lc_pts = compute_learning_curve_points(pipe, X_train.iloc[::step_lc], y_train[::step_lc], StratifiedKFold(n_splits=3, shuffle=True, random_state=42), scoring)
                else:
                    lc_pts = compute_learning_curve_points(pipe, X_train, y_train, cv, scoring)
            else:
                lc_pts = []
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

            cat_meta = get_algorithm_by_id(aid) or algo
            pros = list(cat_meta.get("advantages", ["Trained inside leak-free CV pipeline"]))
            cons = list(cat_meta.get("limitations", []))
            duration_ms = int((time.time() - t_start) * 1000)

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo.get("category") or algo.get("family", "Classification"),
                    "interpretable": bool(algo.get("interpretable", False)),
                    "primaryMetric": primary_metric,
                    "validationScore": round(cv_mean, 4) if cv_mean is not None else round(test_primary, 4),
                    "testScore": round(test_primary, 4),
                    "cvMean": round(cv_mean, 4) if cv_mean is not None else None,
                    "cvStd": round(cv_std, 4) if cv_std is not None else None,
                    "cvScores": display_cv_scores,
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

    flaml_ref = None
    if len(results) > 0:
        try:
            pre_ref = results[0]["_pipeline"].named_steps["preprocessor"]
            flaml_ref = run_flaml_search(pre_ref.transform(X_train), y_train, task_type="classification", metric=primary_metric, time_budget_sec=int(cfg.get("flamlBudgetSec", 5)))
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
