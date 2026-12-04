"""Regression pipeline trainer covering 13 algorithms + Optuna + CV + Explainability."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RepeatedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .capabilities import sanitize_for_json, try_import
from .deep_learning import TorchMLPRegressor
from .explainability import compute_supervised_explanations
from .hyperparameter_tuning import map_cv_scoring, run_flaml_search, tune_estimator_with_optuna
from .model_evaluation import compute_learning_curve_points, evaluate_regression, extract_primary_score
from .preprocessing import wrap_model_pipeline

xgb_mod, _, _ = try_import("xgboost")
lgb_mod, _, _ = try_import("lightgbm")
cat_mod, _, _ = try_import("catboost")


def build_regressor_estimator(algo_id: str, params: dict[str, Any]) -> tuple[Any, bool]:
    """Instantiate regression estimator + flag indicating whether feature scaling is needed."""
    if algo_id == "linear_regression":
        return LinearRegression(), True
    if algo_id == "ridge_regression":
        return Ridge(alpha=float(params.get("alpha", 1.0)), random_state=42), True
    if algo_id == "lasso_regression":
        return Lasso(alpha=float(params.get("alpha", 0.05)), max_iter=3000, random_state=42), True
    if algo_id == "elastic_net":
        return ElasticNet(
            alpha=float(params.get("alpha", 0.05)),
            l1_ratio=float(params.get("l1_ratio", 0.5)),
            max_iter=3000,
            random_state=42,
        ), True
    if algo_id == "decision_tree_regressor":
        return DecisionTreeRegressor(
            max_depth=params.get("max_depth", 8),
            min_samples_leaf=int(params.get("min_samples_leaf", 3)),
            random_state=42,
        ), False
    if algo_id == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=params.get("max_depth", 14),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            random_state=42,
            n_jobs=1,
        ), False
    if algo_id == "svr_regressor":
        return SVR(
            C=float(params.get("C", 3.0)),
            epsilon=float(params.get("epsilon", 0.1)),
            kernel="rbf",
        ), True
    if algo_id == "knn_regressor":
        return KNeighborsRegressor(
            n_neighbors=int(params.get("n_neighbors", 5)),
            weights=str(params.get("weights", "distance")),
        ), True
    if algo_id == "gradient_boosting_regressor":
        return GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            max_depth=int(params.get("max_depth", 3)),
            random_state=42,
        ), False
    if algo_id == "xgboost_regressor" and xgb_mod is not None:
        return xgb_mod.XGBRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params.get("max_depth", 5)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            subsample=float(params.get("subsample", 0.85)),
            random_state=42,
            n_jobs=1,
        ), False
    if algo_id == "lightgbm_regressor" and lgb_mod is not None:
        return lgb_mod.LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params.get("max_depth", -1)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            num_leaves=int(params.get("num_leaves", 31)),
            random_state=42,
            n_jobs=1,
            verbose=-1,
        ), False
    if algo_id == "catboost_regressor" and cat_mod is not None:
        return cat_mod.CatBoostRegressor(
            iterations=int(params.get("iterations", 150)),
            depth=int(params.get("depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            random_seed=42,
            train_dir="/tmp/catboost_info",
            verbose=False,
        ), False
    if algo_id == "mlp_regressor":
        return TorchMLPRegressor(hidden_dim=64, epochs=70, random_state=42), True

    raise ValueError(f"Unsupported or unavailable regressor algorithm: {algo_id}")


REG_PROS_CONS: dict[str, tuple[list[str], list[str]]] = {
    "linear_regression": (["Exact closed-form linear effects", "High interpretability of marginal slopes"], ["Cannot model non-linear interactions or curved response surfaces"]),
    "ridge_regression": (["L2 shrinkage stabilizes collinear predictors", "Interpretable coefficient magnitudes"], ["Linear additive assumption persists"]),
    "lasso_regression": (["Automatic L1 sparsity shrinks noise weights to zero", "Built-in feature selection"], ["Selects arbitrarily among strongly correlated covariates"]),
    "elastic_net": (["Combines L1 sparsity with L2 collinear grouping stability", "Balanced bias-variance regularization"], ["Still constrained to linear additive surfaces"]),
    "decision_tree_regressor": (["Stepwise threshold rules easily auditable", "Captures stark non-linear regimes"], ["Piecewise constant steps cannot extrapolate linear trends"]),
    "random_forest_regressor": (["Low variance ensemble & outlier resistance", "Strong accuracy without heavy tuning"], ["Does not extrapolate outside training target range"]),
    "svr_regressor": (["Smooth continuous RBF manifold margins", "Robust to small residual noise inside epsilon-tube"], ["Scales poorly beyond ~12k samples; harder to interpret"]),
    "knn_regressor": (["Zero global parametric assumptions", "Adapts naturally to clustered local structures"], ["High prediction latency at large N; sensitive to irrelevant dimensions"]),
    "gradient_boosting_regressor": (["High precision on structured tabular outcomes", "Captures multi-way interactions cleanly"], ["Iterative boosting slower on wide tables without early stopping"]),
    "xgboost_regressor": (["Strong L1/L2 regularized gradient boosted trees", "Exact TreeSHAP attributions & missing tolerance"], ["Cannot extrapolate linear trends smoothly outside min/max training domain"]),
    "lightgbm_regressor": (["Very fast histogram splits & low memory overhead", "Strong performance on medium/large tabular datasets"], ["Can overfit very small cohorts (N < 60) unless regularized"]),
    "catboost_regressor": (["Ordered boosting prevents target leakage & overfitting", "Outstanding default stability on mixed datasets"], ["Slightly larger binary size"]),
    "mlp_regressor": (["Learns deep non-linear continuous compositions via PyTorch", "Smooth gradient-based fit"], ["Higher data appetite (N >= 120) & slower inference"]),
}


def train_regression_suite(
    X: pd.DataFrame,
    y_raw: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithms: list[dict[str, Any]],
    primary_metric: str = "r2",
    preprocessing_cfg: dict[str, Any] | None = None,
    group_series: pd.Series | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train selected regression models with strict leakage-free holdout + CV."""
    cfg = preprocessing_cfg or {}
    y_num = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
    valid_mask = ~np.isnan(y_num)
    if not np.all(valid_mask):
        X = X.loc[valid_mask].copy()
        y_num = y_num[valid_mask]
        if group_series is not None:
            group_series = group_series.loc[valid_mask]

    test_size = float(cfg.get("testSize", 0.2))
    groups_train = None
    if group_series is not None and group_series.nunique() >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        tr_idx, te_idx = next(gss.split(X, y_num, groups=group_series))
        X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
        y_train, y_test = y_num[tr_idx], y_num[te_idx]
        groups_train = group_series.iloc[tr_idx]
        split_strategy = f"GroupShuffleSplit ({int((1 - test_size)*100)}/{int(test_size*100)} group-isolated)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y_num, test_size=test_size, random_state=42)
        split_strategy = f"Random Holdout Split ({int((1 - test_size)*100)}%/{int(test_size*100)}%)"

    k_folds = int(cfg.get("kFolds", 5))
    n_splits = max(2, min(k_folds, len(X_train) // 3))
    if groups_train is not None and groups_train.nunique() >= n_splits:
        cv = GroupKFold(n_splits=n_splits)
        cv_label = f"{n_splits}-Fold GroupKFold"
    elif len(X_train) < 75:
        cv = RepeatedKFold(n_splits=n_splits, n_repeats=2, random_state=42)
        cv_label = f"Repeated {n_splits}-Fold CV (2 repeats)"
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_label = f"{n_splits}-Fold CV"

    use_robust = cfg.get("scalerStrategy") == "robust"
    clip_outliers = bool(cfg.get("outlierClipping", False))
    enable_fs = bool(cfg.get("featureSelection", False))
    n_trials = int(cfg.get("optunaTrials", 6))
    timeout_per_model = int(cfg.get("maxTimePerModelSec", 20))

    scoring = map_cv_scoring("regression", primary_metric, False)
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
                return build_regressor_estimator(aid, p)

            best_params, tuning_info = tune_estimator_with_optuna(
                algo_id=aid,
                build_estimator_fn=_builder,
                X_train=X_train,
                y_train=y_train,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                task_type="regression",
                cv_splitter=cv,
                primary_metric=primary_metric,
                is_binary=False,
                use_robust_scaler=use_robust,
                clip_outliers=clip_outliers,
                use_smote=False,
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
                task_type="regression",
                scale_numeric=needs_scaling,
                use_robust_scaler=use_robust,
                clip_outliers=clip_outliers,
                use_smote=False,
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
            # Normalize sign for negative error scorers so displayed metric aligns with RMSE/MAE
            if scoring.startswith("neg_") and len(valid_cv) > 0:
                valid_cv_display = np.abs(valid_cv)
            else:
                valid_cv_display = valid_cv
            cv_mean = float(np.mean(valid_cv_display)) if len(valid_cv_display) > 0 else None
            cv_std = float(np.std(valid_cv_display)) if len(valid_cv_display) > 0 else None

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            metrics, charts = evaluate_regression(y_test, y_pred, n_features=X.shape[1])
            test_primary, _ = extract_primary_score(metrics, "regression", primary_metric)
            metrics["crossValidation"] = {
                "strategy": cv_label,
                "kFolds": n_splits,
                "metricName": primary_metric,
                "meanMetric": round(cv_mean, 4) if cv_mean is not None else None,
                "stdMetric": round(cv_std, 4) if cv_std is not None else None,
                "foldScores": [round(float(s), 4) for s in valid_cv_display],
            }

            lc_pts = compute_learning_curve_points(pipe, X_train, y_train, cv, scoring) if idx < 3 else []
            charts["learningCurve"] = lc_pts

            feat_imp, explain = compute_supervised_explanations(
                pipeline=pipe,
                X_train=X_train,
                X_test=X_test,
                y_test=y_test,
                task_type="regression",
                algo_id=aid,
                feature_names_raw=list(X.columns),
            )

            pros, cons = REG_PROS_CONS.get(aid, (["Trained inside leak-free CV pipeline"], []))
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
                    "cvScores": [round(float(s), 4) for s in valid_cv_display],
                    "metrics": metrics,
                    "charts": charts,
                    "featureImportance": feat_imp,
                    "explainability": explain,
                    "hyperparameters": {**best_params, **tuning_info},
                    "trainingDurationMs": duration_ms,
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": pipe,
                    "_labelEncoder": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML Regression Warning] {aid} skipped due to error: {exc}")

    flaml_ref = None
    if len(results) > 0:
        try:
            pre_ref = results[0]["_pipeline"].named_steps["preprocessor"]
            flaml_ref = run_flaml_search(
                pre_ref.transform(X_train),
                y_train,
                task_type="regression",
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
            "flamlBenchmark": flaml_ref,
        }
    )
    return results, meta
