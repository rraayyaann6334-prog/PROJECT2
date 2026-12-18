"""Optuna Bayesian Hyperparameter Optimization & FLAML AutoML benchmark helper."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import cross_val_score

from .capabilities import sanitize_for_json, try_import
from .preprocessing import wrap_model_pipeline

optuna_mod, _, _ = try_import("optuna")
flaml_mod, _, _ = try_import("flaml")

if optuna_mod is not None:
    try:
        optuna_mod.logging.set_verbosity(optuna_mod.logging.WARNING)
    except Exception:
        pass


def _safe_ap_score(y_true: Any, y_score: Any) -> float:
    arr = np.asarray(y_score, dtype=float)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        arr = arr[:, 1]
    return float(average_precision_score(y_true, arr))


def map_cv_scoring(task_type: str, primary_metric: str, is_binary: bool) -> Any:
    """Translate user-facing primary metric keys to valid scikit-learn scorers."""
    if task_type == "classification":
        if primary_metric == "pr_auc" and is_binary:
            return make_scorer(_safe_ap_score, response_method="predict_proba")
        mapping = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_weighted": "f1_weighted",
            "f1": "f1_weighted",
            "roc_auc": "roc_auc" if is_binary else "roc_auc_ovr_weighted",
            "pr_auc": "f1_weighted",
            "log_loss": "neg_log_loss",
        }
        return mapping.get(primary_metric, "f1_weighted")
    if task_type == "regression":
        mapping = {
            "r2": "r2",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "mape": "neg_mean_absolute_percentage_error",
        }
        return mapping.get(primary_metric, "r2")
    return "accuracy"


def suggest_hyperparameters(trial: Any, algo_id: str, max_neighbors: int = 19) -> dict[str, Any]:
    """Algorithm-specific safe Optuna hyperparameter search spaces."""
    k_upper = max(3, min(19, int(max_neighbors)))
    if k_upper % 2 == 0:
        k_upper = max(3, k_upper - 1)
    if algo_id == "logistic_regression":
        return {"C": trial.suggest_float("C", 0.02, 25.0, log=True), "max_iter": 1000}
    if algo_id == "decision_tree_classifier":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 18),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        }
    if algo_id == "random_forest_classifier":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=40),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
        }
    if algo_id == "svm_classifier":
        return {
            "C": trial.suggest_float("C", 0.1, 20.0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
        }
    if algo_id == "knn_classifier":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, k_upper, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    if algo_id == "gradient_boosting_classifier":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 180, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
        }
    if algo_id == "adaboost_classifier":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 1.2, log=True),
        }
    if algo_id in {"xgboost_classifier", "xgboost_regressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.22, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    if algo_id in {"lightgbm_classifier", "lightgbm_regressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        }
    if algo_id in {"catboost_classifier", "catboost_regressor"}:
        return {
            "iterations": trial.suggest_int("iterations", 80, 220, step=40),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        }
    if algo_id in {"ridge_regression", "lasso_regression"}:
        return {"alpha": trial.suggest_float("alpha", 1e-3, 50.0, log=True)}
    if algo_id in {"sgd_classifier", "sgd_regressor"}:
        return {"alpha": trial.suggest_float("alpha", 1e-5, 0.05, log=True)}
    if algo_id in {"extra_trees_classifier", "extra_trees_regressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=40),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
        }
    if algo_id in {"hist_gradient_boosting_classifier", "hist_gradient_boosting_regressor"}:
        return {
            "max_iter": trial.suggest_int("max_iter", 60, 180, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.25, log=True),
        }
    if algo_id in {"bagging_classifier", "bagging_regressor", "adaboost_regressor"}:
        return {"n_estimators": trial.suggest_int("n_estimators", 25, 100, step=25)}
    if algo_id in {"linear_svc", "linear_svr"}:
        return {"C": trial.suggest_float("C", 0.05, 15.0, log=True)}
    if algo_id in {"multinomial_nb", "bernoulli_nb", "complement_nb"}:
        return {"alpha": trial.suggest_float("alpha", 0.05, 3.0, log=True)}
    if algo_id == "radius_neighbors_classifier" or algo_id == "radius_neighbors_regressor":
        return {"radius": trial.suggest_float("radius", 1.5, 10.0)}
    if algo_id == "elastic_net":
        return {
            "alpha": trial.suggest_float("alpha", 1e-3, 20.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.1, 0.9),
        }
    if algo_id == "decision_tree_regressor":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 18),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    if algo_id == "random_forest_regressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=40),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
        }
    if algo_id == "svr_regressor":
        return {
            "C": trial.suggest_float("C", 0.1, 25.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.01, 0.3),
        }
    if algo_id == "knn_regressor":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, k_upper, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    if algo_id in {"nu_svc", "nu_svr"}:
        return {
            "nu": trial.suggest_float("nu", 0.08, 0.45),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
        }
    if algo_id == "gradient_boosting_regressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 180, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
        }
    return {}


def tune_estimator_with_optuna(
    algo_id: str,
    build_estimator_fn: Callable[[dict[str, Any]], tuple[Any, bool]],
    X_train: Any,
    y_train: Any,
    numeric_features: list[str],
    categorical_features: list[str],
    task_type: str,
    cv_splitter: Any,
    primary_metric: str,
    is_binary: bool,
    use_robust_scaler: bool = False,
    clip_outliers: bool = False,
    use_smote: bool = False,
    enable_feature_selection: bool = False,
    groups: Any = None,
    n_trials: int = 8,
    timeout_sec: int = 20,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run leakage-free Optuna TPE hyperparameter optimization inside CV folds."""
    default_params: dict[str, Any] = {}
    if optuna_mod is None or n_trials <= 1 or algo_id in {
        "linear_regression", "naive_bayes", "mlp_classifier", "mlp_regressor",
        "cnn_classifier", "cnn_regressor", "rnn_classifier", "lstm_classifier",
        "lstm_regressor", "gru_classifier", "transformer_classifier", "transformer_regressor",
        "gaussian_process_classifier", "gaussian_process_regressor",
        "voting_classifier", "voting_regressor", "stacking_classifier", "stacking_regressor",
    }:
        return default_params, {"tuningEngine": "default", "trialsRun": 1}

    scoring = map_cv_scoring(task_type, primary_metric, is_binary)
    t0 = time.time()

    X_opt, y_opt, opt_cv, opt_groups = X_train, y_train, cv_splitter, groups
    if len(X_train) > 4500 and groups is None:
        try:
            from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

            if task_type == "classification" and is_binary or (task_type == "classification" and len(np.unique(y_train)) >= 2):
                X_opt, _, y_opt, _ = train_test_split(
                    X_train, y_train, train_size=4000, stratify=y_train, random_state=42
                )
                opt_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            else:
                step = max(1, len(X_train) // 4000)
                X_opt = X_train.iloc[::step].copy() if hasattr(X_train, "iloc") else X_train[::step]
                y_opt = y_train[::step]
                opt_cv = KFold(n_splits=3, shuffle=True, random_state=42)
        except Exception:
            X_opt, y_opt, opt_cv = X_train, y_train, cv_splitter

    n_fold_train = max(3, int(len(X_opt) * 0.65))
    effective_timeout = min(timeout_sec, 9) if len(X_train) > 4500 else timeout_sec
    effective_trials = min(n_trials, 4) if len(X_train) > 4500 else n_trials

    def objective(trial: Any) -> float:
        params = suggest_hyperparameters(trial, algo_id, max_neighbors=n_fold_train - 1)
        if not params:
            return 0.0
        est, needs_scaling = build_estimator_fn(params)
        pipe = wrap_model_pipeline(
            estimator=est,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            task_type=task_type,
            scale_numeric=needs_scaling,
            use_robust_scaler=use_robust_scaler,
            clip_outliers=clip_outliers,
            use_smote=use_smote,
            enable_feature_selection=enable_feature_selection,
            max_selected_features=min(20, max(5, len(numeric_features) + len(categorical_features))),
        )
        scores = cross_val_score(
            pipe,
            X_opt,
            y_opt,
            cv=opt_cv,
            groups=opt_groups,
            scoring=scoring,
            error_score=np.nan,
        )
        valid = scores[~np.isnan(scores)]
        if len(valid) == 0:
            raise optuna_mod.TrialPruned()
        return float(np.mean(valid))

    try:
        study = optuna_mod.create_study(
            direction="maximize",
            sampler=optuna_mod.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=effective_trials, timeout=effective_timeout, show_progress_bar=False)
        best_params = study.best_params if len(study.trials) > 0 and study.best_trial else {}
        return sanitize_for_json(best_params), {
            "tuningEngine": "Optuna TPE",
            "trialsRun": len(study.trials),
            "bestCvObjective": float(study.best_value) if study.best_trial else None,
            "tuningTimeMs": int((time.time() - t0) * 1000),
        }
    except Exception:
        return default_params, {"tuningEngine": "default_fallback", "trialsRun": 1}


def run_flaml_search(
    X_train_num: np.ndarray,
    y_train: np.ndarray,
    task_type: str,
    metric: str,
    time_budget_sec: int = 8,
) -> dict[str, Any] | None:
    """Optionally run FLAML AutoML benchmark on clean preprocessed training arrays."""
    if flaml_mod is None or task_type not in {"classification", "regression"}:
        return None
    try:
        from flaml import AutoML

        automl = AutoML()
        flaml_task = "classification" if task_type == "classification" else "regression"
        flaml_metric = "roc_auc" if (task_type == "classification" and metric == "roc_auc" and len(np.unique(y_train)) == 2) else (
            "f1" if (task_type == "classification" and len(np.unique(y_train)) == 2) else (
                "accuracy" if task_type == "classification" else "r2"
            )
        )
        automl.fit(
            X_train=X_train_num,
            y_train=y_train,
            task=flaml_task,
            metric=flaml_metric,
            time_budget=max(3, min(15, time_budget_sec)),
            verbose=0,
            seed=42,
            n_jobs=1,
            estimator_list=["lgbm", "rf", "extra_tree", "xgboost"],
        )
        return sanitize_for_json(
            {
                "bestEstimator": str(automl.best_estimator),
                "bestConfig": dict(automl.best_config or {}),
                "bestLoss": float(automl.best_loss),
                "timeBudgetSec": time_budget_sec,
            }
        )
    except Exception:
        return None
