"""Automated, leakage-free scikit-learn / imblearn preprocessing pipelines & audit log."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from .capabilities import sanitize_for_json, try_import


class IQRClipper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Winsorizes numeric extreme outliers using bounds fitted strictly on training folds."""

    def __init__(self, factor: float = 3.0) -> None:
        self.factor = factor

    def fit(self, X: np.ndarray, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        iqr = q75 - q25
        # Only clip columns with positive IQR
        self.lower_ = np.where(iqr > 0, q25 - self.factor * iqr, -np.inf)
        self.upper_ = np.where(iqr > 0, q75 + self.factor * iqr, np.inf)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)


def expand_datetime_columns(df: pd.DataFrame, datetime_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Expand datetime columns into cyclical/calendar numeric predictors."""
    if not datetime_cols:
        return df, []
    out = df.copy()
    added: list[str] = []
    for col in datetime_cols:
        if col not in out.columns:
            continue
        dt = pd.to_datetime(out[col], errors="coerce")
        if dt.notna().sum() == 0:
            continue
        out[f"{col}__year"] = dt.dt.year.fillna(dt.dt.year.median()).astype(float)
        out[f"{col}__month"] = dt.dt.month.fillna(1).astype(float)
        out[f"{col}__dayofweek"] = dt.dt.dayofweek.fillna(0).astype(float)
        out[f"{col}__hour"] = dt.dt.hour.fillna(0).astype(float)
        added.extend([f"{col}__year", f"{col}__month", f"{col}__dayofweek", f"{col}__hour"])
        out = out.drop(columns=[col])
    return out, added


def prepare_feature_frame(
    df: pd.DataFrame,
    profile: dict[str, Any],
    task_type: str,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    handle_duplicates: bool = True,
    handle_outliers: bool = True,
    enable_feature_selection: bool = False,
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, Any]]:
    """Clean column roles cleanly before train/test split without touching validation statistics."""
    work = df.copy()
    actions: list[dict[str, str]] = []

    # 1. Duplicate audit (only exact duplicates)
    n_before = len(work)
    dup_count = int(work.duplicated().sum())
    if handle_duplicates and dup_count > 0:
        work = work.drop_duplicates().reset_index(drop=True)
        actions.append(
            {
                "stage": "deduplication",
                "action": f"Removed {dup_count} exact duplicate records ({n_before} -> {len(work)} rows) to avoid split contamination.",
            }
        )
    elif dup_count > 0:
        actions.append(
            {
                "stage": "deduplication",
                "action": f"Retained {dup_count} duplicate records per user configuration.",
            }
        )

    # 2. Target extraction (supervised / optionally labeled anomaly)
    y: pd.Series | None = None
    if target_column and target_column in work.columns:
        missing_target = int(work[target_column].isna().sum())
        if missing_target > 0:
            work = work.dropna(subset=[target_column]).reset_index(drop=True)
            actions.append(
                {
                    "stage": "target_clean",
                    "action": f"Dropped {missing_target} rows with missing target '{target_column}'.",
                }
            )
        y = work[target_column]

    # 3. Determine predictor columns
    drop_reasons: list[dict[str, str]] = []
    id_cols = set(profile.get("identifierColumns", []))
    const_cols = set(profile.get("constantColumns", []))
    high_missing = {
        c["name"] for c in profile.get("columns", []) if float(c.get("missingPct", 0.0)) >= 70.0
    }
    dt_cols = [c for c in profile.get("datetimeColumns", []) if c != target_column]

    if feature_columns:
        candidate_cols = [c for c in feature_columns if c in work.columns and c != target_column]
    else:
        candidate_cols = [c for c in work.columns if c != target_column]

    kept_cols: list[str] = []
    for col in candidate_cols:
        if col in id_cols:
            drop_reasons.append({"column": col, "reason": "Unique identifier / monotonic ID"})
        elif col in const_cols:
            drop_reasons.append({"column": col, "reason": "Zero-variance constant column"})
        elif col in high_missing:
            drop_reasons.append({"column": col, "reason": ">=70% missing values"})
        else:
            kept_cols.append(col)

    if not kept_cols and candidate_cols:
        # Fallback if aggressive filtering removed all cols
        kept_cols = [c for c in candidate_cols if c not in const_cols][:20]
        drop_reasons = [d for d in drop_reasons if d["column"] not in kept_cols]

    X = work[kept_cols].copy()
    if drop_reasons:
        actions.append(
            {
                "stage": "column_filtering",
                "action": f"Excluded {len(drop_reasons)} unsuitable columns: " + ", ".join(f"{d['column']} ({d['reason']})" for d in drop_reasons[:6]),
            }
        )

    # 4. Expand datetimes into tabular features for non-time-series tasks
    dt_to_expand = [c for c in dt_cols if c in X.columns]
    if dt_to_expand and task_type != "time_series":
        X, added_dt = expand_datetime_columns(X, dt_to_expand)
        if added_dt:
            actions.append(
                {
                    "stage": "datetime_engineering",
                    "action": f"Expanded datetime column(s) {', '.join(dt_to_expand)} into calendar features ({', '.join(added_dt[:4])}).",
                }
            )

    # Identify final numeric vs categorical predictors cleanly (preventing mixed float/str in encoders)
    comma_re = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
    num_features: list[str] = []
    cat_features: list[str] = []
    for col in X.columns:
        cleaned_series = X[col].apply(
            lambda v: v.strip().replace(",", "")
            if isinstance(v, str) and comma_re.match(v.strip())
            else v
        )
        coerced = pd.to_numeric(cleaned_series, errors="coerce")
        non_null_count = max(1, int(cleaned_series.notna().sum()))
        if pd.api.types.is_numeric_dtype(X[col]) or (coerced.notna().sum() / non_null_count) >= 0.85:
            X[col] = coerced.astype(float)
            num_features.append(col)
        else:
            X[col] = X[col].apply(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
            cat_features.append(col)

    high_outlier_cols = set(profile.get("highOutlierColumns", []))
    use_robust_scaler = handle_outliers and len(high_outlier_cols.intersection(num_features)) > 0

    if num_features:
        actions.append(
            {
                "stage": "numeric_pipeline",
                "action": f"Median imputation + {'IQR clipping (3.0x) + RobustScaler' if use_robust_scaler else 'StandardScaler'} fitted exclusively on training folds for {len(num_features)} numeric features.",
            }
        )
    if cat_features:
        actions.append(
            {
                "stage": "categorical_pipeline",
                "action": f"Most-frequent imputation + OneHotEncoder (handle_unknown='ignore', max_categories=20) fitted strictly inside training folds for {len(cat_features)} categorical features.",
            }
        )
    if enable_feature_selection and len(X.columns) > 15:
        actions.append(
            {
                "stage": "feature_selection",
                "action": "Applied VarianceThreshold + SelectKBest inside CV pipeline to mitigate dimensionality overfitting.",
            }
        )

    plan = sanitize_for_json(
        {
            "originalRows": n_before,
            "cleanRows": len(X),
            "duplicatesRemoved": n_before - len(X) if handle_duplicates else 0,
            "droppedColumns": drop_reasons,
            "numericFeatures": num_features,
            "categoricalFeatures": cat_features,
            "totalInputFeatures": len(X.columns),
            "scalerStrategy": "robust" if use_robust_scaler else "standard",
            "outlierClipping": bool(handle_outliers and use_robust_scaler),
            "featureSelection": bool(enable_feature_selection and len(X.columns) > 15),
            "leakagePrevention": "All imputers, scalers, encoders, outlier bounds, feature selectors, and SMOTE resamplers are encapsulated inside scikit-learn/imblearn Pipelines fitted exclusively on training partitions/folds.",
            "actions": actions,
        }
    )
    return X, y, plan


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
    use_robust_scaler: bool = False,
    clip_outliers: bool = False,
) -> ColumnTransformer:
    """Create a fresh leakage-free ColumnTransformer for training inside CV/Pipeline."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if clip_outliers:
        num_steps.append(("clipper", IQRClipper(factor=3.0)))
    if scale_numeric:
        num_steps.append(("scaler", RobustScaler() if use_robust_scaler else StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("num", Pipeline(num_steps), numeric_features))
    if categorical_features:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        max_categories=20,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def wrap_model_pipeline(
    estimator: Any,
    numeric_features: list[str],
    categorical_features: list[str],
    task_type: str,
    scale_numeric: bool = True,
    use_robust_scaler: bool = False,
    clip_outliers: bool = False,
    use_smote: bool = False,
    smote_k_neighbors: int = 3,
    enable_feature_selection: bool = False,
    max_selected_features: int | None = None,
) -> Pipeline:
    """Construct full end-to-end Pipeline (and imblearn SMOTE step when safe)."""
    pre = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=scale_numeric,
        use_robust_scaler=use_robust_scaler,
        clip_outliers=clip_outliers,
    )
    steps: list[tuple[str, Any]] = [("preprocessor", pre), ("variance", VarianceThreshold(threshold=0.0))]

    if enable_feature_selection and task_type in {"classification", "regression"}:
        score_func = f_classif if task_type == "classification" else f_regression
        k = max(5, max_selected_features or 20)
        steps.append(("selector", SelectKBest(score_func=score_func, k=k)))

    if use_smote and task_type == "classification":
        imblearn_mod, _, _ = try_import("imblearn.pipeline")
        smote_mod, _, _ = try_import("imblearn.over_sampling")
        if imblearn_mod is not None and smote_mod is not None:
            steps.append(("smote", smote_mod.SMOTE(random_state=42, k_neighbors=max(1, smote_k_neighbors))))
            steps.append(("model", estimator))
            return imblearn_mod.Pipeline(steps)

    steps.append(("model", estimator))
    return Pipeline(steps)
