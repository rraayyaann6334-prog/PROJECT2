"""Comprehensive automatic dataset ingestion, profiling, quality audit, and preprocessing advisor."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .capabilities import sanitize_for_json

_THOUSANDS_COMMA_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_MISSING_TOKENS_RE = re.compile(r"^(?:\s*|na|n/a|nan|null|none|undefined|\?)$", re.IGNORECASE)

EXACT_TARGET_HINTS = {
    "y",
    "target",
    "label",
    "class",
    "diagnosis",
    "survived",
    "fraud",
    "is_fraud",
    "churn",
    "subscribed",
    "medv",
    "species",
    "variety",
    "responder",
    "malignant",
}

SECONDARY_TARGET_HINTS = {
    "outcome",
    "status",
    "default",
    "price",
    "value",
    "magnitude",
    "mag",
    "temp",
    "temperature",
    "precipitation",
    "rain",
    "sales",
    "demand",
    "score",
    "disease",
    "risk",
}

TARGET_NAME_HINTS = EXACT_TARGET_HINTS | SECONDARY_TARGET_HINTS

_TOKEN_SPLIT_RE = re.compile(r"[_\-.\s]+")

ID_NAME_HINTS = {"id", "uuid", "index", "row_id", "record_id", "patient_id", "sample_id", "Unnamed: 0"}


def load_dataset(file_path: str, file_type: str | None = None) -> pd.DataFrame:
    """Load CSV, TSV, Excel, or ResearchMate JSON array dataset into a clean DataFrame."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = (file_type or os.path.splitext(file_path)[1].lstrip(".")).lower()

    if ext == "json":
        with open(file_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        df = pd.DataFrame(raw)
    elif ext in {"xlsx", "xls"}:
        df = pd.read_excel(file_path)
    elif ext == "tsv":
        df = pd.read_csv(file_path, sep="\t")
    else:
        df = pd.read_csv(file_path)
        if df.shape[1] == 1:
            for cand_sep in [";", "\t", "|"]:
                try:
                    probe = pd.read_csv(file_path, sep=cand_sep, nrows=5)
                    if probe.shape[1] > 1:
                        df = pd.read_csv(file_path, sep=cand_sep)
                        break
                except Exception:
                    continue

    # Normalize common missing string tokens and empty cells to NaN
    df = df.replace(_MISSING_TOKENS_RE, np.nan, regex=True)
    # Strip leading/trailing whitespace from column names while keeping uniqueness
    df.columns = [str(c).strip() for c in df.columns]
    # Coerce object columns containing comma-formatted numbers into clean floats where appropriate
    for col in df.columns:
        if df[col].dtype == object:
            cleaned_vals = df[col].apply(
                lambda v: v.strip().replace(",", "")
                if isinstance(v, str) and _THOUSANDS_COMMA_RE.match(v.strip())
                else v
            )
            coerced = pd.to_numeric(cleaned_vals, errors="coerce")
            nn = max(1, int(cleaned_vals.notna().sum()))
            if coerced.notna().sum() / nn >= 0.85 and coerced.notna().sum() > 0:
                df[col] = coerced
    return df


def _try_parse_datetime(series: pd.Series) -> pd.Series | None:
    """Detect whether a string/object column reliably represents timestamps or dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return None
    non_null = series.dropna().astype(str).head(250)
    if len(non_null) < 5:
        return None
    # Require date-like separators or ISO-like structure to avoid parsing random strings/numbers
    date_like_ratio = non_null.str.contains(r"[-/:T]").mean()
    if date_like_ratio < 0.6:
        return None
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, errors="coerce")
    valid_ratio = parsed.notna().sum() / max(1, series.notna().sum())
    if valid_ratio >= 0.8:
        return parsed
    return None


def _is_monotonic_identifier(series: pd.Series, col_name: str) -> bool:
    """Detect row-ID / unique identifier columns that carry no generalizable signal."""
    n_non_null = int(series.notna().sum())
    if n_non_null < 10:
        return False
    unique_ratio = series.nunique(dropna=True) / max(1, n_non_null)
    lower = col_name.lower()
    if any(hint == lower or lower.endswith(f"_{hint}") for hint in ID_NAME_HINTS) and unique_ratio > 0.85:
        return True
    if pd.api.types.is_integer_dtype(series) and unique_ratio == 1.0:
        if series.dropna().is_monotonic_increasing or series.dropna().is_monotonic_decreasing:
            return True
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if unique_ratio >= 0.98 and n_non_null >= 25:
            # High-cardinality free text or UUIDs
            avg_len = series.dropna().astype(str).str.len().mean()
            if avg_len >= 8:
                return True
    return False


def profile_dataset(
    file_path: str,
    file_type: str | None = None,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Generate a thorough scientific dataset profile with leakage & quality diagnostics."""
    df = load_dataset(file_path, file_type)
    n_rows, n_cols = df.shape

    duplicate_rows = int(df.duplicated().sum()) if n_rows > 0 else 0
    duplicate_pct = round((duplicate_rows / max(1, n_rows)) * 100.0, 2)
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    columns_profile: list[dict[str, Any]] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    binary_cols: list[str] = []
    datetime_cols: list[str] = []
    identifier_cols: list[str] = []
    constant_cols: list[str] = []
    high_missing_cols: list[str] = []
    high_outlier_cols: list[str] = []

    parsed_dates: dict[str, pd.Series] = {}

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round((missing_count / max(1, n_rows)) * 100.0, 2)
        non_null = s.dropna()
        unique_count = int(non_null.nunique())
        unique_pct = round((unique_count / max(1, len(non_null))) * 100.0, 2) if len(non_null) > 0 else 0.0
        is_constant = unique_count <= 1

        if is_constant:
            constant_cols.append(col)
        if missing_pct >= 30.0:
            high_missing_cols.append(col)

        dt_series = _try_parse_datetime(s)
        is_id = _is_monotonic_identifier(s, col)

        col_info: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "missingCount": missing_count,
            "missingPct": missing_pct,
            "uniqueCount": unique_count,
            "uniquePct": unique_pct,
            "isConstant": is_constant,
            "isIdentifier": is_id,
        }

        if dt_series is not None and not is_constant:
            inferred_type = "datetime"
            datetime_cols.append(col)
            parsed_dates[col] = dt_series
            valid_dt = dt_series.dropna()
            diffs = valid_dt.sort_values().diff().dropna()
            median_step_sec = float(diffs.dt.total_seconds().median()) if len(diffs) > 0 else None
            col_info["dateSummary"] = {
                "min": valid_dt.min().isoformat() if len(valid_dt) > 0 else None,
                "max": valid_dt.max().isoformat() if len(valid_dt) > 0 else None,
                "isMonotonic": bool(valid_dt.is_monotonic_increasing or valid_dt.is_monotonic_decreasing),
                "medianIntervalSeconds": median_step_sec,
            }
        elif is_id:
            inferred_type = "identifier"
            identifier_cols.append(col)
        else:
            # Attempt numeric coercion if stored as object with numeric formatting
            numeric_candidate = s if pd.api.types.is_numeric_dtype(s) else pd.to_numeric(s, errors="coerce")
            valid_num_ratio = numeric_candidate.notna().sum() / max(1, len(non_null)) if len(non_null) > 0 else 0.0

            if (pd.api.types.is_bool_dtype(s) or unique_count == 2) and unique_count > 0:
                inferred_type = "binary"
                binary_cols.append(col)
                vc = non_null.astype(str).value_counts()
                col_info["topCategories"] = [
                    {"value": str(k), "count": int(v), "pct": round(float(v) / max(1, len(non_null)) * 100.0, 2)}
                    for k, v in vc.head(10).items()
                ]
            elif pd.api.types.is_numeric_dtype(s) or valid_num_ratio >= 0.9:
                inferred_type = "numerical"
                numeric_cols.append(col)
                vals = numeric_candidate.dropna().astype(float)
                if len(vals) > 0:
                    q25, median, q75 = np.percentile(vals, [25, 50, 75])
                    iqr = q75 - q25
                    lower_bound = q25 - 1.5 * iqr
                    upper_bound = q75 + 1.5 * iqr
                    outlier_count = int(((vals < lower_bound) | (vals > upper_bound)).sum()) if iqr > 0 else 0
                    outlier_pct = round((outlier_count / max(1, len(vals))) * 100.0, 2)
                    if outlier_pct >= 5.0:
                        high_outlier_cols.append(col)

                    hist_counts, hist_edges = np.histogram(vals, bins=min(10, max(3, min(unique_count, 10))))
                    col_info["numericSummary"] = {
                        "mean": float(vals.mean()),
                        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        "min": float(vals.min()),
                        "q25": float(q25),
                        "median": float(median),
                        "q75": float(q75),
                        "max": float(vals.max()),
                        "skewness": float(stats.skew(vals)) if len(vals) > 2 and float(vals.std()) > 0 else 0.0,
                        "iqrOutlierCount": outlier_count,
                        "iqrOutlierPct": outlier_pct,
                        "histogram": [
                            {
                                "binStart": float(hist_edges[i]),
                                "binEnd": float(hist_edges[i + 1]),
                                "count": int(hist_counts[i]),
                            }
                            for i in range(len(hist_counts))
                        ],
                    }
            else:
                inferred_type = "categorical"
                categorical_cols.append(col)
                vc = non_null.astype(str).value_counts()
                col_info["topCategories"] = [
                    {"value": str(k), "count": int(v), "pct": round(float(v) / max(1, len(non_null)) * 100.0, 2)}
                    for k, v in vc.head(10).items()
                ]

        col_info["inferredType"] = inferred_type
        columns_profile.append(col_info)

    # Correlation analysis across top numeric columns (up to 25 columns for speed)
    corr_numeric_cols = numeric_cols[:25]
    high_correlations: list[dict[str, Any]] = []
    correlation_matrix: dict[str, Any] = {"columns": [], "matrix": []}
    if len(corr_numeric_cols) >= 2:
        num_df = df[corr_numeric_cols].apply(pd.to_numeric, errors="coerce")
        corr_df = num_df.corr().fillna(0.0)
        # Keep up to 12 columns in UI matrix preview
        preview_cols = corr_numeric_cols[:12]
        correlation_matrix = {
            "columns": preview_cols,
            "matrix": corr_df.loc[preview_cols, preview_cols].round(3).values.tolist(),
        }
        for i in range(len(corr_numeric_cols)):
            for j in range(i + 1, len(corr_numeric_cols)):
                r = float(corr_df.iloc[i, j])
                if abs(r) >= 0.8:
                    high_correlations.append(
                        {
                            "featureA": corr_numeric_cols[i],
                            "featureB": corr_numeric_cols[j],
                            "pearsonR": round(r, 4),
                        }
                    )

    # Identify candidate target variables & class imbalance diagnostics
    potential_targets: list[dict[str, Any]] = []
    for cinfo in columns_profile:
        cname = cinfo["name"]
        ctype = cinfo["inferredType"]
        if ctype in {"identifier", "datetime"} or cinfo["isConstant"]:
            continue

        score = 30.0
        lower = cname.lower().strip()
        tokens = [t for t in _TOKEN_SPLIT_RE.split(lower) if len(t) > 1]
        reasons: list[str] = []
        if lower in EXACT_TARGET_HINTS:
            score += 65.0
            reasons.append("Matches canonical target variable name")
        elif lower in SECONDARY_TARGET_HINTS:
            score += 36.0
            reasons.append("Matches domain outcome/target naming convention")
        elif any(tok in EXACT_TARGET_HINTS for tok in tokens) or any(tok in SECONDARY_TARGET_HINTS for tok in tokens):
            score += 22.0
            reasons.append("Matches tokenized target naming pattern")
        if cname == df.columns[-1]:
            score += 22.0
            reasons.append("Located in final table column (conventional target position)")
        if cinfo["missingPct"] < 5.0:
            score += 10.0
        else:
            score -= min(25.0, cinfo["missingPct"] * 0.5)

        if ctype == "binary" or (ctype == "categorical" and 2 <= cinfo["uniqueCount"] <= 20):
            suggested_task = "classification"
            score += 12.0
            reasons.append(f"{cinfo['uniqueCount']} distinct outcome classes")
        elif ctype == "numerical":
            # Low cardinality integer column (<= 10 unique values) is often classification classes (e.g. target 0/1/2)
            vals = pd.to_numeric(df[cname], errors="coerce").dropna()
            is_integer_vals = len(vals) > 0 and bool(np.all(np.isclose(vals, np.round(vals))))
            if is_integer_vals and 2 <= cinfo["uniqueCount"] <= 8:
                suggested_task = "classification"
                score += 8.0
                reasons.append(f"Discrete integer outcome ({cinfo['uniqueCount']} classes)")
            else:
                suggested_task = "regression"
                reasons.append("Continuous numerical outcome variable")
        else:
            continue

        potential_targets.append(
            {
                "column": cname,
                "inferredType": ctype,
                "suggestedTask": suggested_task,
                "uniqueCount": cinfo["uniqueCount"],
                "missingPct": cinfo["missingPct"],
                "score": round(score, 1),
                "reasons": reasons,
            }
        )

    potential_targets.sort(key=lambda x: x["score"], reverse=True)
    selected_target = target_column or (potential_targets[0]["column"] if potential_targets else None)

    # Class imbalance check on selected_target or best classification candidate
    imbalance_info: dict[str, Any] = {
        "evaluatedColumn": None,
        "isClassificationCandidate": False,
        "isImbalanced": False,
        "isSeverelyImbalanced": False,
        "imbalanceRatio": 1.0,
        "minorityPct": None,
        "classDistribution": [],
    }
    eval_target_meta = next((p for p in potential_targets if p["column"] == selected_target), None)
    if eval_target_meta and eval_target_meta["suggestedTask"] == "classification":
        vc = df[selected_target].dropna().astype(str).value_counts()
        if len(vc) >= 2:
            majority = int(vc.iloc[0])
            minority = int(vc.iloc[-1])
            ratio = round(majority / max(1, minority), 2)
            total_valid = int(vc.sum())
            min_pct = round((minority / max(1, total_valid)) * 100.0, 2)
            imbalance_info = {
                "evaluatedColumn": selected_target,
                "isClassificationCandidate": True,
                "isImbalanced": ratio >= 3.0,
                "isSeverelyImbalanced": ratio >= 8.0,
                "imbalanceRatio": ratio,
                "minorityPct": min_pct,
                "classDistribution": [
                    {"label": str(k), "count": int(v), "pct": round(float(v) / max(1, total_valid) * 100.0, 2)}
                    for k, v in vc.head(15).items()
                ],
            }

    # Target leakage heuristic: single numeric feature near-perfectly correlated with selected numeric target
    leakage_risks: list[dict[str, Any]] = []
    if selected_target and selected_target in corr_numeric_cols:
        num_df = df[corr_numeric_cols].apply(pd.to_numeric, errors="coerce")
        target_corr = num_df.corr()[selected_target].drop(labels=[selected_target], errors="ignore")
        for feat, val in target_corr.items():
            if abs(float(val)) >= 0.97:
                leakage_risks.append(
                    {
                        "column": str(feat),
                        "pearsonWithTarget": round(float(val), 4),
                        "reason": f"Near-deterministic correlation (|r|={abs(float(val)):.3f}) with '{selected_target}'; verify feature is available at prediction time.",
                    }
                )

    # Warnings & Preprocessing Recommendations
    warnings: list[dict[str, str]] = []
    preprocessing_recs: list[dict[str, str]] = []
    quality_score = 100.0

    total_missing_cells = int(df.isna().sum().sum())
    overall_missing_pct = round((total_missing_cells / max(1, n_rows * max(1, n_cols))) * 100.0, 2)

    if n_rows < 50:
        quality_score -= 30.0
        warnings.append(
            {
                "severity": "high",
                "code": "SMALL_DATASET",
                "message": f"Very small sample size (N={n_rows}). Complex ensemble/deep models risk severe overfitting; use regularized linear/shallow tree models with Repeat/LOO CV.",
            }
        )
    elif n_rows < 150:
        quality_score -= 10.0
        warnings.append(
            {
                "severity": "medium",
                "code": "MODERATE_SMALL_DATASET",
                "message": f"Modest sample size (N={n_rows}). Cross-validation and simpler regularized models are prioritized.",
            }
        )

    if overall_missing_pct > 20.0:
        quality_score -= 20.0
        warnings.append(
            {
                "severity": "high",
                "code": "EXCESSIVE_MISSINGNESS",
                "message": f"Overall missingness is {overall_missing_pct}%. Columns above 70% missing will be dropped; remaining gaps will be imputed strictly inside training folds.",
            }
        )
    elif overall_missing_pct > 0.0:
        quality_score -= min(10.0, overall_missing_pct * 0.4)
        preprocessing_recs.append(
            {
                "step": "imputation",
                "title": "Median / Most-Frequent Imputation",
                "detail": f"Detected {total_missing_cells} missing cells ({overall_missing_pct}%). Fit SimpleImputer inside CV folds to prevent leakage.",
            }
        )

    if duplicate_rows > 0:
        quality_score -= min(10.0, duplicate_pct * 0.5)
        warnings.append(
            {
                "severity": "medium",
                "code": "DUPLICATE_RECORDS",
                "message": f"Found {duplicate_rows} exact duplicate rows ({duplicate_pct}%). Duplicates across train/test splits inflate validation metrics.",
            }
        )
        preprocessing_recs.append(
            {
                "step": "deduplication",
                "title": "Exact Duplicate Review & Removal",
                "detail": f"Remove {duplicate_rows} duplicate rows prior to train/test stratification.",
            }
        )

    if identifier_cols:
        warnings.append(
            {
                "severity": "medium",
                "code": "IDENTIFIER_COLUMNS",
                "message": f"Detected identifier/monotonic columns ({', '.join(identifier_cols[:5])}). Excluded from predictive features by default to avoid memorization leakage.",
            }
        )

    if constant_cols:
        warnings.append(
            {
                "severity": "low",
                "code": "CONSTANT_COLUMNS",
                "message": f"Zero-variance constant columns detected ({', '.join(constant_cols[:5])}). Excluded automatically.",
            }
        )

    if leakage_risks:
        quality_score -= 10.0
        for lr in leakage_risks[:3]:
            warnings.append(
                {
                    "severity": "high",
                    "code": "LEAKAGE_RISK",
                    "message": f"Potential target leakage: '{lr['column']}' has r={lr['pearsonWithTarget']} with '{selected_target}'.",
                }
            )

    if imbalance_info["isSeverelyImbalanced"]:
        warnings.append(
            {
                "severity": "high",
                "code": "SEVERE_CLASS_IMBALANCE",
                "message": f"Severe class imbalance ({imbalance_info['imbalanceRatio']}:1, minority {imbalance_info['minorityPct']}%). Standard accuracy is misleading — use PR-AUC, F1, class weights / SMOTE, and consider Anomaly Detection.",
            }
        )
        preprocessing_recs.append(
            {
                "step": "imbalance",
                "title": "Class Weighting / Fold-Safe SMOTE",
                "detail": "Apply balanced class weights and SMOTE inside CV training folds; optimize PR-AUC or F1 instead of accuracy.",
            }
        )
    elif imbalance_info["isImbalanced"]:
        warnings.append(
            {
                "severity": "medium",
                "code": "CLASS_IMBALANCE",
                "message": f"Moderate class imbalance ({imbalance_info['imbalanceRatio']}:1). Stratified folds and balanced class weights recommended.",
            }
        )

    if high_outlier_cols:
        preprocessing_recs.append(
            {
                "step": "scaling_outliers",
                "title": "Robust Scaling for Heavy-Tailed Features",
                "detail": f"Columns with >=5% IQR outliers: {', '.join(high_outlier_cols[:5])}. Use RobustScaler or tree ensembles.",
            }
        )
    elif numeric_cols:
        preprocessing_recs.append(
            {
                "step": "scaling",
                "title": "StandardScaler Normalization",
                "detail": f"Standardize {len(numeric_cols)} numerical features inside pipeline for linear, SVM, KNN, and neural models.",
            }
        )

    if categorical_cols or binary_cols:
        preprocessing_recs.append(
            {
                "step": "encoding",
                "title": "One-Hot / Frequency Encoding",
                "detail": f"Encode {len(categorical_cols) + len(binary_cols)} categorical/binary columns with handle_unknown='ignore'.",
            }
        )

    if len(numeric_cols) + len(categorical_cols) > max(15, n_rows // 3):
        warnings.append(
            {
                "severity": "medium",
                "code": "HIGH_DIMENSIONALITY",
                "message": f"High feature-to-sample ratio ({n_cols} cols vs {n_rows} rows). Feature selection / L1-L2 regularization / PCA recommended.",
            }
        )
        preprocessing_recs.append(
            {
                "step": "feature_selection",
                "title": "SelectKBest / L1 Regularization",
                "detail": "Enable mutual-information feature selection to prevent curse-of-dimensionality overfitting.",
            }
        )

    quality_score = max(10.0, min(100.0, round(quality_score, 1)))
    suitability = (
        "Excellent for AutoML"
        if quality_score >= 85
        else ("Good with Automated Preprocessing" if quality_score >= 65 else "Limited — Review Warnings Carefully")
    )

    profile = {
        "rowCount": n_rows,
        "columnCount": n_cols,
        "duplicateRows": duplicate_rows,
        "duplicatePct": duplicate_pct,
        "overallMissingPct": overall_missing_pct,
        "memoryMb": memory_mb,
        "qualityScore": quality_score,
        "suitabilityLabel": suitability,
        "featureCounts": {
            "numerical": len(numeric_cols),
            "categorical": len(categorical_cols),
            "binary": len(binary_cols),
            "datetime": len(datetime_cols),
            "identifier": len(identifier_cols),
            "constant": len(constant_cols),
        },
        "numericalColumns": numeric_cols,
        "categoricalColumns": categorical_cols,
        "binaryColumns": binary_cols,
        "datetimeColumns": datetime_cols,
        "identifierColumns": identifier_cols,
        "constantColumns": constant_cols,
        "highMissingColumns": high_missing_cols,
        "highOutlierColumns": high_outlier_cols,
        "columns": columns_profile,
        "highCorrelations": high_correlations[:20],
        "correlationMatrix": correlation_matrix,
        "potentialTargets": potential_targets,
        "imbalance": imbalance_info,
        "leakageRisks": leakage_risks,
        "warnings": warnings,
        "preprocessingRecommendations": preprocessing_recs,
    }
    return sanitize_for_json(profile)
