"""Runtime capability inspection, graceful optional dependency loading, and safe JSON helpers."""

from __future__ import annotations

import importlib
import json
import math
import os
import platform
from typing import Any


OPTIONAL_MODULES: dict[str, tuple[str, str]] = {
    "numpy": ("Data & Numeric Core", "Core numerical array processing"),
    "pandas": ("Data & Numeric Core", "Tabular data ingestion and manipulation"),
    "scipy": ("Data & Numeric Core", "Statistical distributions and tests"),
    "sklearn": ("Traditional ML", "Scikit-learn pipelines, metrics, HDBSCAN, and estimators"),
    "sklearn.inspection": ("Explainable AI", "Holdout Permutation Importance feature sensitivity"),
    "xgboost": ("Advanced Boosting", "XGBoost gradient boosted trees"),
    "lightgbm": ("Advanced Boosting", "LightGBM histogram gradient boosting"),
    "catboost": ("Advanced Boosting", "CatBoost symmetric boosted trees"),
    "torch": ("Deep Learning", "PyTorch ANN/CNN/RNN/LSTM/GRU/Autoencoder/Transformer"),
    "tensorflow": ("Deep Learning", "Optional TensorFlow / Keras backend"),
    "keras": ("Deep Learning", "Optional Keras high-level deep learning API"),
    "flaml": ("AutoML", "FLAML fast lightweight AutoML search"),
    "autogluon.tabular": ("AutoML", "Optional AutoGluon tabular ensemble"),
    "tpot": ("AutoML", "Optional TPOT genetic pipeline optimizer"),
    "h2o": ("AutoML", "Optional H2O AutoML distributed learners"),
    "autosklearn": ("AutoML", "Optional Auto-sklearn Bayesian Meta-Learning"),
    "optuna": ("Hyperparameter Optimization", "Optuna Bayesian TPE hyperparameter optimization"),
    "hyperopt": ("Hyperparameter Optimization", "Optional Hyperopt Tree-of-Parzen Estimators"),
    "shap": ("Explainable AI", "SHAP global & local model explanations"),
    "lime": ("Explainable AI", "Optional LIME local surrogate explanations"),
    "mlflow": ("Experiment Tracking", "Optional MLflow experiment & metric logging"),
    "dvc": ("Data & Model Versioning", "Optional DVC dataset and model artifact tracking"),
    "statsmodels": ("Time-Series Forecasting", "ARIMA, SARIMA, SARIMAX & Exponential Smoothing"),
    "prophet": ("Time-Series Forecasting", "Prophet additive forecasting with seasonality"),
    "umap": ("Dimensionality Reduction", "UMAP topological manifold projection"),
    "imblearn": ("Imbalance Handling", "SMOTE & imbalanced-learn resampling pipelines"),
    "mlxtend": ("Association Rule Mining", "Optional mlxtend frequent itemset backend"),
    "matplotlib": ("Visualization", "Publication-quality statistical plots"),
    "seaborn": ("Visualization", "Statistical data visualization"),
    "plotly": ("Visualization", "Interactive diagnostic chart specifications"),
    "joblib": ("Model Serialization", "Versioned model pipeline persistence"),
    "openpyxl": ("Data Ingestion", "Excel (.xlsx/.xls) workbook support"),
}


def try_import(module_name: str) -> tuple[Any | None, str | None, str | None]:
    """Import an optional Python dependency without raising on missing/broken runtimes."""
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", "installed")
        return mod, str(ver), None
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"


def detect_capabilities() -> dict[str, Any]:
    """Return installed ML libraries, versions, fallbacks, and local compute resources."""
    libraries: dict[str, dict[str, Any]] = {}
    for mod_name, (category, role) in OPTIONAL_MODULES.items():
        mod, ver, err = try_import(mod_name)
        libraries[mod_name] = {
            "installed": mod is not None,
            "version": ver,
            "category": category,
            "role": role,
            "fallbackReason": err,
        }

    torch_mod, _, _ = try_import("torch")
    mps_available = False
    cuda_available = False
    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
        except Exception:
            cuda_available = False
        try:
            mps_available = bool(
                hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()
            )
        except Exception:
            mps_available = False

    cpu_count = os.cpu_count() or 2
    return {
        "pythonVersion": platform.python_version(),
        "machine": platform.machine(),
        "cpuCount": cpu_count,
        "accelerator": "cuda" if cuda_available else ("mps" if mps_available else "cpu"),
        "libraries": libraries,
    }


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars, NaN/Inf, and arrays into valid JSON primitives."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int,)):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 6) if abs(obj) < 1e12 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]

    # Handle NumPy & Pandas types safely without strict top-level dependency
    type_name = type(obj).__module__ + "." + type(obj).__name__
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize_for_json(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return sanitize_for_json(obj.tolist())
        except Exception:
            pass
    if "Timestamp" in type_name or hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass
    return str(obj)


def dumps_safe(obj: Any, indent: int | None = None) -> str:
    """Serialize any Python object into strict RFC 8259 JSON (no NaN/Infinity tokens)."""
    return json.dumps(sanitize_for_json(obj), indent=indent, allow_nan=False)
