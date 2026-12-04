"""Time-Series Forecasting trainer (ARIMA, SARIMA, Holt-Winters ETS, Prophet, ML Lag Forecaster)."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score

from .capabilities import sanitize_for_json, try_import
from .model_evaluation import extract_primary_score

statsmodels_mod, _, _ = try_import("statsmodels")
prophet_mod, _, _ = try_import("prophet")
lgb_mod, _, _ = try_import("lightgbm")


def _build_lag_features(series: np.ndarray, dates: pd.Series, max_lag: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal past-only lag + rolling mean/std + calendar features."""
    n = len(series)
    rows = []
    targets = []
    for i in range(max_lag, n):
        window = series[i - max_lag : i]
        lags = list(window[::-1])  # lag 1 .. max_lag
        roll_mean = float(np.mean(window))
        roll_std = float(np.std(window))
        dt = dates.iloc[i]
        cal = [float(dt.month), float(dt.dayofweek), float(dt.dayofyear)]
        rows.append(lags + [roll_mean, roll_std] + cal)
        targets.append(float(series[i]))
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


def _ts_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and float(np.std(y_true)) > 1e-8 else 0.0
    mape_val = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0) if np.all(np.abs(y_true) > 1e-6) else None
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    valid_d = denom > 1e-8
    smape = float(np.mean(np.abs(y_true[valid_d] - y_pred[valid_d]) / denom[valid_d]) * 100.0) if np.any(valid_d) else None
    return sanitize_for_json({"mae": mae, "rmse": rmse, "mse": mse, "r2": r2, "mape": mape_val, "smape": smape})


def train_time_series_suite(
    df: pd.DataFrame,
    time_column: str,
    target_column: str,
    algorithms: list[dict[str, Any]],
    primary_metric: str = "rmse",
    preprocessing_cfg: dict[str, Any] | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chronological train/test forecasting with ARIMA, SARIMA, ETS, Prophet & ML Lags."""
    work = df[[time_column, target_column]].copy()
    work[time_column] = pd.to_datetime(work[time_column], errors="coerce")
    work[target_column] = pd.to_numeric(work[target_column], errors="coerce")
    work = work.dropna(subset=[time_column, target_column]).sort_values(time_column).reset_index(drop=True)

    # Aggregate duplicates at identical timestamps cleanly by mean
    if work[time_column].duplicated().any():
        work = work.groupby(time_column, as_index=False)[target_column].mean().sort_values(time_column).reset_index(drop=True)

    n = len(work)
    if n < 20:
        raise ValueError(f"Time-series forecasting requires at least 20 valid chronological observations (found {n}).")

    test_horizon = max(6, min(int(n * 0.2), 60))
    train_df = work.iloc[: n - test_horizon].reset_index(drop=True)
    test_df = work.iloc[n - test_horizon :].reset_index(drop=True)

    y_train = train_df[target_column].to_numpy(dtype=float)
    y_test = test_df[target_column].to_numpy(dtype=float)
    test_dates = [d.isoformat() for d in test_df[time_column]]
    hist_tail = train_df.tail(40)
    hist_pts = [{"date": d.isoformat(), "actual": float(v)} for d, v in zip(hist_tail[time_column], hist_tail[target_column])]

    # Infer reasonable seasonal period if enough samples exist
    diffs = train_df[time_column].diff().dropna()
    med_hours = float(diffs.dt.total_seconds().median() / 3600.0) if len(diffs) > 0 else 24.0
    seasonal_period = 24 if med_hours <= 1.5 else (7 if med_hours <= 36 else 12)
    if len(y_train) < seasonal_period * 2 + 4:
        seasonal_period = 7 if len(y_train) >= 20 else 4

    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Forecasting with {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            preds: np.ndarray | None = None
            lower_ci: np.ndarray | None = None
            upper_ci: np.ndarray | None = None
            hyperparams: dict[str, Any] = {"horizon": test_horizon}
            fitted_artifact_obj: Any = None
            pros: list[str] = []
            cons: list[str] = []

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                if aid == "arima" and statsmodels_mod is not None:
                    from statsmodels.tsa.arima.model import ARIMA

                    model = ARIMA(y_train, order=(2, 1, 2)).fit()
                    fc = model.get_forecast(steps=test_horizon)
                    preds = np.asarray(fc.predicted_mean, dtype=float)
                    ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
                    lower_ci, upper_ci = ci[:, 0], ci[:, 1]
                    hyperparams.update({"order": [2, 1, 2], "aic": round(float(model.aic), 2)})
                    fitted_artifact_obj = model
                    pros = ["Classical autoregressive + moving-average baseline with exact prediction intervals", "Low overfitting risk on stationary/differenced univariate series"]
                    cons = ["Assumes linear autocorrelation structure without explicit multi-season harmonics"]

                elif aid == "sarima" and statsmodels_mod is not None:
                    from statsmodels.tsa.statespace.sarimax import SARIMAX

                    s_p = min(seasonal_period, max(2, len(y_train) // 3))
                    model = SARIMAX(y_train, order=(1, 1, 1), seasonal_order=(1, 0, 1, s_p), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                    fc = model.get_forecast(steps=test_horizon)
                    preds = np.asarray(fc.predicted_mean, dtype=float)
                    ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
                    lower_ci, upper_ci = ci[:, 0], ci[:, 1]
                    hyperparams.update({"order": [1, 1, 1], "seasonal_order": [1, 0, 1, s_p], "aic": round(float(model.aic), 2)})
                    fitted_artifact_obj = model
                    pros = ["Models recurring periodic cycles + autoregressive trend simultaneously", "Analytic 95% confidence bands"]
                    cons = ["Slower state-space estimation on large seasonal periods"]

                elif aid == "exponential_smoothing" and statsmodels_mod is not None:
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing

                    use_seasonal = len(y_train) >= seasonal_period * 2 + 2
                    hw = ExponentialSmoothing(
                        y_train,
                        trend="add",
                        seasonal="add" if use_seasonal else None,
                        seasonal_periods=seasonal_period if use_seasonal else None,
                        initialization_method="estimated",
                    ).fit()
                    preds = np.asarray(hw.forecast(test_horizon), dtype=float)
                    resid_std = float(np.std(hw.resid))
                    lower_ci = preds - 1.96 * resid_std
                    upper_ci = preds + 1.96 * resid_std
                    hyperparams.update({"trend": "additive", "seasonal_period": seasonal_period if use_seasonal else None})
                    fitted_artifact_obj = hw
                    pros = ["Fast state-space level/trend/seasonal smoothing", "Resilient to short univariate series"]
                    cons = ["Additive trend decays poorly on abrupt structural regime shifts"]

                elif aid == "prophet" and prophet_mod is not None:
                    from prophet import Prophet

                    p_df = pd.DataFrame({"ds": train_df[time_column], "y": train_df[target_column]})
                    m = Prophet(daily_seasonality="auto", weekly_seasonality="auto", yearly_seasonality="auto")
                    m.fit(p_df)
                    future = pd.DataFrame({"ds": test_df[time_column]})
                    fc = m.predict(future)
                    preds = fc["yhat"].to_numpy(dtype=float)
                    lower_ci = fc["yhat_lower"].to_numpy(dtype=float)
                    upper_ci = fc["yhat_upper"].to_numpy(dtype=float)
                    hyperparams.update({"seasonality_mode": "additive"})
                    fitted_artifact_obj = m
                    pros = ["Decomposes piecewise linear trend + Fourier seasonalities + missing timestamps naturally", "Built-in uncertainty interval estimation"]
                    cons = ["Slower fit than Ridge/ETS; linear trend can overshoot steep short horizons"]

                elif aid == "ml_lag_forecasting":
                    max_lag = min(7, max(3, len(y_train) // 5))
                    X_tr_lag, y_tr_lag = _build_lag_features(y_train, train_df[time_column], max_lag=max_lag)
                    if lgb_mod is not None:
                        reg = lgb_mod.LGBMRegressor(n_estimators=100, learning_rate=0.06, random_state=42, n_jobs=1, verbose=-1)
                        hyperparams["backbone"] = "LightGBM Lag Regressor"
                    else:
                        reg = Ridge(alpha=1.0, random_state=42)
                        hyperparams["backbone"] = "Ridge Lag Regressor"
                    reg.fit(X_tr_lag, y_tr_lag)
                    # Causal recursive forecasting over test horizon
                    history = list(y_train)
                    rec_preds = []
                    for h_i in range(test_horizon):
                        win = np.asarray(history[-max_lag:], dtype=float)
                        lags = list(win[::-1])
                        dt = test_df[time_column].iloc[h_i]
                        x_row = np.asarray([lags + [float(np.mean(win)), float(np.std(win)), float(dt.month), float(dt.dayofweek), float(dt.dayofyear)]], dtype=float)
                        yhat = float(reg.predict(x_row)[0])
                        rec_preds.append(yhat)
                        history.append(yhat)
                    preds = np.asarray(rec_preds, dtype=float)
                    resid_std = float(np.std(y_tr_lag - reg.predict(X_tr_lag)))
                    lower_ci = preds - 1.96 * resid_std
                    upper_ci = preds + 1.96 * resid_std
                    hyperparams["lags"] = max_lag
                    fitted_artifact_obj = {"regressor": reg, "max_lag": max_lag, "tail": y_train[-max_lag:].tolist()}
                    pros = ["Captures non-linear lag + calendar day-of-week/season interactions", "Generalizes flexibly when series exhibits threshold behavior"]
                    cons = ["Multi-step recursive errors compound if long horizons lack exogenous drivers"]

            if preds is None:
                continue

            metrics = _ts_metrics(y_test, preds)
            primary_val, _ = extract_primary_score(metrics, "time_series", primary_metric)
            forecast_pts = [
                {
                    "date": test_dates[i],
                    "actual": float(y_test[i]),
                    "predicted": float(preds[i]),
                    "lower": float(lower_ci[i]) if lower_ci is not None else None,
                    "upper": float(upper_ci[i]) if upper_ci is not None else None,
                }
                for i in range(test_horizon)
            ]

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo["family"],
                    "interpretable": bool(algo.get("interpretable", False)),
                    "primaryMetric": primary_metric,
                    "validationScore": round(primary_val, 4),
                    "testScore": round(primary_val, 4),
                    "cvMean": None,
                    "cvStd": None,
                    "cvScores": [],
                    "metrics": metrics,
                    "charts": {
                        "forecastPlot": {
                            "history": hist_pts,
                            "forecast": forecast_pts,
                        },
                        "residualPlot": [
                            {"predicted": float(preds[i]), "residual": float(y_test[i] - preds[i])}
                            for i in range(test_horizon)
                        ],
                    },
                    "featureImportance": [],
                    "explainability": {
                        "supported": False,
                        "method": "Temporal Horizon Residual Audit",
                        "narrative": f"Chronological out-of-sample forecast over {test_horizon} future steps yielded RMSE={metrics['rmse']} and MAE={metrics['mae']}.",
                        "globalShap": [],
                        "individualExplanations": [],
                        "permutationImportance": [],
                    },
                    "hyperparameters": hyperparams,
                    "trainingDurationMs": int((time.time() - t0) * 1000),
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": fitted_artifact_obj,
                    "_labelEncoder": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML TimeSeries Warning] {aid} skipped due to error: {exc}")

    meta = sanitize_for_json(
        {
            "splitStrategy": f"Chronological Temporal Split (Train={len(y_train)}, Untouched Future Test={test_horizon})",
            "cvStrategy": "Chronological Out-of-Sample Forecast Horizon",
            "trainSize": len(y_train),
            "testSize": test_horizon,
            "timeColumn": time_column,
            "targetColumn": target_column,
            "seasonalPeriod": seasonal_period,
        }
    )
    return results, meta
