"""Versioned safe joblib serialization & inference loader for trained AutoML models."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .capabilities import sanitize_for_json
from .dataset_profiler import load_dataset
from .preprocessing import expand_datetime_columns


def save_model_artifact(
    artifact_dir: str,
    artifact_id: str,
    version: int,
    pipeline_obj: Any,
    metadata: dict[str, Any],
) -> str:
    """Persist fitted preprocessing pipeline + estimator + label encoder securely via joblib."""
    os.makedirs(artifact_dir, exist_ok=True)
    file_path = os.path.join(artifact_dir, f"{artifact_id}_v{version}.joblib")
    bundle = {
        "schemaVersion": "2.0.0",
        "artifactId": artifact_id,
        "version": version,
        "pipeline": pipeline_obj,
        "metadata": sanitize_for_json(metadata),
    }
    joblib.dump(bundle, file_path, compress=3)
    return file_path


def _align_features_for_inference(df: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    """Apply the exact deterministic feature/datetime alignment expected by saved pipelines."""
    work = df.copy()
    dt_cols = metadata.get("datetimeColumns", [])
    if dt_cols:
        present_dt = [c for c in dt_cols if c in work.columns]
        if present_dt:
            work, _ = expand_datetime_columns(work, present_dt)

    expected_cols: list[str] = metadata.get("inputColumns", [])
    num_cols = set(metadata.get("numericFeatures", []))
    for col in expected_cols:
        if col not in work.columns:
            work[col] = np.nan
        if col in num_cols:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = work[col].astype(object)
    return work[expected_cols]


def predict_from_artifact(
    artifact_path: str,
    records: list[dict[str, Any]] | None = None,
    input_file_path: str | None = None,
    output_csv_path: str | None = None,
    horizon_steps: int = 12,
) -> dict[str, Any]:
    """Run batch or single-row inference using a versioned serialized AutoML artifact."""
    if not os.path.exists(artifact_path):
        raise FileNotFoundError(f"Saved model artifact not found: {artifact_path}")

    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    meta = bundle["metadata"]
    task_type = meta.get("taskType", "classification")
    algo = meta.get("algorithm", "")
    class_labels = meta.get("classLabels") or []

    # Time-series forecasting uses future horizon inference directly if no future dates table provided
    if task_type == "time_series":
        steps = max(1, min(180, int(horizon_steps)))
        if isinstance(pipeline, dict) and "regressor" in pipeline:
            reg = pipeline["regressor"]
            max_lag = int(pipeline["max_lag"])
            history = list(pipeline["tail"])
            preds = []
            for h in range(steps):
                win = np.asarray(history[-max_lag:], dtype=float)
                lags = list(win[::-1])
                expected_n = getattr(reg, "n_features_in_", len(lags) + 5)
                if expected_n == len(lags):
                    x_row = np.asarray([lags], dtype=float)
                else:
                    x_row = np.asarray([lags + [float(np.mean(win)), float(np.std(win)), 1.0, float(h % 7), float((h % 365) + 1)]], dtype=float)
                yhat = float(reg.predict(x_row)[0])
                preds.append({"step": h + 1, "prediction": round(yhat, 4)})
                history.append(yhat)
        elif hasattr(pipeline, "forecast"):
            vals = np.asarray(pipeline.forecast(steps), dtype=float)
            preds = [{"step": i + 1, "prediction": round(float(v), 4)} for i, v in enumerate(vals)]
        elif hasattr(pipeline, "get_forecast"):
            vals = np.asarray(pipeline.get_forecast(steps=steps).predicted_mean, dtype=float)
            preds = [{"step": i + 1, "prediction": round(float(v), 4)} for i, v in enumerate(vals)]
        elif hasattr(pipeline, "make_future_dataframe"):
            fut = pipeline.make_future_dataframe(periods=steps, include_history=False)
            fc = pipeline.predict(fut)
            preds = [
                {
                    "step": i + 1,
                    "date": str(fc["ds"].iloc[i]),
                    "prediction": round(float(fc["yhat"].iloc[i]), 4),
                }
                for i in range(len(fc))
            ]
        else:
            raise ValueError(f"Time-series artifact '{algo}' does not expose a forecast interface.")

        if output_csv_path:
            pd.DataFrame(preds).to_csv(output_csv_path, index=False)
        return sanitize_for_json(
            {
                "taskType": task_type,
                "algorithm": algo,
                "rowCount": len(preds),
                "predictions": preds,
                "outputCsvPath": output_csv_path,
            }
        )

    if input_file_path:
        raw_df = load_dataset(input_file_path)
    elif records:
        raw_df = pd.DataFrame(records)
    else:
        raise ValueError("Provide either 'records' or 'inputFilePath' for prediction.")

    X_aligned = _align_features_for_inference(raw_df, meta)
    out_df = raw_df.copy()

    if task_type == "classification":
        raw_preds = pipeline.predict(X_aligned)
        decoded = [class_labels[int(p)] if int(p) < len(class_labels) else str(p) for p in raw_preds]
        probs = pipeline.predict_proba(X_aligned) if hasattr(pipeline, "predict_proba") else None
        out_df["predicted_class"] = decoded
        if probs is not None:
            out_df["prediction_confidence"] = np.round(np.max(probs, axis=1), 4)
        pred_items = []
        for idx in range(min(200, len(decoded))):
            item: dict[str, Any] = {
                "row": idx + 1,
                "prediction": decoded[idx],
                "confidence": round(float(np.max(probs[idx])), 4) if probs is not None else None,
            }
            if probs is not None and class_labels:
                item["probabilities"] = {
                    str(class_labels[c_i]): round(float(probs[idx, c_i]), 4)
                    for c_i in range(min(len(class_labels), probs.shape[1]))
                }
            pred_items.append(item)
    elif task_type == "regression":
        preds = np.asarray(pipeline.predict(X_aligned), dtype=float)
        out_df["predicted_value"] = np.round(preds, 4)
        pred_items = [{"row": i + 1, "prediction": round(float(v), 4)} for i, v in enumerate(preds[:200])]
    elif task_type == "clustering":
        if hasattr(pipeline.named_steps["model"], "predict"):
            labels = pipeline.predict(X_aligned)
        else:
            # Transductive estimators (Agglomerative / DBSCAN) use transformed nearest neighbor lookup from stored train points if unavailable -> error clearly
            raise ValueError(f"Algorithm '{algo}' is transductive and does not support out-of-sample predict(); use K-Means or GMM for live deployment.")
        out_df["predicted_cluster"] = [f"Cluster {int(l)}" for l in labels]
        pred_items = [{"row": i + 1, "prediction": f"Cluster {int(l)}"} for i, l in enumerate(labels[:200])]
    elif task_type == "anomaly_detection":
        raw_p = pipeline.predict(X_aligned)
        flags = ["Anomaly" if int(v) == -1 else "Normal" for v in raw_p]
        scores = -pipeline.decision_function(X_aligned) if hasattr(pipeline, "decision_function") else np.zeros(len(raw_p))
        out_df["anomaly_flag"] = flags
        out_df["anomaly_score"] = np.round(scores, 4)
        pred_items = [
            {"row": i + 1, "prediction": flags[i], "anomalyScore": round(float(scores[i]), 4)}
            for i in range(min(200, len(flags)))
        ]
    elif task_type == "dimensionality_reduction":
        if not hasattr(pipeline.named_steps["model"], "transform"):
            raise ValueError(f"Algorithm '{algo}' (e.g. t-SNE) does not support new-sample projection; use PCA or UMAP.")
        coords = pipeline.transform(X_aligned)
        out_df["component_1"] = np.round(coords[:, 0], 4)
        if coords.shape[1] > 1:
            out_df["component_2"] = np.round(coords[:, 1], 4)
        pred_items = [
            {"row": i + 1, "prediction": f"({coords[i, 0]:.3f}, {coords[i, 1] if coords.shape[1] > 1 else 0.0:.3f})"}
            for i in range(min(200, len(coords)))
        ]
    elif task_type == "association_rule_mining":
        rules = pipeline.get("rules", []) if isinstance(pipeline, dict) else []
        return sanitize_for_json(
            {
                "taskType": task_type,
                "algorithm": algo,
                "rowCount": len(rules),
                "predictions": [
                    {"row": i + 1, "prediction": r.get("ruleLabel"), "confidence": r.get("confidence"), "lift": r.get("lift")}
                    for i, r in enumerate(rules[:200])
                ],
                "outputCsvPath": output_csv_path,
            }
        )
    else:
        raise ValueError(f"Unsupported taskType: {task_type}")

    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        out_df.to_csv(output_csv_path, index=False)

    return sanitize_for_json(
        {
            "taskType": task_type,
            "algorithm": algo,
            "rowCount": len(raw_df),
            "predictions": pred_items,
            "outputCsvPath": output_csv_path,
        }
    )
