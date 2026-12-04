"""Saved model single-sample and batch CSV prediction API handlers."""

from __future__ import annotations

from typing import Any

from backend.automl.model_registry import predict_from_artifact


def predict_model_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
    """Run live single-row or batch CSV inference from a saved versioned .joblib artifact."""
    artifact_path = str(payload.get("artifactPath", ""))
    records = payload.get("records")
    input_file_path = payload.get("inputFilePath")
    output_csv_path = payload.get("outputCsvPath")
    horizon_steps = int(payload.get("horizonSteps", 12))

    return predict_from_artifact(
        artifact_path=artifact_path,
        records=records,
        input_file_path=input_file_path,
        output_csv_path=output_csv_path,
        horizon_steps=horizon_steps,
    )
