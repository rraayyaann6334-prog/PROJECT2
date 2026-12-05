"""Optional MLflow experiment tracking and DVC version manifest helpers with zero-crash fallbacks."""

from __future__ import annotations

import json
import os
from typing import Any

from .capabilities import sanitize_for_json, try_import


def log_experiment_optional(
    job_id: str,
    dataset_name: str,
    task_type: str,
    primary_metric: str,
    best_recommendation: dict[str, Any],
    artifact_dir: str,
) -> dict[str, Any]:
    """Log experiment metrics to MLflow when installed, plus write a DVC-compatible manifest."""
    status: dict[str, Any] = {"mlflowLogged": False, "dvcManifestPath": None}

    mlflow_mod, _, _ = try_import("mlflow")
    if mlflow_mod is not None:
        try:
            tracking_uri = os.path.join(os.path.dirname(artifact_dir), "mlruns")
            mlflow_mod.set_tracking_uri(f"file://{tracking_uri}")
            mlflow_mod.set_experiment(f"ResearchMate_{task_type}")
            with mlflow_mod.start_run(run_name=f"{dataset_name}_{job_id[:8]}"):
                mlflow_mod.log_params(
                    {
                        "dataset": dataset_name,
                        "task_type": task_type,
                        "recommended_algorithm": str(best_recommendation.get("recommendedAlgorithm", "")),
                    }
                )
                if best_recommendation.get("testScore") is not None:
                    mlflow_mod.log_metric(f"test_{primary_metric}", float(best_recommendation["testScore"]))
                if best_recommendation.get("validationScore") is not None:
                    mlflow_mod.log_metric(f"val_{primary_metric}", float(best_recommendation["validationScore"]))
            status["mlflowLogged"] = True
        except Exception:
            status["mlflowLogged"] = False

    # Write clean local DVC-style metadata lockfile beside artifacts (useful whether DVC CLI is installed or not)
    try:
        os.makedirs(artifact_dir, exist_ok=True)
        manifest_path = os.path.join(artifact_dir, f"{job_id}_experiment_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(
                sanitize_for_json(
                    {
                        "jobId": job_id,
                        "datasetName": dataset_name,
                        "taskType": task_type,
                        "primaryMetric": primary_metric,
                        "recommendedAlgorithm": best_recommendation.get("recommendedAlgorithm"),
                        "testScore": best_recommendation.get("testScore"),
                    }
                ),
                fh,
                indent=2,
            )
        status["dvcManifestPath"] = manifest_path
    except Exception:
        pass

    return status
