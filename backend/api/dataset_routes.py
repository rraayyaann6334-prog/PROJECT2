"""Dataset profiling, task detection, and algorithm recommendation API handlers."""

from __future__ import annotations

from typing import Any

from backend.automl.capabilities import detect_capabilities, sanitize_for_json
from backend.automl.dataset_profiler import load_dataset, profile_dataset
from backend.automl.recommendation_engine import recommend_algorithms
from backend.automl.task_detector import detect_ml_tasks


def analyze_dataset_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
    """Run dataset profiling + ML task detection + intelligent algorithm recommendations."""
    file_path = str(payload.get("filePath", ""))
    file_type = payload.get("fileType")
    research_objective = str(payload.get("researchObjective", ""))
    task_override = payload.get("taskOverride") or None
    target_override = payload.get("targetOverride") or None
    compute_budget = str(payload.get("computeBudget", "balanced"))

    profile = profile_dataset(
        file_path=file_path,
        file_type=file_type,
        target_column=target_override,
    )
    task_detection = detect_ml_tasks(
        profile=profile,
        research_objective=research_objective,
        task_override=task_override,
        target_override=target_override,
    )
    active_task = task_detection["detectedTask"]
    recommendation = recommend_algorithms(
        profile=profile,
        task_type=active_task,
        research_objective=research_objective,
        compute_budget=compute_budget,
    )

    df_head = load_dataset(file_path, file_type).head(8)
    preview_rows = df_head.fillna("").to_dict(orient="records")

    return sanitize_for_json(
        {
            "capabilities": detect_capabilities(),
            "profile": profile,
            "taskDetection": task_detection,
            "algorithmRecommendation": recommendation,
            "previewRows": preview_rows,
        }
    )
