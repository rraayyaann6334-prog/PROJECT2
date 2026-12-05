"""AutoML end-to-end training & orchestration pipeline."""

from __future__ import annotations

import json
import os
import traceback
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.automl.anomaly_detection import train_anomaly_suite
from backend.automl.association_rules import train_association_rule_suite
from backend.automl.capabilities import dumps_safe, sanitize_for_json
from backend.automl.classification import train_classification_suite
from backend.automl.clustering import train_clustering_suite
from backend.automl.dataset_profiler import load_dataset, profile_dataset
from backend.automl.dimensionality_reduction import train_dim_reduction_suite
from backend.automl.experiment_tracker import log_experiment_optional
from backend.automl.model_evaluation import select_best_model_recommendation
from backend.automl.model_registry import save_model_artifact
from backend.automl.preprocessing import prepare_feature_frame
from backend.automl.recommendation_engine import recommend_algorithms
from backend.automl.regression import train_regression_suite
from backend.automl.report_generator import generate_automl_scientific_report
from backend.automl.task_detector import detect_ml_tasks
from backend.automl.time_series import train_time_series_suite


def _write_progress(progress_file: str | None, payload: dict[str, Any]) -> None:
    if not progress_file:
        return
    os.makedirs(os.path.dirname(progress_file), exist_ok=True)
    tmp_path = f"{progress_file}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(dumps_safe(payload))
    os.replace(tmp_path, progress_file)


def run_automl_training_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute full AutoML training pipeline with live stage reporting and model serialization."""
    job_id = str(payload.get("jobId") or uuid.uuid4())
    progress_file = payload.get("progressFile")
    artifact_dir = str(payload.get("artifactDir") or "/tmp/researchmate-automl/models")
    file_path = str(payload.get("filePath", ""))
    file_type = payload.get("fileType")
    dataset_name = str(payload.get("datasetName") or "Dataset")
    research_objective = str(payload.get("researchObjective", ""))
    task_override = payload.get("taskOverride") or None
    target_override = payload.get("targetOverride") or None
    time_column_override = payload.get("timeColumn") or None
    group_column_override = payload.get("groupColumn") or None
    primary_metric_override = payload.get("primaryMetric") or None
    compute_budget = str(payload.get("computeBudget", "balanced"))
    selected_algorithms = payload.get("selectedAlgorithms") or None
    selected_features = payload.get("selectedFeatures") or None

    pre_opts = payload.get("preprocessingOptions") or {}
    handle_duplicates = bool(pre_opts.get("handleDuplicates", True))
    handle_outliers = bool(pre_opts.get("handleOutliers", True))
    enable_feature_selection = bool(pre_opts.get("featureSelection", False))
    enable_smote = pre_opts.get("enableSmote", None)
    k_folds = int(pre_opts.get("kFolds", 5))
    optuna_trials = int(pre_opts.get("optunaTrials", 6 if compute_budget != "fast" else 3))
    max_time_per_model = int(pre_opts.get("maxTimePerModelSec", 20))
    n_clusters = pre_opts.get("nClusters")
    manual_hyperparams = payload.get("manualHyperparameters") or pre_opts.get("manualHyperparameters") or {}
    validation_strategy = str(payload.get("validationStrategy") or pre_opts.get("validationStrategy") or "auto")
    training_mode = str(payload.get("trainingMode") or ("manual" if selected_algorithms else "auto"))

    def progress_cb(pct: int, stage: str, status: str = "running") -> None:
        _write_progress(
            progress_file,
            {
                "jobId": job_id,
                "status": status,
                "progressPct": pct,
                "currentStage": stage,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            },
        )

    try:
        progress_cb(10, "Profiling dataset quality, distributions & leakage risks")
        df = load_dataset(file_path, file_type)
        profile = profile_dataset(file_path, file_type, target_column=target_override)

        progress_cb(22, "Detecting appropriate ML task & evaluation metrics")
        task_detection = detect_ml_tasks(
            profile=profile,
            research_objective=research_objective,
            task_override=task_override,
            target_override=target_override,
        )
        task_type = task_detection["detectedTask"]
        target_col = target_override if target_override is not None else task_detection.get("recommendedTarget")
        primary_metric = primary_metric_override or task_detection.get("recommendedPrimaryMetric") or "accuracy"

        progress_cb(32, f"Selecting suitable {task_type.replace('_', ' ')} algorithms")
        algo_rec = recommend_algorithms(
            profile=profile,
            task_type=task_type,
            research_objective=research_objective,
            compute_budget=compute_budget,
            selected_algorithms=selected_algorithms,
        )
        chosen_algos = algo_rec["recommended"]
        if not chosen_algos:
            chosen_algos = algo_rec["allSuitable"][:3]
        if not chosen_algos:
            raise ValueError(f"No suitable algorithms available for task '{task_type}'.")

        progress_cb(38, "Constructing leakage-free preprocessing pipeline")
        group_series = df[group_column_override] if (group_column_override and group_column_override in df.columns) else None
        X_clean, y_clean, pre_plan = prepare_feature_frame(
            df=df,
            profile=profile,
            task_type=task_type,
            target_column=target_col,
            feature_columns=selected_features,
            handle_duplicates=handle_duplicates,
            handle_outliers=handle_outliers,
            enable_feature_selection=enable_feature_selection,
        )

        train_cfg = {
            **pre_plan,
            "kFolds": k_folds,
            "optunaTrials": 1 if manual_hyperparams else optuna_trials,
            "maxTimePerModelSec": max_time_per_model,
            "enableSmote": enable_smote if enable_smote is not None else bool(profile.get("imbalance", {}).get("isImbalanced", False)),
            "flamlBudgetSec": 5 if compute_budget != "fast" else 3,
            "manualHyperparameters": manual_hyperparams,
            "validationStrategy": validation_strategy,
            "trainingMode": training_mode,
            **({"nClusters": int(n_clusters)} if n_clusters else {}),
        }

        if task_type == "classification":
            if y_clean is None:
                raise ValueError("Classification requires a valid target column.")
            trained_models, split_meta = train_classification_suite(
                X=X_clean,
                y_raw=y_clean,
                numeric_features=pre_plan["numericFeatures"],
                categorical_features=pre_plan["categoricalFeatures"],
                algorithms=chosen_algos,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                group_series=group_series,
                progress_cb=progress_cb,
            )
        elif task_type == "regression":
            if y_clean is None:
                raise ValueError("Regression requires a valid numerical target column.")
            trained_models, split_meta = train_regression_suite(
                X=X_clean,
                y_raw=y_clean,
                numeric_features=pre_plan["numericFeatures"],
                categorical_features=pre_plan["categoricalFeatures"],
                algorithms=chosen_algos,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                group_series=group_series,
                progress_cb=progress_cb,
            )
        elif task_type == "clustering":
            trained_models, split_meta = train_clustering_suite(
                X=X_clean,
                numeric_features=pre_plan["numericFeatures"],
                categorical_features=pre_plan["categoricalFeatures"],
                algorithms=chosen_algos,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                progress_cb=progress_cb,
            )
        elif task_type == "anomaly_detection":
            trained_models, split_meta = train_anomaly_suite(
                X=X_clean,
                numeric_features=pre_plan["numericFeatures"],
                categorical_features=pre_plan["categoricalFeatures"],
                algorithms=chosen_algos,
                y_raw=y_clean,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                progress_cb=progress_cb,
            )
        elif task_type == "time_series":
            dt_col = time_column_override or task_detection.get("recommendedTimeColumn")
            if not dt_col or not target_col:
                raise ValueError("Time-series forecasting requires both a datetime column and a numeric target column.")
            trained_models, split_meta = train_time_series_suite(
                df=df,
                time_column=dt_col,
                target_column=target_col,
                algorithms=chosen_algos,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                progress_cb=progress_cb,
            )
        elif task_type == "dimensionality_reduction":
            trained_models, split_meta = train_dim_reduction_suite(
                X=X_clean,
                numeric_features=pre_plan["numericFeatures"],
                categorical_features=pre_plan["categoricalFeatures"],
                algorithms=chosen_algos,
                labels=y_clean,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                progress_cb=progress_cb,
            )
        elif task_type == "association_rule_mining":
            trained_models, split_meta = train_association_rule_suite(
                df=df,
                algorithms=chosen_algos,
                primary_metric=primary_metric,
                preprocessing_cfg=train_cfg,
                progress_cb=progress_cb,
            )
        else:
            raise ValueError(f"Unsupported taskType: {task_type}")

        if not trained_models:
            raise RuntimeError(f"All candidate estimators failed during {task_type} training.")

        progress_cb(88, "Comparing validation stability & selecting best recommended model")
        best_rec = select_best_model_recommendation(
            trained_results=trained_models,
            task_type=task_type,
            primary_metric=primary_metric,
            dataset_profile=profile,
        )

        progress_cb(94, "Serializing versioned pipelines & compiling scientific report")
        serializable_models: list[dict[str, Any]] = []
        input_cols = list(X_clean.columns)
        class_labels = split_meta.get("classLabels")

        for item in trained_models:
            artifact_id = f"{job_id}_{item['algorithm']}"
            pipe_obj = item.pop("_pipeline", None)
            item.pop("_labelEncoder", None)
            artifact_path = None
            if pipe_obj is not None:
                try:
                    artifact_path = save_model_artifact(
                        artifact_dir=artifact_dir,
                        artifact_id=artifact_id,
                        version=1,
                        pipeline_obj=pipe_obj,
                        metadata={
                            "artifactId": artifact_id,
                            "taskType": task_type,
                            "algorithm": item["algorithm"],
                            "algorithmLabel": item["algorithmLabel"],
                            "targetColumn": target_col,
                            "inputColumns": input_cols,
                            "numericFeatures": pre_plan["numericFeatures"],
                            "categoricalFeatures": pre_plan["categoricalFeatures"],
                            "datetimeColumns": profile.get("datetimeColumns", []),
                            "classLabels": class_labels,
                            "primaryMetric": primary_metric,
                        },
                    )
                except Exception as ser_exc:
                    print(f"[AutoML Serialize Warning] {artifact_id}: {ser_exc}")

            item["artifactId"] = artifact_id
            item["artifactFilePath"] = artifact_path
            item["isRecommended"] = (item["id"] == best_rec.get("recommendedModelId"))
            item["inputColumns"] = input_cols
            serializable_models.append(item)

        # Sort leaderboard cleanly by assigned rank
        serializable_models.sort(key=lambda m: m.get("rank", 999))

        report = generate_automl_scientific_report(
            dataset_name=dataset_name,
            research_objective=research_objective,
            profile=profile,
            task_detection=task_detection,
            preprocessing_plan=pre_plan,
            split_meta=split_meta,
            recommendation=best_rec,
            leaderboard=serializable_models,
        )

        tracking_status = log_experiment_optional(
            job_id=job_id,
            dataset_name=dataset_name,
            task_type=task_type,
            primary_metric=primary_metric,
            best_recommendation=best_rec,
            artifact_dir=artifact_dir,
        )

        final_result = sanitize_for_json(
            {
                "jobId": job_id,
                "status": "completed",
                "progressPct": 100,
                "currentStage": "AutoML pipeline completed cleanly",
                "trainingMode": training_mode,
                "taskType": task_type,
                "targetColumn": target_col,
                "primaryMetric": primary_metric,
                "profile": profile,
                "taskDetection": task_detection,
                "algorithmRecommendation": algo_rec,
                "preprocessingPlan": pre_plan,
                "splitMeta": split_meta,
                "bestRecommendation": best_rec,
                "leaderboard": serializable_models,
                "report": report,
                "experimentTracking": tracking_status,
                "completedAt": datetime.now(timezone.utc).isoformat(),
            }
        )
        _write_progress(progress_file, final_result)
        return final_result

    except Exception as exc:  # noqa: BLE001
        err_payload = {
            "jobId": job_id,
            "status": "failed",
            "progressPct": 100,
            "currentStage": "Failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "updatedAt": datetime.now(timezone.utc).isoformat(),
        }
        _write_progress(progress_file, err_payload)
        return err_payload
