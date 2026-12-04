"""Automatic 13-Section Scientific AutoML Research Report Generator."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .capabilities import sanitize_for_json


def generate_automl_scientific_report(
    dataset_name: str,
    research_objective: str,
    profile: dict[str, Any],
    task_detection: dict[str, Any],
    preprocessing_plan: dict[str, Any],
    split_meta: dict[str, Any],
    recommendation: dict[str, Any],
    leaderboard: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble structured 13-section scientific AutoML report & clean Markdown manuscript."""
    task_type = task_detection.get("detectedTask", "unknown").replace("_", " ").title()
    target_col = task_detection.get("recommendedTarget") or "Unsupervised (No Target)"
    best_model = next((m for m in leaderboard if m.get("id") == recommendation.get("recommendedModelId")), leaderboard[0] if leaderboard else None)

    algo_list_str = ", ".join(m.get("algorithmLabel", m.get("algorithm", "")) for m in leaderboard) or "None"
    warnings_list = [w.get("message", "") for w in profile.get("warnings", [])]

    # Top explainability features
    top_features = []
    if best_model:
        shap_feats = (best_model.get("explainability") or {}).get("globalShap") or []
        if shap_feats:
            top_features = [f"{s['feature']} (mean |SHAP| = {s['meanAbsShap']})" for s in shap_feats[:5]]
        else:
            perm_feats = best_model.get("featureImportance") or []
            top_features = [f"{p['feature']} (rel. importance = {round(float(p['importance']) * 100, 1)}%)" for p in perm_feats[:5]]

    sections = [
        {
            "number": 1,
            "id": "research_objective",
            "title": "1. Research Objective & Analytical Scope",
            "content": research_objective.strip()
            or f"Automated scientific investigation of '{dataset_name}' targeting {task_type} ({target_col}) under leakage-free cross-validation.",
        },
        {
            "number": 2,
            "id": "dataset_description",
            "title": "2. Dataset Description & Exploratory Profile",
            "content": (
                f"The analyzed dataset '{dataset_name}' comprises N = {profile.get('rowCount')} observations across "
                f"{profile.get('columnCount')} variables ({profile.get('featureCounts', {}).get('numerical', 0)} numerical, "
                f"{profile.get('featureCounts', {}).get('categorical', 0)} categorical, "
                f"{profile.get('featureCounts', {}).get('binary', 0)} binary, "
                f"{profile.get('featureCounts', {}).get('datetime', 0)} datetime). "
                f"Overall missingness is {profile.get('overallMissingPct', 0)}% and duplicate rate is {profile.get('duplicatePct', 0)}%. "
                f"Automated quality score: {profile.get('qualityScore', 'N/A')}/100 ({profile.get('suitabilityLabel', '')})."
            ),
        },
        {
            "number": 3,
            "id": "dataset_preprocessing",
            "title": "3. Automated Data Preprocessing & Leakage Safeguards",
            "content": (
                f"{preprocessing_plan.get('leakagePrevention', '')} "
                f"Clean row count: {preprocessing_plan.get('cleanRows')} ({preprocessing_plan.get('duplicatesRemoved', 0)} exact duplicates removed). "
                f"Scaling strategy: {preprocessing_plan.get('scalerStrategy', 'standard')}; "
                f"outlier clipping: {preprocessing_plan.get('outlierClipping', False)}. "
                + " Actions executed: "
                + "; ".join(a.get("action", "") for a in preprocessing_plan.get("actions", []))
            ),
        },
        {
            "number": 4,
            "id": "machine_learning_task",
            "title": "4. Machine Learning Paradigm & Target Formulation",
            "content": (
                f"Selected ML task: {task_type}. Target column: '{target_col}'. "
                f"Primary optimization criterion: {recommendation.get('primaryMetric', 'N/A').upper()}. "
                + (
                    f"Target class imbalance ratio was {profile.get('imbalance', {}).get('imbalanceRatio')}:1."
                    if profile.get("imbalance", {}).get("isClassificationCandidate")
                    else ""
                )
            ),
        },
        {
            "number": 5,
            "id": "algorithms_selected",
            "title": "5. Algorithm Selection Rationale",
            "content": (
                f"Based on dataset dimensionality, feature types, imbalance, and sample count, the recommendation engine selected {len(leaderboard)} suitable candidate models: {algo_list_str}. Unsuitable algorithms (e.g., neural nets on tiny cohorts or O(N^2) kernels on large cohorts) were systematically excluded prior to training."
            ),
        },
        {
            "number": 6,
            "id": "training_methodology",
            "title": "6. Validation Strategy & Training Methodology",
            "content": (
                f"Partitioning scheme: {split_meta.get('splitStrategy', 'Standard split')}. "
                f"Cross-validation: {split_meta.get('cvStrategy', 'K-Fold CV')}. "
                f"Training partition size: {split_meta.get('trainSize', 'N/A')}; untouched test partition size: {split_meta.get('testSize', 'N/A')}."
            ),
        },
        {
            "number": 7,
            "id": "hyperparameters",
            "title": "7. Hyperparameter Optimization Configuration",
            "content": (
                f"Recommended model hyperparameters (Optuna TPE / domain configuration): {best_model.get('hyperparameters', {}) if best_model else {}}."
            ),
        },
        {
            "number": 8,
            "id": "evaluation_metrics",
            "title": "8. Quantitative Evaluation Metrics",
            "content": (
                f"Untouched holdout metrics for {recommendation.get('recommendedLabel', 'top model')}: {best_model.get('metrics', {}) if best_model else {}}."
            ),
        },
        {
            "number": 9,
            "id": "model_comparison",
            "title": "9. Multi-Model Benchmark Comparison",
            "content": " | ".join(
                f"#{m.get('rank', idx + 1)} {m.get('algorithmLabel')}: test={m.get('testScore')}, val={m.get('validationScore')}, time={m.get('trainingDurationMs')}ms"
                for idx, m in enumerate(leaderboard)
            ),
        },
        {
            "number": 10,
            "id": "best_model_recommendation",
            "title": "10. Recommended Model & Stability Assessment",
            "content": (
                f"{recommendation.get('reason', '')} Stability classification: {recommendation.get('stabilityLabel', 'N/A')}. "
                f"Advantages: {'; '.join(recommendation.get('advantages', []))}."
            ),
        },
        {
            "number": 11,
            "id": "feature_importance_explainability",
            "title": "11. Feature Importance & Explainable AI (XAI)",
            "content": (
                f"{(best_model.get('explainability') or {}).get('narrative', '') if best_model else ''} "
                + (f"Leading predictors: {'; '.join(top_features)}." if top_features else "")
            ),
        },
        {
            "number": 12,
            "id": "limitations_warnings",
            "title": "12. Limitations, Bias & Generalization Warnings",
            "content": " ".join(
                recommendation.get("limitations", []) + warnings_list[:4] + [recommendation.get("disclaimer", "")]
            ),
        },
        {
            "number": 13,
            "id": "conclusion",
            "title": "13. Scientific Conclusion & Next Steps",
            "content": (
                f"For '{dataset_name}' ({task_type}), {recommendation.get('recommendedLabel', 'the top model')} provides the best validated trade-off on {recommendation.get('primaryMetric', 'primary metric')}. The complete fitted Scikit-Learn/Python preprocessing pipeline has been serialized for reproducible inference and external cohort validation."
            ),
        },
    ]

    md_lines = [
        f"# ResearchMate AutoML Scientific Report — {dataset_name}",
        f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*",
        "",
    ]
    for sec in sections:
        md_lines.append(f"## {sec['title']}")
        md_lines.append(sec["content"])
        md_lines.append("")

    return sanitize_for_json(
        {
            "title": f"AutoML Scientific Report: {dataset_name}",
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "sections": sections,
            "markdown": "\n".join(md_lines),
        }
    )
