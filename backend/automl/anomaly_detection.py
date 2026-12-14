"""Anomaly Detection trainer (Isolation Forest, LOF, One-Class SVM, Elliptic Envelope, PyTorch Autoencoder)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from .capabilities import sanitize_for_json, try_import
from .deep_learning import TorchAutoencoder
from .model_evaluation import evaluate_anomaly, extract_primary_score
from .preprocessing import build_preprocessor

torch_mod, _, _ = try_import("torch")


def _infer_binary_ground_truth(y_raw: pd.Series | None) -> tuple[np.ndarray | None, float]:
    """Convert optional minority class label into 1=anomaly / 0=normal."""
    if y_raw is None:
        return None, 0.05
    vc = y_raw.dropna().astype(str).value_counts()
    if len(vc) < 2:
        return None, 0.05
    minority_label = str(vc.index[-1])
    y_bin = (y_raw.astype(str) == minority_label).astype(int).to_numpy()
    rate = float(np.mean(y_bin))
    return y_bin, max(0.005, min(0.25, rate))


def train_anomaly_suite(
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithms: list[dict[str, Any]],
    y_raw: pd.Series | None = None,
    primary_metric: str = "pr_auc",
    preprocessing_cfg: dict[str, Any] | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train anomaly detectors, evaluating supervised metrics if labels exist else score contrast."""
    cfg = preprocessing_cfg or {}
    manual_map: dict[str, dict[str, Any]] = cfg.get("manualHyperparameters") or {}
    y_bin, inferred_contam = _infer_binary_ground_truth(y_raw)
    base_contam = float(cfg.get("contamination", inferred_contam))
    base_contam = max(0.005, min(0.3, base_contam))

    pre = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=True,
        use_robust_scaler=(cfg.get("scalerStrategy") == "robust"),
        clip_outliers=False,
    )
    X_scaled = pre.fit_transform(X)
    feat_names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else list(X.columns)

    results: list[dict[str, Any]] = []
    total_algos = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total_algos) * 40), f"Fitting {algo['name']} ({idx + 1}/{total_algos})")
        t0 = time.time()
        try:
            mp = manual_map.get(aid, {})
            contam = max(0.005, min(0.35, float(mp.get("contamination", base_contam))))
            hyperparams: dict[str, Any] = {"contamination": round(contam, 4)}
            est: Any = None

            if aid == "isolation_forest":
                n_est = int(mp.get("n_estimators", 150))
                est = IsolationForest(n_estimators=n_est, contamination=contam, random_state=42, n_jobs=1)
                preds = est.fit_predict(X_scaled)
                anom_scores = -est.decision_function(X_scaled)
                hyperparams["n_estimators"] = n_est
                pros = ["Linear/sublinear O(N log N) random tree isolation", "Requires no distance scaling assumptions"]
                cons = ["Axis-aligned random cuts dilute subtle correlated subspace anomalies"]
            elif aid == "local_outlier_factor":
                n_nbrs = int(mp.get("n_neighbors", max(5, min(25, len(X_scaled) // 4))))
                n_nbrs = max(2, min(n_nbrs, max(2, len(X_scaled) - 1)))
                est = LocalOutlierFactor(n_neighbors=n_nbrs, contamination=contam, novelty=True)
                est.fit(X_scaled)
                preds = est.predict(X_scaled)
                anom_scores = -est.decision_function(X_scaled)
                hyperparams["n_neighbors"] = n_nbrs
                pros = ["Detects local density pockets missed by global thresholds", "novelty=True supports new unseen sample prediction"]
                cons = ["Pairwise neighbor search slower on very large N"]
            elif aid == "one_class_svm":
                nu = max(0.01, min(0.45, float(mp.get("nu", contam))))
                est = OneClassSVM(kernel="rbf", nu=nu, gamma="scale")
                preds = est.fit_predict(X_scaled)
                anom_scores = -est.decision_function(X_scaled)
                hyperparams["nu"] = round(nu, 4)
                pros = ["Smooth non-linear RBF enclosing boundary around normal manifold", "Principled support vector margin"]
                cons = ["Sensitive to contamination parameter nu and kernel scaling"]
            elif aid == "elliptic_envelope":
                est = EllipticEnvelope(contamination=contam, random_state=42)
                preds = est.fit_predict(X_scaled)
                anom_scores = -est.decision_function(X_scaled)
                pros = ["Exact MCD Mahalanobis ellipse captures correlated multivariate tail shifts"]
                cons = ["Assumes predominantly unimodal Gaussian feature cloud"]
            elif aid == "autoencoder_anomaly" and torch_mod is not None:
                ep = int(mp.get("epochs", 40))
                est = TorchAutoencoder(contamination=contam, epochs=ep, random_state=42)
                est.fit(X_scaled)
                preds = est.predict(X_scaled)
                anom_scores = -est.decision_function(X_scaled)
                hyperparams["epochs"] = ep
                pros = ["Captures complex multi-feature non-linear correlations via PyTorch bottleneck", "Flags records violating learned joint manifold structure"]
                cons = ["Requires standardized continuous inputs & N >= 60"]
            else:
                continue

            is_anom = (preds == -1).astype(int)
            metrics, charts = evaluate_anomaly(X_scaled, is_anom, anom_scores, y_true_binary=y_bin)
            eff_metric = primary_metric if y_bin is not None else "silhouette"
            primary_val, _ = extract_primary_score(metrics, "anomaly_detection", eff_metric)
            pipe = Pipeline([("preprocessor", pre), ("model", est)])

            norm_mask = is_anom == 0
            anom_mask = is_anom == 1
            feat_drivers: list[dict[str, Any]] = []
            if np.any(anom_mask) and np.any(norm_mask):
                diffs = np.abs(np.mean(X_scaled[anom_mask], axis=0) - np.mean(X_scaled[norm_mask], axis=0))
                tot_d = float(np.sum(diffs))
                for fidx, fname in enumerate(feat_names[:20]):
                    feat_drivers.append({"feature": fname, "importance": round(float(diffs[fidx] / tot_d) if tot_d > 1e-12 else 0.0, 4)})
                feat_drivers.sort(key=lambda x: x["importance"], reverse=True)

            explain = {
                "supported": False,
                "method": "Anomaly-vs-Normal Mean Shift Contrast",
                "narrative": (
                    f"{algo['name']} flagged {metrics['anomalyCount']} anomalies ({metrics['anomalyRate'] * 100:.2f}%)."
                    + (f" Ground-truth evaluation against rare class achieved PR-AUC={metrics.get('prAuc', 'N/A')}." if y_bin is not None else "")
                ),
                "globalShap": [],
                "individualExplanations": [],
                "permutationImportance": feat_drivers,
            }

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo.get("category") or algo.get("family", "Anomaly Detection"),
                    "interpretable": False,
                    "primaryMetric": eff_metric,
                    "validationScore": round(primary_val, 4),
                    "testScore": round(primary_val, 4),
                    "cvMean": None,
                    "cvStd": None,
                    "cvScores": [],
                    "metrics": metrics,
                    "charts": charts,
                    "featureImportance": feat_drivers,
                    "explainability": explain,
                    "hyperparameters": hyperparams,
                    "trainingDurationMs": int((time.time() - t0) * 1000),
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": pipe,
                    "_labelEncoder": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML Anomaly Warning] {aid} skipped due to error: {exc}")

    meta = sanitize_for_json(
        {
            "splitStrategy": "Unsupervised Anomaly Detection (Outlier clipping disabled automatically)",
            "cvStrategy": "Ground-Truth PR-AUC / ROC-AUC" if y_bin is not None else "Score Separation Contrast",
            "trainSize": len(X_scaled),
            "testSize": len(X_scaled),
            "contaminationUsed": round(base_contam, 4),
            "groundTruthEvaluated": y_bin is not None,
        }
    )
    return results, meta
