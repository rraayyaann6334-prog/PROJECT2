"""CLI JSON runner invoked cleanly by Next.js API routes and automated test suites."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\..*")

# Prevent OpenMP/Accelerate thread contention & segfaults when mixing Torch, XGBoost & LightGBM on macOS arm64
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Ensure project root is importable regardless of cwd
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.api.automl_routes import run_automl_training_endpoint
from backend.api.dataset_routes import analyze_dataset_endpoint
from backend.api.model_routes import predict_model_endpoint
from backend.automl.capabilities import detect_capabilities, dumps_safe


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchMate AutoML Backend Runner")
    parser.add_argument("action", choices=["capabilities", "analyze", "train", "predict"])
    parser.add_argument("--input", required=False, help="Path to JSON payload")
    parser.add_argument("--output", required=False, help="Optional output file path")
    args = parser.parse_args()

    payload = {}
    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    if args.action == "capabilities":
        result = detect_capabilities()
    elif args.action == "analyze":
        result = analyze_dataset_endpoint(payload)
    elif args.action == "train":
        result = run_automl_training_endpoint(payload)
    elif args.action == "predict":
        result = predict_model_endpoint(payload)
    else:
        raise ValueError(f"Unknown action: {args.action}")

    serialized = dumps_safe(result)
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(serialized)
    else:
        sys.stdout.write(serialized)

    if isinstance(result, dict) and result.get("status") == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
