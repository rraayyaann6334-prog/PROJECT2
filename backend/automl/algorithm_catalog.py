"""Single-source 13-category ML Algorithm Catalog loader & query helpers."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

_CATALOG_PATH = os.path.join(os.path.dirname(__file__), "algorithms_catalog.json")


@lru_cache(maxsize=1)
def load_algorithm_catalog() -> dict[str, Any]:
    """Load canonical 13-category ML algorithm definitions from JSON."""
    with open(_CATALOG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_algorithm_categories() -> list[dict[str, Any]]:
    return list(load_algorithm_catalog().get("categories", []))


def get_all_algorithms() -> list[dict[str, Any]]:
    return list(load_algorithm_catalog().get("algorithms", []))


def get_algorithms_for_problem(problem_type: str) -> list[dict[str, Any]]:
    """Return catalog algorithms supporting the given problem type (plus backward aliases)."""
    norm_problem = "time_series" if problem_type == "forecasting" else problem_type
    return [
        algo
        for algo in get_all_algorithms()
        if norm_problem in algo.get("supportedProblems", [])
    ]


def get_algorithm_by_id(algo_id: str) -> dict[str, Any] | None:
    if algo_id == "ml_lag_forecasting":
        algo_id = "ts_gradient_boosting"
    elif algo_id == "hierarchical_clustering":
        algo_id = "agglomerative_clustering"
    for algo in get_all_algorithms():
        if algo["id"] == algo_id:
            return algo
    return None
