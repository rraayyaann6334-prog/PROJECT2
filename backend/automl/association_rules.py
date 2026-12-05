"""Association Rule Mining (Apriori, FP-Growth, Eclat) over transactional or discretized tabular datasets."""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .capabilities import sanitize_for_json
from .model_evaluation import extract_primary_score


def prepare_transactions(df: pd.DataFrame, max_items: int = 45) -> tuple[list[frozenset[str]], dict[str, Any]]:
    """Convert market baskets, binary indicator flags, or mixed tabular features into item transactions."""
    if len(df) == 0:
        return [], {"mode": "empty", "uniqueItems": 0}

    # Check if there is an explicit delimited basket/items string column
    basket_cols = [
        c for c in df.columns
        if any(tok in str(c).lower() for tok in ("item", "basket", "product", "transaction", "symptom", "tag"))
        and df[c].dropna().astype(str).str.contains(r"[,;|]").mean() > 0.2
    ]

    transactions: list[frozenset[str]] = []
    if basket_cols:
        bcol = basket_cols[0]
        for raw in df[bcol].fillna(""):
            tokens = {
                tok.strip()
                for part in str(raw).replace(";", ",").replace("|", ",").split(",")
                for tok in [part]
                if tok.strip()
            }
            if tokens:
                transactions.append(frozenset(tokens))
        mode = f"Delimited basket column '{bcol}'"
    else:
        # Check for pure binary item columns (0/1, True/False)
        cols = [c for c in df.columns if "id" not in str(c).lower() or df[c].nunique(dropna=True) < len(df) * 0.8][:18]
        bin_cols = [
            c for c in cols
            if df[c].dropna().nunique() <= 2
            and set(df[c].dropna().astype(str).str.lower().unique()).issubset({"0", "1", "true", "false", "yes", "no", "0.0", "1.0"})
        ]
        if len(bin_cols) >= 4:
            for _, row in df[bin_cols].iterrows():
                items = set()
                for c in bin_cols:
                    val = str(row[c]).strip().lower()
                    if val in {"1", "true", "yes", "1.0"}:
                        items.add(str(c))
                if items:
                    transactions.append(frozenset(items))
            mode = f"Binary item flags ({len(bin_cols)} attributes)"
        else:
            # Discretize mixed continuous/categorical tabular columns cleanly into Low/Mid/High tercile tokens
            col_tokens: dict[str, list[str | None]] = {}
            for col in cols[:10]:
                s = df[col]
                num = pd.to_numeric(s, errors="coerce")
                if num.notna().mean() > 0.7 and num.nunique(dropna=True) > 4:
                    try:
                        q33, q67 = float(num.quantile(0.333)), float(num.quantile(0.667))
                        col_tokens[col] = [
                            None if pd.isna(v) else (f"{col}=Low" if v <= q33 else (f"{col}=High" if v >= q67 else f"{col}=Mid"))
                            for v in num
                        ]
                    except Exception:
                        col_tokens[col] = [None] * len(df)
                elif s.dropna().nunique() <= 8:
                    col_tokens[col] = [None if pd.isna(v) else f"{col}={str(v).strip()}" for v in s]
            used_cols = list(col_tokens.keys())
            for r_i in range(len(df)):
                items = {col_tokens[c][r_i] for c in used_cols if col_tokens[c][r_i] is not None}
                if items:
                    transactions.append(frozenset(items))
            mode = f"Discretized tabular co-occurrence ({len(used_cols)} features)"

    # Cap vocabulary to top frequent items to avoid combinatorial hang on dense datasets
    item_counts: dict[str, int] = defaultdict(int)
    for tr in transactions:
        for it in tr:
            item_counts[it] += 1
    top_items = {k for k, _ in sorted(item_counts.items(), key=lambda kv: kv[1], reverse=True)[:max_items]}
    filtered = [tr & top_items for tr in transactions if (tr & top_items)]
    return filtered, {"mode": mode, "uniqueItems": len(top_items), "transactionCount": len(filtered)}


def _mine_apriori(transactions: list[frozenset[str]], min_support: float, max_len: int = 3) -> dict[frozenset[str], float]:
    n = max(1, len(transactions))
    min_count = max(2, int(np.ceil(min_support * n)))
    counts: dict[str, int] = defaultdict(int)
    for tr in transactions:
        for it in tr:
            counts[it] += 1
    freq: dict[frozenset[str], float] = {}
    current_l = [frozenset([it]) for it, cnt in counts.items() if cnt >= min_count]
    for iset in current_l:
        freq[iset] = counts[next(iter(iset))] / n

    k = 2
    while current_l and k <= max_len:
        items = sorted({it for s in current_l for it in s})
        candidates: list[frozenset[str]] = []
        l_set = set(current_l)
        for comb in itertools.combinations(items, k):
            cset = frozenset(comb)
            if all(frozenset(sub) in l_set for sub in itertools.combinations(comb, k - 1)):
                candidates.append(cset)
            if len(candidates) >= 1200:
                break
        next_l: list[frozenset[str]] = []
        for cand in candidates:
            cnt = sum(1 for tr in transactions if cand.issubset(tr))
            if cnt >= min_count:
                freq[cand] = cnt / n
                next_l.append(cand)
        current_l = next_l
        k += 1
    return freq


def _mine_eclat(transactions: list[frozenset[str]], min_support: float, max_len: int = 3) -> dict[frozenset[str], float]:
    n = max(1, len(transactions))
    min_count = max(2, int(np.ceil(min_support * n)))
    tidsets: dict[str, set[int]] = defaultdict(set)
    for idx, tr in enumerate(transactions):
        for it in tr:
            tidsets[it].add(idx)

    items = [(frozenset([it]), tids) for it, tids in sorted(tidsets.items()) if len(tids) >= min_count]
    freq: dict[frozenset[str], float] = {iset: len(tids) / n for iset, tids in items}

    def _recurse(prefix_list: list[tuple[frozenset[str], set[int]]], depth: int) -> None:
        if depth > max_len or len(freq) > 1500:
            return
        for i in range(len(prefix_list)):
            s1, t1 = prefix_list[i]
            ext: list[tuple[frozenset[str], set[int]]] = []
            for j in range(i + 1, len(prefix_list)):
                s2, t2 = prefix_list[j]
                inter = t1 & t2
                if len(inter) >= min_count:
                    merged = s1 | s2
                    freq[merged] = len(inter) / n
                    ext.append((merged, inter))
            if ext:
                _recurse(ext, depth + 1)

    _recurse(items, 2)
    return freq


def _mine_fpgrowth(transactions: list[frozenset[str]], min_support: float, max_len: int = 3) -> dict[frozenset[str], float]:
    """FP-Tree prefix-projection frequent itemset mining (falls back gracefully cleanly)."""
    n = max(1, len(transactions))
    min_count = max(2, int(np.ceil(min_support * n)))
    counts: dict[str, int] = defaultdict(int)
    for tr in transactions:
        for it in tr:
            counts[it] += 1
    keep = {it for it, c in counts.items() if c >= min_count}
    if not keep:
        return {}

    freq: dict[frozenset[str], float] = {frozenset([it]): counts[it] / n for it in keep}

    def _mine_tree(patterns: list[tuple[list[str], int]], suffix: frozenset[str]) -> None:
        if len(suffix) >= max_len or len(freq) > 1500:
            return
        local_cnt: dict[str, int] = defaultdict(int)
        for path, cnt in patterns:
            for it in path:
                local_cnt[it] += cnt
        frequent_items = sorted([it for it, c in local_cnt.items() if c >= min_count], key=lambda x: local_cnt[x])
        for it in frequent_items:
            new_set = suffix | {it}
            freq[new_set] = local_cnt[it] / n
            if len(new_set) < max_len:
                # Build conditional pattern base for item
                cond_base: list[tuple[list[str], int]] = []
                for path, cnt in patterns:
                    if it in path:
                        pos = path.index(it)
                        if pos > 0:
                            cond_base.append((path[:pos], cnt))
                if cond_base:
                    _mine_tree(cond_base, new_set)

    ordered_paths: list[tuple[list[str], int]] = []
    for tr in transactions:
        filtered_items = sorted((it for it in tr if it in keep), key=lambda x: (-counts[x], x))
        if filtered_items:
            ordered_paths.append((filtered_items, 1))
    _mine_tree(ordered_paths, frozenset())
    return freq


def _extract_rules(
    freq: dict[frozenset[str], float],
    min_confidence: float,
    min_lift: float,
) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for itemset, sup_ab in freq.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for r_len in range(1, len(items)):
            for ant_tuple in itertools.combinations(items, r_len):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = freq.get(ant)
                sup_b = freq.get(cons)
                if not sup_a or not sup_b:
                    continue
                conf = sup_ab / sup_a
                lift = conf / sup_b
                if conf >= min_confidence and lift >= min_lift:
                    conv = (1.0 - sup_b) / max(1e-6, 1.0 - conf)
                    rules.append(
                        {
                            "antecedent": sorted(ant),
                            "consequent": sorted(cons),
                            "ruleLabel": f"{' + '.join(sorted(ant))} → {' + '.join(sorted(cons))}",
                            "support": round(float(sup_ab), 4),
                            "confidence": round(float(conf), 4),
                            "lift": round(float(lift), 4),
                            "leverage": round(float(sup_ab - sup_a * sup_b), 4),
                            "conviction": round(min(25.0, float(conv)), 4),
                        }
                    )
    rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    return rules[:120]


def train_association_rule_suite(
    df: pd.DataFrame,
    algorithms: list[dict[str, Any]],
    primary_metric: str = "mean_lift",
    preprocessing_cfg: dict[str, Any] | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Apriori, FP-Growth & Eclat rule miners cleanly on transactional or discretized tabular data."""
    cfg = preprocessing_cfg or {}
    manual_map: dict[str, dict[str, Any]] = cfg.get("manualHyperparameters") or {}
    transactions, prep_meta = prepare_transactions(df)
    if len(transactions) < 6:
        raise ValueError("Insufficient valid records to mine association rules.")

    results: list[dict[str, Any]] = []
    total = max(1, len(algorithms))

    for idx, algo in enumerate(algorithms):
        aid = algo["id"]
        if progress_cb:
            progress_cb(45 + int((idx / total) * 40), f"Mining frequent patterns with {algo['name']} ({idx + 1}/{total})")
        t0 = time.time()
        try:
            p = manual_map.get(aid, {})
            min_sup = float(p.get("min_support", 0.12))
            min_conf = float(p.get("min_confidence", 0.5))
            min_lift = float(p.get("min_lift", 1.05))

            if aid == "fp_growth":
                freq = _mine_fpgrowth(transactions, min_sup)
                pros = ["Two-scan FP-tree prefix projection without candidate explosion", "Fast on multi-attribute tables"]
            elif aid == "eclat":
                freq = _mine_eclat(transactions, min_sup)
                pros = ["Depth-first vertical TID-set intersections", "Very fast on sparse indicator baskets"]
            else:
                freq = _mine_apriori(transactions, min_sup)
                pros = ["Level-wise exact downward-closure mining", "Classic benchmark transparency"]

            rules = _extract_rules(freq, min_conf, min_lift)
            if not rules and min_sup > 0.05:
                # Relax automatically once on very diverse cohorts instead of returning zero rules silently
                eff_sup = max(0.05, min_sup * 0.6)
                eff_conf = max(0.35, min_conf * 0.8)
                freq = _mine_fpgrowth(transactions, eff_sup) if aid == "fp_growth" else (_mine_eclat(transactions, eff_sup) if aid == "eclat" else _mine_apriori(transactions, eff_sup))
                rules = _extract_rules(freq, eff_conf, 1.0)
                min_sup, min_conf = eff_sup, eff_conf

            mean_lift = round(float(np.mean([r["lift"] for r in rules])), 4) if rules else 1.0
            max_lift = round(float(max([r["lift"] for r in rules])), 4) if rules else 1.0
            mean_conf = round(float(np.mean([r["confidence"] for r in rules])), 4) if rules else 0.0
            mean_sup = round(float(np.mean([r["support"] for r in rules])), 4) if rules else 0.0

            metrics = sanitize_for_json(
                {
                    "ruleCount": len(rules),
                    "frequentItemsetCount": len(freq),
                    "meanSupport": mean_sup,
                    "meanConfidence": mean_conf,
                    "meanLift": mean_lift,
                    "maxLift": max_lift,
                    "topRules": rules[:25],
                }
            )
            primary_val, _ = extract_primary_score(metrics, "association_rule_mining", primary_metric)
            cons = ["Requires support/confidence thresholds balancing coverage vs spurious rules"]

            results.append(
                {
                    "id": aid,
                    "algorithm": aid,
                    "algorithmLabel": algo["name"],
                    "family": algo.get("category", "Association Rule Mining"),
                    "interpretable": True,
                    "primaryMetric": primary_metric,
                    "validationScore": round(primary_val, 4),
                    "testScore": round(primary_val, 4),
                    "cvMean": None,
                    "cvStd": None,
                    "cvScores": [],
                    "metrics": metrics,
                    "charts": sanitize_for_json(
                        {
                            "rulesScatter": [
                                {"x": r["support"], "y": r["confidence"], "lift": r["lift"], "label": r["ruleLabel"]}
                                for r in rules[:60]
                            ],
                            "topRules": rules[:20],
                        }
                    ),
                    "featureImportance": sanitize_for_json(
                        [
                            {"feature": r["ruleLabel"], "importance": round(min(1.0, r["lift"] / max(1.0, max_lift)), 4)}
                            for r in rules[:12]
                        ]
                    ),
                    "explainability": {
                        "supported": False,
                        "method": "Direct Symbolic Rule Lift Audit",
                        "narrative": (
                            f"Mined {len(rules)} rules (mean lift={mean_lift}, mean confidence={round(mean_conf * 100, 1)}%) across {prep_meta['transactionCount']} transactions ({prep_meta['mode']})."
                        ),
                        "globalShap": [],
                        "individualExplanations": [],
                        "permutationImportance": [],
                    },
                    "hyperparameters": {"min_support": round(min_sup, 3), "min_confidence": round(min_conf, 3), "min_lift": min_lift},
                    "trainingDurationMs": int((time.time() - t0) * 1000),
                    "advantages": pros,
                    "limitations": cons,
                    "_pipeline": {"kind": "association_rules", "rules": rules, "prepMeta": prep_meta},
                    "_labelEncoder": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AutoML AssocRules Warning] {aid} skipped: {exc}")

    split_meta = sanitize_for_json(
        {
            "splitStrategy": f"Unsupervised Transaction Scan ({prep_meta['mode']})",
            "cvStrategy": "Support / Confidence / Lift Pruning",
            **prep_meta,
        }
    )
    return results, split_meta
