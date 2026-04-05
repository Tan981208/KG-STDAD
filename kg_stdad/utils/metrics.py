from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def quantile_threshold(scores: np.ndarray, q: float) -> float:
    return float(np.quantile(scores, q))


def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    out: dict[str, float] = {"threshold": float(threshold)}
    try:
        out["roc_auc"] = float(roc_auc_score(labels, scores))
    except Exception:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(labels, scores))
    except Exception:
        out["pr_auc"] = float("nan")
    preds = (scores >= threshold).astype(np.int32)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    out["precision"] = float(p)
    out["recall"] = float(r)
    out["f1"] = float(f1)
    return out
