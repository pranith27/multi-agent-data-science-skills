"""Multi-metric evaluation, bootstrap intervals, and subgroup slices.

Implements skills/07-evaluation-validation/SKILL.md. The decision threshold
is fixed at 0.5 in config; nothing here tunes it.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)

from .config import BOOTSTRAP_RESAMPLES, DECISION_THRESHOLD, SEED


def compute_metrics(y_true, y_prob, threshold=DECISION_THRESHOLD) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    eps = 1e-15
    clipped = np.clip(y_prob, eps, 1 - eps)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, clipped)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "predicted_positive_rate": float(y_pred.mean()),
    }


def bootstrap_ci(y_true, y_prob, n_resamples=BOOTSTRAP_RESAMPLES,
                 seed=SEED) -> dict:
    """95% percentile intervals for ROC-AUC and F1 over hold-out resamples.

    The model is frozen; resampling hold-out rows measures sampling
    uncertainty of the metrics, it does not refit anything.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    aucs, f1s = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_metrics(y_true[idx], y_prob[idx])
        aucs.append(m["roc_auc"])
        f1s.append(m["f1"])
    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [float(lo), float(hi)]
    return {"roc_auc_95ci": ci(aucs), "f1_95ci": ci(f1s),
            "resamples": len(aucs)}


def slice_metrics(df, y_true, y_prob, slice_columns) -> list[dict]:
    """Per-subgroup metrics. AUC is None when a slice has a single class."""
    rows = []
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)
    for col in slice_columns:
        for value, mask in df.groupby(col, dropna=False).groups.items():
            idx = df.index.get_indexer(mask)
            yt, yp, ypr = y_true[idx], y_prob[idx], y_pred[idx]
            auc = (float(roc_auc_score(yt, yp))
                   if len(np.unique(yt)) == 2 else None)
            rows.append({
                "slice_column": col,
                "slice_value": str(value),
                "n": int(len(yt)),
                "positive_rate": float(yt.mean()),
                "accuracy": float(accuracy_score(yt, ypr)),
                "f1": float(f1_score(yt, ypr, zero_division=0)),
                "roc_auc": auc,
                "recall": float(recall_score(yt, ypr, zero_division=0)),
            })
    return rows
