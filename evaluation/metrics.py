"""Binary-classification metrics shared by training and evaluation.

Kept dependency-light (NumPy + scikit-learn) so it can be imported without
TensorFlow.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["confusion_counts", "binary_metrics", "sweep_thresholds"]


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return ``(tp, tn, fp, fn)``."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return tp, tn, fp, fn


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, Any]:
    """Compute the full metric suite at a given decision ``threshold``."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    n = int(y_true.shape[0])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0          # = 1 - FNR (sensitivity)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0

    auc = float("nan")
    if len(np.unique(y_true)) > 1:
        try:
            from sklearn.metrics import roc_auc_score

            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "auc": auc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": n,
    }


def sweep_thresholds(y_true, y_prob, start: float, stop: float, step: float) -> list[dict[str, Any]]:
    """Evaluate :func:`binary_metrics` across a range of thresholds (inclusive)."""
    thresholds = np.arange(float(start), float(stop) + 1e-9, float(step))
    return [binary_metrics(y_true, y_prob, float(t)) for t in thresholds]
