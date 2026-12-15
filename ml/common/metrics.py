"""Threshold metrics shared by the ECG and rhythm trainers.

`pred_is_normal` follows the original notebooks: True means the
reconstruction error is below the threshold (treated as normal).
"""

from __future__ import annotations

import numpy as np


def sensitivity_abnormal(pred_is_normal: np.ndarray) -> float:
    """Percent of abnormal beats/windows flagged (MAE >= threshold)."""
    pred = np.asarray(pred_is_normal).astype(bool)
    if pred.size == 0:
        return float("nan")
    detected = int(np.count_nonzero(~pred))
    missed = int(np.count_nonzero(pred))
    return 100.0 * detected / (detected + missed)


def specificity_normal(pred_is_normal: np.ndarray) -> float:
    """Percent of normal beats/windows left below the threshold."""
    pred = np.asarray(pred_is_normal).astype(bool)
    if pred.size == 0:
        return float("nan")
    true_normal = int(np.count_nonzero(pred))
    false_alarm = int(np.count_nonzero(~pred))
    return 100.0 * true_normal / (true_normal + false_alarm)


def confusion(y_anomaly: np.ndarray, pred_anomaly: np.ndarray) -> dict[str, float | int | None]:
    y = np.asarray(y_anomaly).astype(bool)
    p = np.asarray(pred_anomaly).astype(bool)
    tp = int(np.sum(p & y))
    tn = int(np.sum(~p & ~y))
    fp = int(np.sum(p & ~y))
    fn = int(np.sum(~p & y))
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
    }


def safe_auroc(y_anomaly: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_anomaly).astype(int)
    if len(np.unique(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))
