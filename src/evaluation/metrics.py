"""Binary classification metrics for anomaly detection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute accuracy, F1, AUROC, AUPR, and false-alarm (FPR) rate.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels in {0, 1}.
    y_prob : np.ndarray
        Predicted probabilities in [0, 1].
    threshold : float
        Decision threshold for binarizing y_prob.

    Notes
    -----
    If `y_true` contains only one class, AUROC and AUPR are undefined and
    returned as NaN (rather than raising). CLAUDE.md's "FE rate" is
    implemented as the false-positive rate FP / (FP + TN).
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    accuracy = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    unique = np.unique(y_true)
    if unique.size < 2:
        auroc = float("nan")
        aupr = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, y_prob))
        aupr = float(average_precision_score(y_true, y_prob))

    # False-alarm rate (FPR) = FP / (FP + TN)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    denom = fp + tn
    false_alarm_rate = float(fp / denom) if denom > 0 else 0.0

    return {
        "accuracy": accuracy,
        "f1": f1,
        "auroc": auroc,
        "aupr": aupr,
        "false_alarm_rate": false_alarm_rate,
    }
