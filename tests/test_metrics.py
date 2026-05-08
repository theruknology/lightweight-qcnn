"""Tests for binary classification metrics."""
from __future__ import annotations

import math

import numpy as np

from src.evaluation.metrics import binary_metrics


REQUIRED_KEYS = {"accuracy", "f1", "auroc", "aupr", "false_alarm_rate"}


def test_binary_metrics_keys_present():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    out = binary_metrics(y_true, y_prob)
    assert REQUIRED_KEYS.issubset(out.keys())
    for v in out.values():
        assert isinstance(v, float)


def test_binary_metrics_perfect_classifier():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = y_true.astype(float)
    out = binary_metrics(y_true, y_prob)
    assert out["accuracy"] == 1.0
    assert out["f1"] == 1.0
    assert out["auroc"] == 1.0
    assert out["aupr"] == 1.0
    assert out["false_alarm_rate"] == 0.0


def test_binary_metrics_all_zero_predictor_balanced():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_prob = np.zeros_like(y_true, dtype=float)
    out = binary_metrics(y_true, y_prob)
    assert abs(out["accuracy"] - 0.5) < 1e-9
    assert out["false_alarm_rate"] == 0.0  # never predicts positive => no FPs


def test_binary_metrics_single_class_returns_nan_auroc_aupr():
    y_true = np.zeros(6, dtype=int)
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    out = binary_metrics(y_true, y_prob)
    assert math.isnan(out["auroc"])
    assert math.isnan(out["aupr"])
    # Other metrics should still be finite floats.
    assert math.isfinite(out["accuracy"])
    assert math.isfinite(out["f1"])
    assert math.isfinite(out["false_alarm_rate"])
