"""Tests for evaluation.metrics (no TensorFlow required)."""

from __future__ import annotations

import math

import numpy as np

from evaluation.metrics import binary_metrics, confusion_counts, sweep_thresholds


def test_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics(y_true, y_prob, 0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0
    assert m["fnr"] == 0.0
    assert m["auc"] == 1.0
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)


def test_confusion_counts():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    assert confusion_counts(y_true, y_pred) == (1, 1, 1, 1)


def test_threshold_changes_predictions():
    y_true = np.array([0, 1])
    y_prob = np.array([0.4, 0.6])
    assert binary_metrics(y_true, y_prob, 0.5)["recall"] == 1.0
    # raising the threshold above 0.6 makes the positive a miss
    assert binary_metrics(y_true, y_prob, 0.7)["recall"] == 0.0


def test_single_class_auc_is_nan():
    m = binary_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]), 0.5)
    assert math.isnan(m["auc"])


def test_sweep_length_and_thresholds():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.2, 0.7, 0.4, 0.9])
    sweep = sweep_thresholds(y_true, y_prob, 0.1, 0.9, 0.2)
    assert len(sweep) == 5  # 0.1, 0.3, 0.5, 0.7, 0.9
    assert abs(sweep[0]["threshold"] - 0.1) < 1e-9
    assert abs(sweep[-1]["threshold"] - 0.9) < 1e-9
