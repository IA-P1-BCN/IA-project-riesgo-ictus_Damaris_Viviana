"""Tests de las funciones de evaluación (src/evaluation.py)."""

import pytest

from src.config import OVERFITTING_GAP_WARNING
from src.evaluation import compute_gap, compute_metrics, has_overfitting_warning

# Valores inventados, con la forma que devuelve compute_metrics()
TRAIN_METRICS = {"recall": 0.90, "precision": 0.20, "f1": 0.33, "roc_auc": 0.88, "pr_auc": 0.30}
VAL_METRICS = {"recall": 0.78, "precision": 0.11, "f1": 0.20, "roc_auc": 0.82, "pr_auc": 0.19}


def test_gap_is_train_minus_val():
    gap = compute_gap(TRAIN_METRICS, VAL_METRICS)

    # approx: las restas de floats no son exactas (0.30 - 0.19 != 0.11)
    assert gap == pytest.approx(
        {"recall": 0.12, "precision": 0.09, "f1": 0.13, "roc_auc": 0.06, "pr_auc": 0.11}
    )


def test_gap_requires_same_metrics():
    val_without_f1 = {k: v for k, v in VAL_METRICS.items() if k != "f1"}

    with pytest.raises(ValueError):
        compute_gap(TRAIN_METRICS, val_without_f1)


def test_gap_works_with_compute_metrics_output():
    """Integración: compute_metrics() y compute_gap() hablan el mismo 'idioma'."""
    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.6, 0.4, 0.9]
    metrics = compute_metrics(y_true, y_proba)

    gap = compute_gap(metrics, metrics)

    assert gap.keys() == metrics.keys()
    assert all(value == 0 for value in gap.values())


def test_warning_when_ranking_gap_exceeds_threshold():
    gap = {"roc_auc": 0.0, "pr_auc": OVERFITTING_GAP_WARNING + 0.01}

    assert has_overfitting_warning(gap)


def test_no_warning_when_only_threshold_metrics_have_gap():
    """Un gap grande en recall no avisa: depende del umbral, no del sobreajuste."""
    gap = {"recall": 0.30, "roc_auc": 0.01, "pr_auc": 0.02}

    assert not has_overfitting_warning(gap)
    