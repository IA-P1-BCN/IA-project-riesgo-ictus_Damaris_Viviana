"""Tests del registro en MLflow (src/tracking.py)."""

import mlflow
import pytest

from src.tracking import log_overfitting_gap

TRAIN_METRICS = {"recall": 0.90, "roc_auc": 0.88, "pr_auc": 0.30}
VAL_METRICS = {"recall": 0.78, "roc_auc": 0.82, "pr_auc": 0.19}


@pytest.fixture
def temp_mlflow(tmp_path):
    """MLflow en una base de datos temporal, para no tocar el mlflow.db del repo.

    Restaura la URI original al terminar: set_tracking_uri es estado global y
    afectaría a los demás tests.
    """
    original_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    mlflow.set_tracking_uri(original_uri)


def test_gap_and_warning_are_logged(temp_mlflow):
    with mlflow.start_run() as run:
        log_overfitting_gap(TRAIN_METRICS, VAL_METRICS)

    # Se lee el run ya cerrado, como lo vería la UI
    data = mlflow.get_run(run.info.run_id).data
    assert data.metrics["gap_pr_auc"] == pytest.approx(0.11)
    assert data.metrics["gap_recall"] == pytest.approx(0.12)
    # gap de PR-AUC 0.11 > 0.05 → aviso
    assert data.tags["overfitting_warning"] == "true"


def test_requires_active_run():
    """Fuera de start_run() falla con un mensaje claro (no necesita MLflow real)."""
    with pytest.raises(RuntimeError):
        log_overfitting_gap(TRAIN_METRICS, VAL_METRICS)
