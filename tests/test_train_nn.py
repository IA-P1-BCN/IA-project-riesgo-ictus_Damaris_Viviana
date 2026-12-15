"""Tests de las funciones auxiliares de entrenamiento (src/train_nn.py)."""

import keras
import pytest

from src.model_nn import NNConfig
from src.train_nn import evaluated_epoch, run_name


@pytest.mark.parametrize(("config", "expected"), [
    (NNConfig(), "dense-nn-16-8_do0.5"),
    (NNConfig(dropout_rate=0.0, l2=1e-3), "dense-nn-16-8_do0_l2-0.001"),
    (NNConfig(hidden_units=(8,), early_stopping=False), "dense-nn-8_do0.5_no-es"),
])
def test_run_name_reflects_regularization(config, expected):
    assert run_name(config) == expected


@pytest.fixture
def fake_history() -> keras.callbacks.History:
    """Historial de 5 épocas con el mejor val_pr_auc en la época 2."""
    history = keras.callbacks.History()
    history.history = {
        "loss": [0.6, 0.5, 0.4, 0.3, 0.2],
        "val_pr_auc": [0.10, 0.30, 0.20, 0.20, 0.20],
    }
    return history


@pytest.mark.parametrize(("early_stopping", "expected"), [
    (True, 2),   # restore_best_weights → pesos de la mejor época
    (False, 5),  # sin early stopping → pesos de la última
])
def test_evaluated_epoch(fake_history, early_stopping, expected):
    config = NNConfig(early_stopping=early_stopping)

    assert evaluated_epoch(fake_history, config) == expected
