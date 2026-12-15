"""Tests de la arquitectura de la red densa (src/model_nn.py).

Comprueban el contrato del modelo (forma y rango de la salida, configuración y
reproducibilidad), no lo bien que predice. Usan datos sintéticos pequeños para
que la suite tarde pocos segundos.
"""

import dataclasses

import keras
import numpy as np
import pytest

from src.model_nn import NNConfig, build_callbacks, build_dense_model

N_FEATURES = 16
N_SAMPLES = 64
SEED = 42


@pytest.fixture
def synthetic_data() -> tuple[np.ndarray, np.ndarray]:
    """X en float32, como lo recibirá la red, y un y con las dos clases."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N_SAMPLES, N_FEATURES)).astype("float32")
    # Alternar 0/1 garantiza que haya positivos: sin ellos, AUC y Recall
    # no tendrían sentido.
    y = np.tile([0, 1], N_SAMPLES // 2).astype("float32")
    return X, y


def test_output_shape_and_probability_range(synthetic_data):
    """La salida es (n, 1) y está en [0, 1], como exige la sigmoide."""
    X, _ = synthetic_data
    keras.utils.set_random_seed(SEED)
    model = build_dense_model(N_FEATURES)

    y_proba = model.predict(X, verbose=0)

    assert y_proba.shape == (N_SAMPLES, 1)
    assert np.all((y_proba >= 0) & (y_proba <= 1))


@pytest.mark.parametrize("hidden_units", [(16,), (16, 8), (32, 16, 8)])
def test_architecture_follows_config(hidden_units):
    """Una capa Dense por cada valor de hidden_units, más la de salida."""
    config = NNConfig(hidden_units=hidden_units)
    model = build_dense_model(N_FEATURES, config)

    dense_layers = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]

    assert [layer.units for layer in dense_layers] == [*hidden_units, 1]


def test_empty_hidden_units_raises():
    with pytest.raises(ValueError):
        build_dense_model(N_FEATURES, NNConfig(hidden_units=()))


def test_config_is_immutable():
    """frozen=True: no se puede cambiar un hiperparámetro por accidente."""
    config = NNConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.dropout_rate = 0.5


def test_same_seed_gives_same_predictions(synthetic_data):
    """Con la misma semilla, la inicialización de pesos es idéntica."""
    X, _ = synthetic_data

    keras.utils.set_random_seed(SEED)
    first = build_dense_model(N_FEATURES).predict(X, verbose=0)

    keras.utils.set_random_seed(SEED)
    second = build_dense_model(N_FEATURES).predict(X, verbose=0)

    np.testing.assert_allclose(first, second)


def test_monitored_metric_exists_in_history(synthetic_data):
    """El nombre que vigila el early stopping debe existir en el historial.

    Si alguien renombra la métrica en build_metrics() y no actualiza
    NNConfig.monitor, Keras solo muestra un warning y el early stopping deja de
    funcionar sin error. Este test lo detecta.
    """
    X, y = synthetic_data
    config = NNConfig()
    keras.utils.set_random_seed(SEED)
    model = build_dense_model(N_FEATURES, config)

    history = model.fit(
        X, y,
        validation_data=(X, y),  # Basta con datos de validación cualesquiera.
        epochs=1,
        batch_size=config.batch_size,
        callbacks=build_callbacks(config),
        verbose=0,
    )

    assert config.monitor in history.history


def test_l2_adds_one_regularization_loss_per_hidden_layer():
    model = build_dense_model(N_FEATURES, NNConfig(l2=1e-3))

    # Keras guarda cada penalización en model.losses; se suman a la pérdida.
    assert len(model.losses) == len(NNConfig().hidden_units)


def test_no_regularization_loss_by_default():
    assert build_dense_model(N_FEATURES).losses == []


def test_no_dropout_layers_when_rate_is_zero():
    model = build_dense_model(N_FEATURES, NNConfig(dropout_rate=0.0))

    assert not any(isinstance(layer, keras.layers.Dropout) for layer in model.layers)


def test_no_callbacks_without_early_stopping():
    assert build_callbacks(NNConfig(early_stopping=False)) == []


@pytest.mark.parametrize("kwargs", [
    {"dropout_rate": -0.1},
    {"dropout_rate": 1.0},  # Dropout(1) apagaría todas las neuronas
    {"l2": -1e-3},
])
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        NNConfig(**kwargs)
