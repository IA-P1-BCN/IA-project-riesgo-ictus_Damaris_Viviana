"""Entrenamiento de la red neuronal densa (issue #7).

Uso, desde la raíz del repo:
    python -m src.train_nn

Se evalúa SOLO en validación. El test se reserva para el modelo final (#13).
"""

import keras
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_raw_data
from src.evaluation import compute_metrics
from src.model_nn import NNConfig, build_callbacks, build_dense_model
from src.preprocesado import ScalerName, build_preprocessor, split_data

# Mismo preprocesado que el baseline, para comparar los modelos en igualdad.
# Provisional hasta que Vivi confirme su configuración.
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()


def to_model_input(X: pd.DataFrame) -> np.ndarray:
    """DataFrame del preprocesador → array float32, el tipo que espera Keras."""
    return X.to_numpy(dtype="float32")


def balanced_class_weights(y: pd.Series) -> dict[int, float]:
    """Pesos inversamente proporcionales a la frecuencia de cada clase.

    Es el mismo criterio que class_weight="balanced" en scikit-learn, así que es
    comparable con el baseline. Con un ~5 % de positivos sale aprox. {0: 0.53, 1: 10}:
    fallar un ictus penaliza unas 19 veces más que fallar un negativo.
    """
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    # Claves int y valores float nativos: Keras (y luego MLflow) los aceptan sin problemas.
    return {int(c): float(w) for c, w in zip(classes, weights)}


def best_epoch(history: keras.callbacks.History, config: NNConfig) -> int:
    """Época (contando desde 1) con el mejor valor de la métrica vigilada.

    Coincide con los pesos que restaura restore_best_weights=True.
    """
    values = history.history[config.monitor]
    best_index = np.argmax(values) if config.monitor_mode == "max" else np.argmin(values)
    return int(best_index) + 1


def train_model(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weight: dict[int, float],
        config: NNConfig = NNConfig(),
) -> tuple[keras.Model, keras.callbacks.History]:
    """Construye y entrena la red. Val se usa solo para el early stopping."""
    model = build_dense_model(n_features=X_train.shape[1], config=config)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        class_weight=class_weight,
        callbacks=build_callbacks(config),
        verbose=2,  # una línea por época, sin barra de progreso
    )
    return model, history


def main(config: NNConfig = NNConfig()) -> None:
    # Semilla antes de crear cualquier cosa aleatoria (pesos, dropout, shuffle).
    keras.utils.set_random_seed(RANDOM_STATE)

    splits = split_data(load_raw_data())

    # fit SOLO con train; val solo se transforma (sin fuga de datos).
    preprocessor = build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)
    X_train = to_model_input(preprocessor.fit_transform(splits.X_train))
    X_val = to_model_input(preprocessor.transform(splits.X_val))
    y_train = splits.y_train.to_numpy(dtype="float32")
    y_val = splits.y_val.to_numpy(dtype="float32")

    class_weight = balanced_class_weights(splits.y_train)
    model, history = train_model(X_train, y_train, X_val, y_val, class_weight, config)

    # predict devuelve (n, 1); sklearn espera (n,), de ahí el ravel().
    y_val_proba = model.predict(X_val, verbose=0).ravel()
    metrics = compute_metrics(y_val, y_val_proba, DEFAULT_THRESHOLD)

    print(f"\nClass weights: {class_weight}")
    print(f"Épocas ejecutadas: {len(history.history['loss'])} | mejor época: {best_epoch(history, config)}")
    print(f"Métricas en val (umbral {DEFAULT_THRESHOLD}):")
    for name, value in metrics.items():
        print(f"  {name:<10} {value:.3f}")


if __name__ == "__main__":
    main()
    