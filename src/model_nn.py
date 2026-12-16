"""Arquitectura de la red neuronal densa para clasificar ictus.

Este módulo solo construye y compila el modelo. Cargar datos, preprocesar,
entrenar y registrar en MLflow es trabajo de train_nn.py (responsabilidad única).
"""

from dataclasses import dataclass

import keras
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NNConfig:
    """Hiperparámetros de la red y del entrenamiento.

    frozen=True: la configuración no puede cambiarse por accidente después de
    crearla. Para probar otro experimento se crea otra instancia, por ejemplo
    NNConfig(dropout_rate=0.5). Al ser un dataclass, dataclasses.asdict(config)
    da un dict que se registra directamente como params en MLflow.
    """

    # Una tupla y no una lista: un dataclass no admite valores por defecto
    # mutables, y una tupla deja claro que la arquitectura es fija.
    hidden_units: tuple[int, ...] = (16, 8)
    # 0.5 tras la #9: mismo rendimiento en val que 0.3 (PR-AUC 0.204 ± 0.011
    # frente a 0.199 ± 0.010, 3 semillas) pero gap train−val menor y más estable.
    dropout_rate: float = 0.5
    # Penalización L2 de los pesos de las capas ocultas (0 = sin L2). Empuja los
    # pesos hacia valores pequeños: la red no puede apoyarse mucho en una sola feature.
    l2: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 200
    # Paciencia generosa: con ~37 positivos en val, la PR-AUC oscila bastante
    # de una época a otra.
    patience: int = 20
    # Keras antepone "val_" al nombre de la métrica ("pr_auc", más abajo).
    monitor: str = "val_pr_auc"
    # Va junto a monitor: "max" para AUC, "min" si algún día se monitoriza una pérdida.
    monitor_mode: str = "max"
    # False solo para el run de referencia "sin control" (#9): entrena las
    # max_epochs completas y se queda con los pesos de la última época.
    early_stopping: bool = True

    def __post_init__(self) -> None:
        """Valida al crear la config: un error aquí es más claro que dentro de Keras."""
        if not 0 <= self.dropout_rate < 1:
            raise ValueError(f"dropout_rate debe estar en [0, 1): {self.dropout_rate}")
        if self.l2 < 0:
            raise ValueError(f"l2 no puede ser negativo: {self.l2}")


def to_model_input(X: pd.DataFrame) -> np.ndarray:
    """DataFrame del preprocesador → array float32, el tipo que espera Keras."""
    return X.to_numpy(dtype="float32")


def build_metrics() -> list[keras.metrics.Metric]:
    """Métricas que Keras calcula en cada época, en train y en val.

    Se crean en una función propia para tener instancias nuevas en cada
    modelo: las métricas de Keras guardan estado interno y no deben compartirse.
    """
    return [
        # PR-AUC: la métrica más informativa con un 5 % de positivos.
        # El early stopping la vigila (como val_pr_auc).
        keras.metrics.AUC(curve="PR", name="pr_auc"),
        keras.metrics.AUC(curve="ROC", name="roc_auc"),
        # Recall y precision usan umbral 0.5; las métricas definitivas salen
        # de compute_metrics() en evaluation.py.
        keras.metrics.Recall(name="recall"),
        keras.metrics.Precision(name="precision"),
    ]


def build_dense_model(n_features: int, config: NNConfig = NNConfig()) -> keras.Model:
    """Construye y compila una red densa con salida sigmoide.

    Arquitectura: Input → [Dense(ReLU, L2 opcional) → Dropout opcional] × len(hidden_units)
                  → Dense(1, sigmoid)

    Args:
        n_features: número de columnas a la salida del preprocesador (16).
        config: hiperparámetros. Usar una instancia frozen como valor por
            defecto es seguro porque no se puede modificar.

    Returns:
        Modelo compilado y listo para fit().
    """
    if not config.hidden_units:
        raise ValueError("hidden_units debe tener al menos una capa oculta.")

    model = keras.Sequential(name="dense_stroke_classifier")
    model.add(keras.Input(shape=(n_features,)))

    # None = sin regularizar (es el valor por defecto de Dense).
    regularizer = keras.regularizers.L2(config.l2) if config.l2 > 0 else None

    # Nombres explícitos: el summary() y los artefactos de MLflow se leen mejor.
    for i, units in enumerate(config.hidden_units, start=1):
        model.add(keras.layers.Dense(
            units, activation="relu", kernel_regularizer=regularizer, name=f"hidden_{i}",
        ))
        # Un Dropout(0) no hace nada: mejor no añadirlo, así el summary refleja
        # la arquitectura real del run "sin dropout".
        if config.dropout_rate > 0:
            model.add(keras.layers.Dropout(config.dropout_rate, name=f"dropout_{i}"))

    # Una neurona con sigmoide: devuelve P(stroke = 1), que es lo que esperan
    # compute_metrics() y log_evaluation().
    model.add(keras.layers.Dense(1, activation="sigmoid", name="output"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        # Pérdida estándar para clasificación binaria con salida sigmoide.
        # El desbalance se trata con class_weight en fit(), no aquí.
        loss="binary_crossentropy",
        metrics=build_metrics(),
    )
    return model


def build_callbacks(config: NNConfig) -> list[keras.callbacks.Callback]:
    """Callbacks de entrenamiento. Por ahora solo early stopping.

    restore_best_weights=True: al terminar, el modelo vuelve a los pesos de la
    mejor época según val, no a los de la última.
    Con early_stopping=False devuelve una lista vacía (run de referencia #9).
    """
    if not config.early_stopping:
        return []
    return [
        keras.callbacks.EarlyStopping(
            monitor=config.monitor,
            mode=config.monitor_mode,
            patience=config.patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]
