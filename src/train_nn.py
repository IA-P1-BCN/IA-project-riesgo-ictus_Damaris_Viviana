"""Entrenamiento de la red neuronal densa (issues #7 y #9).

Uso, desde la raíz del repo:
    python -m src.train_nn

Se evalúa en train y validación: train solo sirve para medir el gap de
overfitting (#9). El test se reserva para el modelo final (#13).
"""

from dataclasses import asdict
from typing import Literal

import keras
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.utils.class_weight import compute_class_weight

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_raw_data
from src.evaluation import find_threshold_for_recall
from src.model_nn import NNConfig, build_callbacks, build_dense_model, to_model_input
from src.preprocesado import ScalerName, build_preprocessor, split_data
from src.tracking import (
    log_evaluation, log_overfitting_gap, log_preprocessor, setup_mlflow,
)

# Mismo preprocesado que el baseline, para comparar los modelos en igualdad.
# Provisional hasta que Vivi confirme su configuración.
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()
# Métricas de Keras que se dibujan en las curvas de aprendizaje (train frente a val).
CURVE_METRICS: tuple[str, ...] = ("loss", "pr_auc")
# Cómo pesar las clases en fit() (#12):
# - "balanced": inversamente proporcional a la frecuencia (lo de siempre)
# - "soft": la mitad del peso balanced para los positivos
# - "none": sin pesos, todas las filas cuentan igual
ClassWeightMode = Literal["balanced", "soft", "none"]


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


def class_weights_for(y: pd.Series, mode: ClassWeightMode) -> dict[int, float] | None:
    """Pesos de clase según el modo elegido. None = Keras no pondera."""
    if mode == "none":
        return None
    weights = balanced_class_weights(y)  # reutilizamos (DRY)
    if mode == "soft":
        # Fallar un ictus penaliza la mitad que con balanced (~5 en vez de ~10)
        weights[1] = weights[1] / 2
    return weights


def best_epoch(history: keras.callbacks.History, config: NNConfig) -> int:
    """Época (contando desde 1) con el mejor valor de la métrica vigilada.

    Coincide con los pesos que restaura restore_best_weights=True.
    """
    values = history.history[config.monitor]
    best_index = np.argmax(values) if config.monitor_mode == "max" else np.argmin(values)
    return int(best_index) + 1


def evaluated_epoch(history: keras.callbacks.History, config: NNConfig) -> int:
    """Época cuyos pesos tiene el modelo al terminar, que son los que se evalúan.

    Con early stopping, restore_best_weights recupera la mejor época. Sin él
    (run de referencia de la #9), el modelo se queda con la última.
    """
    if config.early_stopping:
        return best_epoch(history, config)
    return len(history.history["loss"])


def run_name(config: NNConfig) -> str:
    """Nombre legible del run en la UI.

    Ejemplos: 'dense-nn-16-8_do0.3', 'dense-nn-16-8_do0_l2-0.001_no-es'.
    :g quita ceros sobrantes (0.30 → 0.3, 0.0 → 0).
    """
    parts = ["dense-nn-" + "-".join(map(str, config.hidden_units)), f"do{config.dropout_rate:g}"]
    if config.l2 > 0:
        parts.append(f"l2-{config.l2:g}")
    if not config.early_stopping:
        parts.append("no-es")
    return "_".join(parts)


def log_training_history(history: keras.callbacks.History) -> None:
    """Registra las curvas de entrenamiento, una métrica por época (step).

    El prefijo epoch_ evita chocar con las métricas finales de log_evaluation
    (Keras también llama val_recall o val_pr_auc a las suyas).
    """
    for epoch, values in enumerate(zip(*history.history.values()), start=1):
        mlflow.log_metrics(
            {f"epoch_{name}": float(value) for name, value in zip(history.history, values)},
            step=epoch,
        )


def log_learning_curves(history: keras.callbacks.History, best: int, evaluated: int) -> None:
    """Figura de train frente a val por época, registrada como artefacto.

    Sirve para ver de un vistazo si hay sobreajuste (train mejora y val
    empeora). Marca la mejor época según val y, si no coincide, la época
    cuyos pesos se evalúan (solo pasa sin early stopping).

    Ojo al leer la loss: la de train está ponderada por class_weight y la de
    val no, así que la distancia entre las dos curvas no es todo sobreajuste.
    El gap real se mide con log_overfitting_gap().
    """
    fig, axes = plt.subplots(1, len(CURVE_METRICS), figsize=(5 * len(CURVE_METRICS), 4))
    epochs = range(1, len(history.history["loss"]) + 1)

    for ax, metric in zip(axes, CURVE_METRICS):
        ax.plot(epochs, history.history[metric], label="train")
        ax.plot(epochs, history.history[f"val_{metric}"], label="val")
        ax.axvline(best, linestyle="--", color="grey", label=f"best val epoch ({best})")
        if evaluated != best:
            ax.axvline(evaluated, linestyle=":", color="red",
                       label=f"evaluated weights ({evaluated})")
        ax.set(title=metric, xlabel="epoch")
        ax.legend()

    fig.tight_layout()
    mlflow.log_figure(fig, "learning_curves.png")
    plt.close(fig)


def train_model(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weight: dict[int, float] | None,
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


def main(
        config: NNConfig = NNConfig(),
        extra_tags: dict[str, str] | None = None,
        seed: int = RANDOM_STATE,
        class_weight_mode: ClassWeightMode = "balanced",
) -> dict[str, float]:
    """Entrena, evalúa en train y val, y registra todo en un run de MLflow.

    Args:
        config: hiperparámetros del run.
        extra_tags: tags que se añaden o sustituyen a los de por defecto,
            p. ej. {"issue": "9"} desde el runner de experimentos.
            None y no {} como valor por defecto: un dict es mutable.
        seed: semilla de Keras (inicialización de pesos, dropout, orden de
        los lotes). El split NO cambia: usa RANDOM_STATE en preprocesado.py.

    Returns:
        Dict plano con val_*, gap_* y evaluated_epoch, listo para una tabla.
    """
    # Semilla al principio de cada run: en un bucle de experimentos, todas las
    # configs parten de la misma inicialización y se comparan en igualdad.
    keras.utils.set_random_seed(seed)
    setup_mlflow()

    splits = split_data(load_raw_data())

    preprocessor = build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)
    X_train = to_model_input(preprocessor.fit_transform(splits.X_train))
    X_val = to_model_input(preprocessor.transform(splits.X_val))
    y_train = splits.y_train.to_numpy(dtype="float32")
    y_val = splits.y_val.to_numpy(dtype="float32")

    class_weight = class_weights_for(splits.y_train, class_weight_mode)

    # El entrenamiento va DENTRO del run: si algo falla, el run queda
    # marcado como FAILED en la UI en vez de desaparecer.
    with mlflow.start_run(run_name=run_name(config)):
        mlflow.set_tags({"issue": "7", "model_type": "dense_nn", **(extra_tags or {})})
        mlflow.log_params({
            **asdict(config),  # todos los hiperparámetros sin listarlos a mano
            "scaler": SCALER,
            "log_cols": list(LOG_COLS),
            "seed": seed,
            "class_weight_mode": class_weight_mode,
            **{f"class_weight_{cls}": round(w, 3) for cls, w in (class_weight or {}).items()},
        })

        model, history = train_model(X_train, y_train, X_val, y_val, class_weight, config)

        log_training_history(history)
        epochs_run = len(history.history["loss"])
        best = best_epoch(history, config)
        evaluated = evaluated_epoch(history, config)
        mlflow.log_params({
            "epochs_run": epochs_run, "best_epoch": best, "evaluated_epoch": evaluated,
        })
        log_learning_curves(history, best, evaluated)

        # model.predict() apaga el dropout: así train y val se miden igual.
        # Las métricas de train del historial de Keras NO sirven para el gap
        # (se calculan con dropout activo y con los pesos cambiando).
        y_train_proba = model.predict(X_train, verbose=0).ravel()
        y_val_proba = model.predict(X_val, verbose=0).ravel()
        train_metrics = log_evaluation("train", y_train, y_train_proba, DEFAULT_THRESHOLD)
        val_metrics = log_evaluation("val", y_val, y_val_proba, DEFAULT_THRESHOLD)
        # Umbral ajustado en val para recall >= TARGET_RECALL (#8), como en la #10
        tuned_threshold = find_threshold_for_recall(y_val, y_val_proba)
        tuned_metrics = log_evaluation("val_tuned", y_val, y_val_proba, tuned_threshold)
        gap = log_overfitting_gap(train_metrics, val_metrics)

        # Firma explícita: (-1, 16) float32 → (-1, 1) float32. El -1 es el tamaño
        # de lote variable. No usamos input_example porque mlflow.keras 3.18.1
        # falla al guardarlo (escribe el JSON antes de crear la carpeta del modelo).
        signature = infer_signature(X_train[:5], model.predict(X_train[:5], verbose=0))
        mlflow.keras.log_model(model, name="model", signature=signature)
        # Modelo y preprocesador viajan juntos: sin él, el run no se puede
        # reutilizar en la API (#14) ni reproducir.
        log_preprocessor(preprocessor)

    print(f"\n{run_name(config)}")
    print(f"Épocas: {epochs_run} | mejor en val: {best} | pesos evaluados: {evaluated}")
    print(f"{'métrica':<10} {'train':>7} {'val':>7} {'gap':>7}  (umbral {DEFAULT_THRESHOLD})")
    for name in val_metrics:
        print(f"{name:<10} {train_metrics[name]:>7.3f} {val_metrics[name]:>7.3f} {gap[name]:>+7.3f}")

    return {
        **{f"val_{name}": value for name, value in val_metrics.items()},
        **{f"gap_{name}": value for name, value in gap.items()},
        "evaluated_epoch": evaluated,
        **{f"val_tuned_{name}": value for name, value in tuned_metrics.items()},
        "tuned_threshold": tuned_threshold,
    }


if __name__ == "__main__":
    main()
