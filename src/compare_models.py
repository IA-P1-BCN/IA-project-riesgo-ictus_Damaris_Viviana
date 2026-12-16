"""Comparativa final: baseline frente a red neuronal (issue #10).

Uso, desde la raíz del repo:
    python -m src.compare_models

Entrena los dos finalistas con el mismo split y el mismo preprocesado:
- Regresión logística con class_weight="balanced" (elegida en la #8)
- Red densa con la config por defecto de NNConfig (dropout 0.5, elegida en la #9)
Cada uno se evalúa en val con el umbral 0.5 y con su umbral ajustado para
TARGET_RECALL. El test no se toca: se reserva para el modelo final (#13).
"""

import keras
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_raw_data
from src.evaluation import find_threshold_for_recall
from src.model_nn import NNConfig, to_model_input
from src.preprocesado import ScalerName, build_preprocessor, split_data
from src.tracking import log_evaluation, setup_mlflow
from src.train_nn import balanced_class_weights, train_model

# Misma configuración que en #6, #7, #8 y #9: así la comparación es justa
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()
MAX_ITER = 1000


def evaluate_both_thresholds(y_val, y_val_proba) -> dict[str, dict[str, float]]:
    """Evalúa en val con el umbral 0.5 y con el ajustado, y lo registra en MLflow.

    Debe llamarse dentro de un run. Devuelve {"0.5": {...}, "ajustado": {...}},
    cada uno con el umbral y las métricas.
    """
    # 1) Umbral por defecto → métricas val_recall, val_precision...
    default = log_evaluation("val", y_val, y_val_proba, DEFAULT_THRESHOLD)

    # 2) Umbral ajustado en val (recall >= 0.80) → val_tuned_recall...
    threshold = find_threshold_for_recall(y_val, y_val_proba)
    tuned = log_evaluation("val_tuned", y_val, y_val_proba, threshold)

    return {
        "0.5": {"threshold": DEFAULT_THRESHOLD, **default},
        "ajustado": {"threshold": threshold, **tuned},
    }


def run_logreg(X_train, y_train, X_val, y_val) -> dict[str, dict[str, float]]:
    """Baseline: regresión logística balanceada (la elegida en la #8)."""
    with mlflow.start_run(run_name="compare-logreg-balanced"):
        mlflow.set_tags({"issue": "10", "model_type": "logistic_regression"})
        mlflow.log_params({"class_weight": "balanced", "max_iter": MAX_ITER})

        model = LogisticRegression(
            class_weight="balanced", max_iter=MAX_ITER, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        # Columna 1 = probabilidad de ictus
        y_val_proba = model.predict_proba(X_val)[:, 1]
        return evaluate_both_thresholds(y_val, y_val_proba)


def run_nn(X_train, y_train, X_val, y_val) -> dict[str, dict[str, float]]:
    """Red densa con la configuración elegida en la #9 (dropout 0.5 + early stopping)."""
    # Semilla de Keras: misma inicialización de pesos en cada ejecución
    keras.utils.set_random_seed(RANDOM_STATE)
    config = NNConfig()  # los valores por defecto ya son los de la #9

    with mlflow.start_run(run_name="compare-dense-nn"):
        mlflow.set_tags({"issue": "10", "model_type": "dense_nn"})
        mlflow.log_params(
            {
                "hidden_units": str(config.hidden_units),
                "dropout_rate": config.dropout_rate,
            }
        )

        # Keras quiere arrays float32, no DataFrames
        X_train_nn, X_val_nn = to_model_input(X_train), to_model_input(X_val)
        y_train_nn = y_train.to_numpy(dtype="float32")
        y_val_nn = y_val.to_numpy(dtype="float32")

        # Reutilizamos el entrenamiento de train_nn.py (mismo class_weight y callbacks)
        model, _ = train_model(
            X_train_nn,
            y_train_nn,
            X_val_nn,
            y_val_nn,
            balanced_class_weights(y_train),
            config,
        )
        # .ravel(): de (n, 1) a (n,), la forma que esperan las métricas
        y_val_proba = model.predict(X_val_nn, verbose=0).ravel()
        return evaluate_both_thresholds(y_val, y_val_proba)


def print_markdown_table(results: dict[str, dict[str, dict[str, float]]]) -> None:
    """Imprime la tabla en Markdown, lista para pegar en docs/experiments.md."""
    print("\n| Modelo | Umbral | Recall | Precision | F1 | ROC-AUC | PR-AUC |")
    print("|---|---|---|---|---|---|---|")
    for model_name, by_threshold in results.items():
        for m in by_threshold.values():
            print(
                f"| {model_name} | {m['threshold']:.3f} | {m['recall']:.3f} "
                f"| {m['precision']:.3f} | {m['f1']:.3f} "
                f"| {m['roc_auc']:.3f} | {m['pr_auc']:.3f} |"
            )


def main() -> None:
    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split que siempre (semilla fija)

    # Un solo preprocesador para los dos modelos: fit SOLO con train (sin fuga)
    preprocessor = build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)
    X_train = preprocessor.fit_transform(splits.X_train)
    X_val = preprocessor.transform(splits.X_val)

    results = {
        "Regresión logística (balanced)": run_logreg(
            X_train, splits.y_train, X_val, splits.y_val
        ),
        "Red densa (dropout 0.5)": run_nn(X_train, splits.y_train, X_val, splits.y_val),
    }
    print_markdown_table(results)


if __name__ == "__main__":
    main()
