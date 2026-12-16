from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

from src.config import (
    DEFAULT_THRESHOLD, GAP_METRICS, OVERFITTING_GAP_WARNING, TARGET_RECALL,
)


def predict_labels(y_proba, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Convierte probabilidades en clases 0/1 según el umbral."""
    return (np.asarray(y_proba) >= threshold).astype(int)


def compute_metrics(y_true, y_proba, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Métricas de clasificación binaria a partir de PROBABILIDADES.

    Recibe probabilidades y no etiquetas para poder mover el umbral (#8).
    Las métricas de umbral (recall, precision, f1) dependen de él;
    las de ranking (roc_auc, pr_auc) no.
    """
    y_pred = predict_labels(y_proba, threshold)
    return {
        # zero_division=0: si el modelo no predice ningún positivo, 0 en lugar de error
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        # PR-AUC: más informativa que ROC-AUC con un 5 % de positivos
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def find_threshold_for_recall(y_true, y_proba, min_recall: float = TARGET_RECALL) -> float:
    """Umbral con la MEJOR precisión entre los que alcanzan `min_recall`.

    Se calcula en validación, nunca en test (el test es para la #13)."""

    # Prueba todos los imbrales posibles y da precisión/recall de cada uno
    precision, recall, threshold = precision_recall_curve(y_true, y_proba)

    # precision y recall tienen un punto de más (recall=0) que no tiene umbral
    precision, recall = precision[:-1], recall[:-1]

    # Los umbrales que no llegan al recall mínimo quedan descartados con -1
    candidates = np.where(recall >= min_recall, precision, -1.0)

    # Siempre hay al menos uno: con el umbral más bajo, el recall es 1
    return float(threshold[np.argmax(candidates)])


def compute_gap(
        train_metrics: Mapping[str, float], val_metrics: Mapping[str, float],
) -> dict[str, float]:
    """Diferencia train − val de cada métrica (en tanto por uno: 0.05 = 5 puntos).

    Positivo: el modelo rinde mejor en train que en val, que es lo esperable.
    Cuanto mayor, más memoriza el modelo en lugar de generalizar.

    Los dos dicts deben salir de compute_metrics() con el mismo umbral, y las
    probabilidades de train deben venir de model.predict() (dropout apagado),
    no del historial de Keras (calculado con dropout activo).
    """
    # Falla pronto si se comparan cosas distintas, en lugar de dar un gap parcial.
    if train_metrics.keys() != val_metrics.keys():
        raise ValueError(
            f"Las métricas no coinciden: train={sorted(train_metrics)}, "
            f"val={sorted(val_metrics)}"
        )
    return {name: train_metrics[name] - val_metrics[name] for name in train_metrics}


def has_overfitting_warning(
        gap: Mapping[str, float],
        metrics: Sequence[str] = GAP_METRICS,
        threshold: float = OVERFITTING_GAP_WARNING,
) -> bool:
    """True si el gap de alguna de `metrics` supera el umbral de aviso.

    Por defecto solo mira ROC-AUC y PR-AUC: recall, precision y f1 dependen
    del umbral de decisión, así que un gap en ellas puede deberse al umbral y
    no al sobreajuste. Los parámetros permiten cambiar el criterio sin tocar
    la función (OCP).
    """
    return any(gap[name] > threshold for name in metrics)
