import numpy as np
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from src.config import DEFAULT_THRESHOLD, TARGET_RECALL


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