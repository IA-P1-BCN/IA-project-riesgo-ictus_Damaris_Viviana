import numpy as np
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)

from src.config import DEFAULT_THRESHOLD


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
