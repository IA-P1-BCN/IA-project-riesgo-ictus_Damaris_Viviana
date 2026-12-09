import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import (
    DEFAULT_THRESHOLD, MLFLOW_ARTIFACTS_DIR, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI,
)
from src.evaluation import compute_metrics, predict_labels


def setup_mlflow(experiment_name: str = MLFLOW_EXPERIMENT_NAME) -> str:
    """Configura el tracking local y activa el experimento. Devuelve su id.

    Al crear el experimento se fija la carpeta de artefactos; si no, MLflow
    la crearía relativa al directorio desde el que se ejecute.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            experiment_name, artifact_location=MLFLOW_ARTIFACTS_DIR.as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def log_evaluation(split: str, y_true, y_proba, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Registra métricas y matriz de confusión de un conjunto ("val" o "test").

    Debe llamarse dentro de `with mlflow.start_run():`.
    Las métricas llevan prefijo (val_recall, test_recall) para compararlas en la UI.
    """
    if mlflow.active_run() is None:
        raise RuntimeError("log_evaluation debe llamarse dentro de mlflow.start_run().")

    metrics = compute_metrics(y_true, y_proba, threshold)
    mlflow.log_metrics({f"{split}_{name}": value for name, value in metrics.items()})
    mlflow.log_param(f"{split}_threshold", threshold)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, predict_labels(y_proba, threshold), ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix – {split}")
    mlflow.log_figure(fig, f"confusion_matrix_{split}.png")
    plt.close(fig)  # libera memoria en bucles de experimentos

    return metrics
