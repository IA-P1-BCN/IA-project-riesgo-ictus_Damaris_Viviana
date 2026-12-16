import matplotlib.pyplot as plt
import mlflow
import tempfile
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.metrics import ConfusionMatrixDisplay

from src.preprocesado import save_preprocessor

from src.config import (
    DEFAULT_THRESHOLD, MLFLOW_ARTIFACTS_DIR, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI,
)
from src.evaluation import (
    compute_gap, compute_metrics, has_overfitting_warning, predict_labels,
)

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


def _require_active_run(caller: str) -> None:
    """Falla con un mensaje claro si se registra algo fuera de mlflow.start_run()."""
    if mlflow.active_run() is None:
        raise RuntimeError(f"{caller} debe llamarse dentro de mlflow.start_run().")


def log_evaluation(split: str, y_true, y_proba, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Registra métricas y matriz de confusión de un conjunto ("val" o "test").

    Debe llamarse dentro de `with mlflow.start_run():`.
    Las métricas llevan prefijo (val_recall, test_recall) para compararlas en la UI.
    """
    _require_active_run("log_evaluation")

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


def log_preprocessor(preprocessor: ColumnTransformer, artifact_path: str = "preprocessor") -> None:
    """Guarda el preprocesador AJUSTADO como artefacto del run activo.

    Cada run guarda su propio preprocesador, así que los scripts no se pisan en
    PREPROCESSOR_PATH. Reutiliza save_preprocessor (DRY), que además comprueba
    que esté ajustado. El fichero temporal se borra al salir del with; MLflow ya
    lo ha copiado a mlartifacts/.
    """
    _require_active_run("log_preprocessor")
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = save_preprocessor(preprocessor, Path(tmp_dir) / "preprocessor.joblib")
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_overfitting_gap(
        train_metrics: dict[str, float], val_metrics: dict[str, float],
) -> dict[str, float]:
    """Registra el gap train − val y el aviso de overfitting en el run activo.

    Cada gap se registra como métrica (gap_pr_auc, gap_recall...) para ordenar
    y comparar runs en la UI. El aviso va como tag ("true"/"false") porque es
    una etiqueta, no un número: se filtra con tags.overfitting_warning = 'true'.

    Devuelve el gap para poder imprimirlo sin recalcularlo.
    """
    _require_active_run("log_overfitting_gap")

    gap = compute_gap(train_metrics, val_metrics)
    mlflow.log_metrics({f"gap_{name}": value for name, value in gap.items()})
    # str(True) daría "True"; en minúsculas el filtro de la UI es más natural.
    mlflow.set_tag("overfitting_warning", str(has_overfitting_warning(gap)).lower())
    return gap
