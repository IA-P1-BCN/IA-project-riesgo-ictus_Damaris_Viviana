"""Publica en modelos/ el modelo de un run de MLflow (#14).

Uso, desde la raíz del repo:
    python -m src.export_model --run-id <id> --version <nombre>

Es el puente entre MLflow (local, fuera de git) y la API, que solo lee
modelos/. El umbral se calcula en validación; el test no se toca (#13).
"""

import argparse
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.config import DEFAULT_THRESHOLD
from src.data import load_raw_data
from src.evaluation import compute_metrics, find_threshold_for_recall
from src.predictor import BACKENDS, ModelMetadata, StrokePredictor, save_bundle
from src.preprocesado import load_preprocessor, split_data
from src.tracking import setup_mlflow

# Cómo se carga cada tipo desde MLflow. Mismas claves que BACKENDS; está aquí y
# no en predictor.py para que la API no dependa de MLflow.
MLFLOW_LOADERS = {
    "dense_nn": mlflow.keras.load_model,
    "logistic_regression": mlflow.sklearn.load_model,
}


def load_run(run_id: str) -> tuple[str, Any, ColumnTransformer]:
    """Recupera de MLflow el tipo de modelo, el modelo y su preprocesador."""
    model_type = mlflow.get_run(run_id).data.tags.get("model_type")
    if model_type not in MLFLOW_LOADERS:
        raise ValueError(
            f"El run {run_id} tiene model_type={model_type!r}. "
            f"Se pueden exportar: {sorted(MLFLOW_LOADERS)}"
        )

    model = MLFLOW_LOADERS[model_type](f"runs:/{run_id}/model")
    # La misma ruta con la que lo guarda log_preprocessor() en tracking.py
    preprocessor_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="preprocessor/preprocessor.joblib"
    )
    return model_type, model, load_preprocessor(Path(preprocessor_path))


def build_predictor(
        model_type: str,
        model: Any,
        preprocessor: ColumnTransformer,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        version: str,
        run_id: str | None = None,
) -> StrokePredictor:
    """Une modelo y preprocesador con el umbral ajustado para ESE modelo.

    X_val son datos en bruto que el modelo no ha visto al entrenar: con datos
    de train, el umbral saldría demasiado optimista.
    """
    y_proba = BACKENDS[model_type].predict_proba(model, preprocessor.transform(X_val))
    metadata = ModelMetadata(
        model_type=model_type,
        threshold=find_threshold_for_recall(y_val, y_proba),
        version=version,
        run_id=run_id,
    )
    return StrokePredictor(preprocessor, model, metadata)


def print_val_metrics(
        predictor: StrokePredictor, X_val: pd.DataFrame, y_val: pd.Series,
) -> None:
    """Compara en val el umbral por defecto con el ajustado."""
    y_proba = predictor.predict_proba(X_val)
    for threshold in (DEFAULT_THRESHOLD, predictor.metadata.threshold):
        metrics = compute_metrics(y_val, y_proba, threshold)
        values = " | ".join(f"{name} {value:.3f}" for name, value in metrics.items())
        print(f"umbral {threshold:.3f} | {values}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta un run de MLflow a modelos/")
    parser.add_argument("--run-id", required=True, help="Id completo del run en MLflow.")
    parser.add_argument("--version", required=True, help="Nombre que devolverá la API.")
    args = parser.parse_args()

    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split que en el entrenamiento

    model_type, model, preprocessor = load_run(args.run_id)
    predictor = build_predictor(
        model_type, model, preprocessor, splits.X_val, splits.y_val,
        version=args.version, run_id=args.run_id,
    )
    directory = save_bundle(predictor)

    print(f"\n{args.version} ({model_type}) guardado en {directory}")
    print_val_metrics(predictor, splits.X_val, splits.y_val)


if __name__ == "__main__":
    main()
