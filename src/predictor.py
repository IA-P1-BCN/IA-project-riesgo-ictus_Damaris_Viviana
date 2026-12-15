"""Modelo listo para predecir: preprocesador + modelo + umbral en una unidad (#14).

Lo usan la API (cargar y predecir) y los scripts que publican un modelo en
modelos/ (guardar). No depende de MLflow: mlflow.db no está en git, así que no
existirá en Docker ni en el despliegue.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.config import FEATURE_COLS, MODELS_DIR, PREPROCESSOR_PATH
from src.evaluation import predict_labels
from src.preprocesado import load_preprocessor, save_preprocessor

METADATA_FILENAME = "metadata.json"


# --- Backends: qué cambia entre un tipo de modelo y otro ---

@dataclass(frozen=True)
class ModelBackend:
    """Cómo se guarda, se carga y predice un tipo de modelo."""
    filename: str
    save: Callable[[Any, Path], Any]
    load: Callable[[Path], Any]
    # Recibe las features ya preprocesadas y devuelve P(stroke=1), forma (n,)
    predict_proba: Callable[[Any, pd.DataFrame], np.ndarray]


def _load_keras(path: Path) -> Any:
    # Import dentro de la función: con la logística, la API no carga TensorFlow.
    import keras

    # compile=False: para predecir no hacen falta ni el optimizador ni la pérdida.
    return keras.saving.load_model(path, compile=False)


def _predict_keras(model: Any, X: pd.DataFrame) -> np.ndarray:
    import keras

    from src.model_nn import to_model_input

    # Llamar al modelo es más rápido que model.predict() con pocas filas.
    # training=False apaga el dropout, igual que hace predict().
    y_proba = model(to_model_input(X), training=False)
    return keras.ops.convert_to_numpy(y_proba).ravel()


# Las claves son los valores del tag model_type de MLflow (train_nn.py y
# train_baseline.py). Añadir otro modelo es añadir una entrada (OCP).
BACKENDS: dict[str, ModelBackend] = {
    "dense_nn": ModelBackend(
        filename="model.keras",
        save=lambda model, path: model.save(path),
        load=_load_keras,
        predict_proba=_predict_keras,
    ),
    "logistic_regression": ModelBackend(
        filename="model.joblib",
        save=joblib.dump,
        load=joblib.load,
        # [:, 1] = probabilidad de la clase positiva (ictus)
        predict_proba=lambda model, X: model.predict_proba(X)[:, 1],
    ),
}


# --- Predictor ---

@dataclass(frozen=True)
class ModelMetadata:
    """Lo que hay que saber del modelo además de sus pesos."""
    model_type: str   # clave de BACKENDS
    threshold: float  # umbral ajustado en val para ESTE modelo (#8)
    version: str      # p. ej. "provisional-nn-do0.5"; la API la devuelve
    run_id: str | None = None  # run de MLflow de origen, para la trazabilidad

    def __post_init__(self) -> None:
        """Valida al crear: cubre tanto guardar como cargar un bundle."""
        if self.model_type not in BACKENDS:
            raise ValueError(
                f"model_type desconocido: {self.model_type!r}. Opciones: {sorted(BACKENDS)}"
            )
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold debe estar en (0, 1): {self.threshold}")


@dataclass(frozen=True)
class StrokePredictor:
    """Predice a partir de los datos EN BRUTO del paciente (FEATURE_COLS)."""
    preprocessor: ColumnTransformer
    model: Any
    metadata: ModelMetadata

    def predict_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        """P(stroke=1) de cada fila, con forma (n,)."""
        # Selección explícita: si falta una columna, falla aquí con un KeyError claro
        X = self.preprocessor.transform(X_raw[FEATURE_COLS])
        return BACKENDS[self.metadata.model_type].predict_proba(self.model, X)

    def classify(self, y_proba: np.ndarray) -> np.ndarray:
        """Probabilidades → clases 0/1 con el umbral de este modelo."""
        return predict_labels(y_proba, self.metadata.threshold)


# --- Guardar y cargar ---

def save_bundle(predictor: StrokePredictor, directory: Path = MODELS_DIR) -> Path:
    """Guarda preprocesador, modelo y metadatos juntos. Devuelve la carpeta."""
    directory = Path(directory)
    backend = BACKENDS[predictor.metadata.model_type]

    # Va primero: crea la carpeta y comprueba que el preprocesador esté ajustado
    save_preprocessor(predictor.preprocessor, directory / PREPROCESSOR_PATH.name)
    backend.save(predictor.model, directory / backend.filename)
    (directory / METADATA_FILENAME).write_text(
        json.dumps(asdict(predictor.metadata), indent=2) + "\n", encoding="utf-8"
    )
    return directory


def load_bundle(directory: Path = MODELS_DIR) -> StrokePredictor:
    """Carga lo que guardó save_bundle()."""
    directory = Path(directory)
    metadata_path = directory / METADATA_FILENAME
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"No hay ningún modelo publicado en {directory} (falta {METADATA_FILENAME})."
        )

    metadata = ModelMetadata(**json.loads(metadata_path.read_text(encoding="utf-8")))
    backend = BACKENDS[metadata.model_type]
    return StrokePredictor(
        preprocessor=load_preprocessor(directory / PREPROCESSOR_PATH.name),
        model=backend.load(directory / backend.filename),
        metadata=metadata,
    )
