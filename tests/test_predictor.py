"""Tests del predictor y de su guardado/carga (src/predictor.py).

Usan pacientes sintéticos: comprueban el contrato, no lo bien que predice.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import FEATURE_COLS, PROJECT_ROOT
from src.predictor import ModelMetadata, StrokePredictor, load_bundle, save_bundle
from src.preprocesado import build_preprocessor

N_PATIENTS = 80
SEED = 42
THRESHOLD = 0.4


@pytest.fixture
def patients() -> pd.DataFrame:
    """Pacientes en bruto, con todas las categorías del dataset."""
    rng = np.random.default_rng(SEED)
    return pd.DataFrame({
        "age": rng.uniform(1, 82, N_PATIENTS),
        "avg_glucose_level": rng.uniform(55, 270, N_PATIENTS),
        "bmi": rng.uniform(14, 48, N_PATIENTS),
        "hypertension": rng.integers(0, 2, N_PATIENTS),
        "heart_disease": rng.integers(0, 2, N_PATIENTS),
        # np.resize repite los valores en ciclo: garantiza que salgan todos
        "gender": np.resize(["Male", "Female"], N_PATIENTS),
        "ever_married": np.resize(["Yes", "No"], N_PATIENTS),
        "Residence_type": np.resize(["Urban", "Rural"], N_PATIENTS),
        "work_type": np.resize(
            ["Private", "Self-employed", "children", "Govt_job"], N_PATIENTS
        ),
        "smoking_status": np.resize(
            ["never smoked", "formerly smoked", "smokes", "Unknown"], N_PATIENTS
        ),
    })


def make_predictor(patients: pd.DataFrame, model_type: str) -> StrokePredictor:
    """Predictor pequeño del tipo pedido."""
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(patients)
    if model_type == "dense_nn":
        from src.model_nn import build_dense_model

        model = build_dense_model(n_features=X.shape[1])  # sin entrenar: aquí da igual
    else:
        y = (patients["age"] > patients["age"].median()).astype(int)
        model = LogisticRegression(max_iter=1000).fit(X, y)
    metadata = ModelMetadata(model_type=model_type, threshold=THRESHOLD, version="test")
    return StrokePredictor(preprocessor, model, metadata)


@pytest.fixture
def logreg_predictor(patients) -> StrokePredictor:
    return make_predictor(patients, "logistic_regression")


@pytest.mark.parametrize("model_type", ["logistic_regression", "dense_nn"])
def test_bundle_round_trip(patients, tmp_path, model_type):
    """Lo que se carga predice lo mismo que lo que se guardó."""
    predictor = make_predictor(patients, model_type)

    loaded = load_bundle(save_bundle(predictor, tmp_path))

    assert loaded.metadata == predictor.metadata
    y_proba = loaded.predict_proba(patients)
    assert y_proba.shape == (N_PATIENTS,)
    np.testing.assert_allclose(y_proba, predictor.predict_proba(patients), rtol=1e-6)


def test_column_order_does_not_matter(logreg_predictor, patients):
    reversed_cols = patients[FEATURE_COLS[::-1]]

    np.testing.assert_allclose(
        logreg_predictor.predict_proba(reversed_cols),
        logreg_predictor.predict_proba(patients),
    )


def test_classify_uses_the_model_threshold(logreg_predictor):
    """0.45 es positivo con el umbral del modelo (0.4), aunque no llegue a 0.5."""
    y_pred = logreg_predictor.classify(np.array([0.39, 0.40, 0.45]))

    assert y_pred.tolist() == [0, 1, 1]


def test_load_without_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        load_bundle(tmp_path)


@pytest.mark.parametrize("kwargs", [
    {"model_type": "random_forest", "threshold": 0.5},
    {"model_type": "dense_nn", "threshold": 0.0},
    {"model_type": "dense_nn", "threshold": 1.0},
])
def test_invalid_metadata_raises(kwargs):
    with pytest.raises(ValueError):
        ModelMetadata(version="test", **kwargs)


def test_import_does_not_load_heavy_libraries():
    """Importar el predictor no debe arrastrar TensorFlow ni MLflow (#24).

    En un proceso aparte: en este, otros tests ya han importado Keras.
    """
    code = (
        "import sys, src.predictor; "
        "print([m for m in ('keras', 'tensorflow', 'mlflow', 'matplotlib') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == "[]"
