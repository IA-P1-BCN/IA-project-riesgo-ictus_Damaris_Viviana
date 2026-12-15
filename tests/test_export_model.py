"""Tests de la exportación de modelos (src/export_model.py)."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score

from src.config import TARGET_RECALL
from src.export_model import MLFLOW_LOADERS, build_predictor
from src.predictor import BACKENDS
from src.preprocesado import build_preprocessor


def test_threshold_reaches_target_recall(patients):
    """El bundle lleva un umbral propio que cumple el recall mínimo en val."""
    y = (patients["age"] > 60).astype(int)
    preprocessor = build_preprocessor()
    # C muy bajo = mucha regularización: un modelo flojo a propósito, para que
    # el umbral 0.5 no llegue al recall mínimo.
    model = LogisticRegression(C=1e-3).fit(preprocessor.fit_transform(patients), y)

    predictor = build_predictor(
        "logistic_regression", model, preprocessor, patients, y, version="test", run_id="abc",
    )

    y_proba = predictor.predict_proba(patients)
    assert recall_score(y, y_proba >= 0.5) < TARGET_RECALL  # el problema que resuelve
    assert recall_score(y, predictor.classify(y_proba)) >= TARGET_RECALL
    assert (predictor.metadata.version, predictor.metadata.run_id) == ("test", "abc")


def test_every_backend_can_be_exported():
    """Si se añade un modelo a BACKENDS, hay que saber cargarlo de MLflow."""
    assert MLFLOW_LOADERS.keys() == BACKENDS.keys()
