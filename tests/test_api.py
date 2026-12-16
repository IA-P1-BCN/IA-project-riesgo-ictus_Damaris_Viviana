"""Tests de los endpoints (api/main.py)."""

import sqlite3
from contextlib import closing
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.database import get_db_path, init_db
from api.main import app, get_predictor
from src.predictor import ModelMetadata, StrokePredictor

FAKE_PROBABILITY = 0.45
FAKE_THRESHOLD = 0.4


class FakePredictor(StrokePredictor):
    """Siempre da la misma probabilidad: aquí se prueba la API, no el modelo."""

    def predict_proba(self, X_raw):
        return np.full(len(X_raw), FAKE_PROBABILITY)


@pytest.fixture
def db_path(tmp_path):
    """Base de datos vacía en una carpeta temporal que pytest borra al acabar."""
    path = tmp_path / "predictions.db"
    init_db(path)
    return path


@pytest.fixture
def client(db_path):
    """Cliente con el predictor falso y una base de datos temporal.

    Sin `with`, TestClient no ejecuta el lifespan: no se carga el modelo real.
    """
    metadata = ModelMetadata(
        model_type="dense_nn", threshold=FAKE_THRESHOLD, version="test"
    )
    fake = FakePredictor(preprocessor=None, model=None, metadata=metadata)
    app.dependency_overrides[get_predictor] = lambda: fake
    # La API escribe en la base de datos temporal, no en data/predictions.db
    app.dependency_overrides[get_db_path] = lambda: db_path
    yield TestClient(app)
    app.dependency_overrides.clear()  # deja la app como estaba para otros tests


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_type": "dense_nn",
        "model_version": "test",
    }


def test_predict_returns_probability_and_class(client, patient_payload):
    response = client.post("/predict", json=patient_payload)

    assert response.status_code == 200
    assert response.json() == {
        "probability": FAKE_PROBABILITY,
        "prediction": 1,  # 0.45 supera el umbral del modelo (0.4), no el 0.5
        "threshold": FAKE_THRESHOLD,
        "model_version": "test",
    }


def test_invalid_patient_returns_clear_error(client, patient_payload):
    """422 que dice qué campo falla y qué valores se admiten."""
    response = client.post("/predict", json={**patient_payload, "gender": "Other"})

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "gender"]
    assert "Female" in error["msg"]


@pytest.mark.parametrize(
    "missing",
    [
        {},
        {"bmi": None, "avg_glucose_level": None},
    ],
)
def test_published_model_answers(patient_payload, missing, monkeypatch, tmp_path):
    """De extremo a extremo con el modelo real de modelos/.

    Solo comprueba el contrato, así que sigue valiendo con el modelo final (#13).
    """
    # monkeypatch cambia la variable solo durante este test
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(tmp_path / "predictions.db"))
    with TestClient(app) as real_client:  # con `with` sí se ejecuta el lifespan
        response = real_client.post("/predict", json={**patient_payload, **missing})

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["prediction"] == int(body["probability"] >= body["threshold"])


def test_empty_request_lists_missing_fields(client):
    """Una petición vacía da 422 y dice qué campos obligatorios faltan."""
    response = client.post("/predict", json={})

    assert response.status_code == 422
    # Nos quedamos con el nombre del campo de cada error de tipo "missing"
    missing = {
        error["loc"][-1]
        for error in response.json()["detail"]
        if error["type"] == "missing"
    }
    assert {"age", "gender", "smoking_status"} <= missing  # <= : "está contenido en"


def test_wrong_type_returns_422(client, patient_payload):
    """Texto donde va un número: se rechaza antes de llegar al modelo."""
    response = client.post(
        "/predict", json={**patient_payload, "age": "sesenta y siete"}
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "age"]


def count_rows(db_path):
    """Cuántas predicciones hay guardadas."""
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]


def test_predict_saves_request_and_prediction(client, db_path, patient_payload):
    client.post("/predict", json=patient_payload)
    client.post("/predict", json=patient_payload)

    assert count_rows(db_path) == 2  # una fila por petición


def test_invalid_request_is_not_saved(client, db_path, patient_payload):
    """Un 422 no llega a predecir, así que no se guarda nada."""
    client.post("/predict", json={**patient_payload, "gender": "Other"})

    assert count_rows(db_path) == 0
