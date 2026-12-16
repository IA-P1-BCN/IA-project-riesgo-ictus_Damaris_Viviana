"""Tests de la base de datos de predicciones (api/database.py)."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from api.database import DEFAULT_DB_PATH, get_db_path, init_db, save_prediction

# Un resultado inventado: aquí se prueba guardar, no predecir
RESULT = {"probability": 0.62, "prediction": 1, "threshold": 0.45, "model_version": "test"}


def read_rows(db_path: Path) -> list[dict]:
    """Todas las filas de la tabla, como diccionarios."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row  # filas que se leen por nombre de columna
        rows = conn.execute("SELECT * FROM predictions").fetchall()
    return [dict(row) for row in rows]


@pytest.fixture
def db_path(tmp_path):
    """Base de datos vacía en una carpeta temporal."""
    path = tmp_path / "predictions.db"
    init_db(path)
    return path


def test_init_db_creates_folder_and_table(tmp_path):
    path = tmp_path / "carpeta_nueva" / "predictions.db"

    init_db(path)

    assert path.exists()
    assert read_rows(path) == []  # la tabla existe y está vacía


def test_init_db_twice_keeps_saved_rows(db_path, patient_payload):
    """Reiniciar la API no borra lo guardado (IF NOT EXISTS)."""
    save_prediction(db_path, patient_payload, RESULT)

    init_db(db_path)

    assert len(read_rows(db_path)) == 1


def test_save_prediction_stores_patient_and_result(db_path, patient_payload):
    row_id = save_prediction(db_path, patient_payload, RESULT)

    [row] = read_rows(db_path)  # da error si no hay exactamente una fila
    assert row["id"] == row_id
    assert row["created_at"]  # la fecha se rellena sola
    # Cada dato que entró sale igual
    for field, value in {**patient_payload, **RESULT}.items():
        assert row[field] == value


def test_missing_measures_are_saved_as_null(db_path, patient_payload):
    patient = {**patient_payload, "bmi": None, "avg_glucose_level": None}

    save_prediction(db_path, patient, RESULT)

    [row] = read_rows(db_path)
    assert row["bmi"] is None  # None en Python = NULL en SQL
    assert row["avg_glucose_level"] is None


def test_db_path_comes_from_env(monkeypatch, tmp_path):
    """La ruta sale de la variable de entorno; si no está, la de por defecto."""
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(tmp_path / "otra.db"))
    assert get_db_path() == tmp_path / "otra.db"

    monkeypatch.delenv("PREDICTIONS_DB_PATH")
    assert get_db_path() == Path(DEFAULT_DB_PATH)