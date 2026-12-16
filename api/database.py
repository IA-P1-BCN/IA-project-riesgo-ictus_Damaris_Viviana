"""Base de datos de peticiones y predicciones (#23).

SQLite: la base de datos es un solo archivo, sin servidor aparte.
La ruta sale de la variable de entorno PREDICTIONS_DB_PATH (ver .env.example).
"""

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

# Se usa si no está definida la variable. data/ y *.db ya están en .gitignore.
DEFAULT_DB_PATH = "data/predictions.db"

# IF NOT EXISTS: si la tabla ya existe no hace nada, así se puede
# ejecutar en cada arranque sin borrar lo guardado.
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT    NOT NULL,
    age               REAL    NOT NULL,
    avg_glucose_level REAL,
    bmi               REAL,
    hypertension      INTEGER NOT NULL,
    heart_disease     INTEGER NOT NULL,
    gender            TEXT    NOT NULL,
    ever_married      TEXT    NOT NULL,
    Residence_type    TEXT    NOT NULL,
    work_type         TEXT    NOT NULL,
    smoking_status    TEXT    NOT NULL,
    probability       REAL    NOT NULL,
    prediction        INTEGER NOT NULL,
    threshold         REAL    NOT NULL,
    model_version     TEXT    NOT NULL
)
"""

# :nombre son parámetros. sqlite3 los rellena desde un diccionario
# y escapa los valores: nunca metas datos en el SQL con f-strings.
INSERT_SQL = """
INSERT INTO predictions (
    created_at, age, avg_glucose_level, bmi, hypertension, heart_disease,
    gender, ever_married, Residence_type, work_type, smoking_status,
    probability, prediction, threshold, model_version
) VALUES (
    :created_at, :age, :avg_glucose_level, :bmi, :hypertension, :heart_disease,
    :gender, :ever_married, :Residence_type, :work_type, :smoking_status,
    :probability, :prediction, :threshold, :model_version
)
"""


def get_db_path() -> Path:
    """Ruta de la base de datos, leída del entorno."""
    return Path(os.getenv("PREDICTIONS_DB_PATH", DEFAULT_DB_PATH))


def init_db(db_path: Path) -> None:
    """Crea la carpeta y la tabla si no existen."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # closing() cierra la conexión al terminar.
    # `conn` como contexto hace commit si todo va bien y rollback si falla.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_TABLE_SQL)


def save_prediction(db_path: Path, patient: dict, result: dict) -> int:
    """Guarda un paciente y su predicción. Devuelve el id de la fila."""
    row = {
        # Hora en UTC y en formato ISO: se ordena bien como texto
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **patient,  # los 10 campos de PatientData
        **result,   # probability, prediction, threshold, model_version
    }
    with closing(sqlite3.connect(db_path)) as conn, conn:
        cursor = conn.execute(INSERT_SQL, row)
    return cursor.lastrowid