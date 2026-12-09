from pathlib import Path
from typing import Literal, NamedTuple, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import (
    BINARY_NUM_COLS, BINARY_TEXT_COLS, FEATURE_COLS, NOMINAL_COLS, NUMERIC_COLS,
    PREPROCESSOR_PATH, RANDOM_STATE, TARGET, TEST_SIZE, VAL_SIZE,
)


class DataSplits(NamedTuple):
    """Los seis conjuntos del split, accesibles por nombre (splits.X_train)."""
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_data(df: pd.DataFrame) -> DataSplits:
    """Split estratificado train/val/test con semilla fija.

    Se hace en dos pasos: primero se separa el test y luego, del resto,
    la validación. La estratificación mantiene el ~5 % de positivos en los tres.
    """
    # Selección explícita: si el CSV trae columnas de más o de menos, falla aquí
    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # VAL_SIZE es sobre el total: se reescala a lo que queda tras quitar el test
    val_relative = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_relative, stratify=y_train_val, random_state=RANDOM_STATE,
    )

    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


ScalerName = Literal["standard", "robust"]

# Registro de escaladores: añadir uno nuevo no obliga a tocar build_preprocessor (OCP)
SCALERS = {"standard": StandardScaler, "robust": RobustScaler}


def _numeric_pipeline(scaler: ScalerName, log: bool) -> Pipeline:
    """Imputación + (log opcional) + escalado para columnas continuas."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if log:
        # log1p comprime la cola derecha (p. ej. glucosa).
        # feature_names_out="one-to-one" conserva el nombre de la columna.
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    steps.append(("scaler", SCALERS[scaler]()))
    return Pipeline(steps)


def _categorical_pipeline(encoder: OneHotEncoder) -> Pipeline:
    """Imputación por moda + encoder recibido (DRY para binarias y nominales)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder),
    ])


def build_preprocessor(
        scaler: ScalerName = "standard",
        log_cols: Sequence[str] = (),
) -> ColumnTransformer:
    """Construye el preprocesador SIN ajustar.

    Para evitar fuga de datos, quien lo use debe hacer fit solo con train
    y transform en val/test.

    Imputación: el dataset actual no tiene nulos, pero la API puede recibir
    datos incompletos; los imputers se ajustan con train como el resto.
    `Unknown` en smoking_status se mantiene como categoría (no es un nulo para sklearn).
    """
    invalid = set(log_cols) - set(NUMERIC_COLS)
    if invalid:
        raise ValueError(f"log_cols solo admite columnas numéricas: {sorted(invalid)}")

    plain_cols = [col for col in NUMERIC_COLS if col not in log_cols]

    transformers = [
        ("num", _numeric_pipeline(scaler, log=False), plain_cols),
        ("num_log", _numeric_pipeline(scaler, log=True), list(log_cols)),
        ("bin_num", SimpleImputer(strategy="most_frequent"), BINARY_NUM_COLS),
        # drop="if_binary": Male/Female → una sola columna 0/1
        ("bin_text", _categorical_pipeline(
            OneHotEncoder(drop="if_binary", sparse_output=False)
        ), BINARY_TEXT_COLS),
        # handle_unknown="ignore": una categoría nueva en la API no rompe la predicción
        ("nominal", _categorical_pipeline(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ), NOMINAL_COLS),
    ]
    # Se quitan los grupos vacíos (p. ej. num_log si no hay log_cols)
    transformers = [t for t in transformers if t[2]]

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,  # nombres limpios: "gender_Male", no "bin_text__gender_Male"
    )
    # Salida como DataFrame: nombres de columnas útiles para la importancia de variables
    return preprocessor.set_output(transform="pandas")


def save_preprocessor(preprocessor: ColumnTransformer, path: Path = PREPROCESSOR_PATH) -> Path:
    """Guarda un preprocesador YA AJUSTADO. Devuelve la ruta usada."""
    # Guardar uno sin ajustar sería un bug silencioso en la API: se corta aquí
    check_is_fitted(preprocessor)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(path: Path = PREPROCESSOR_PATH) -> ColumnTransformer:
    """Carga el preprocesador ajustado (lo usarán train.py y la API)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra el preprocesador en {path}. Ejecuta antes el entrenamiento."
        )
    return joblib.load(path)
