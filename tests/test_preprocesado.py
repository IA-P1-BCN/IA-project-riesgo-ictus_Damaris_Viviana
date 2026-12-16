"""Tests del preprocesado (src/preprocesado.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.config import FEATURE_COLS, TARGET
from src.preprocesado import build_preprocessor, load_preprocessor, save_preprocessor, split_data


@pytest.fixture
def patients_with_target(patients) -> pd.DataFrame:
    """Los pacientes de conftest + la columna objetivo.

    Un ictus de cada 5 (20 %): suficientes positivos para estratificar en tres conjuntos.
    """
    df = patients.copy()  # copia: no tocar la fixture original
    df[TARGET] = [1 if i % 5 == 0 else 0 for i in range(len(df))]
    return df


def test_split_keeps_every_patient_exactly_once(patients_with_target):
    """Ningún paciente se pierde ni se repite entre train, val y test."""
    splits = split_data(patients_with_target)

    # Juntamos los índices de los tres conjuntos y los comparamos con los originales
    all_ids = list(splits.X_train.index) + list(splits.X_val.index) + list(splits.X_test.index)
    assert sorted(all_ids) == sorted(patients_with_target.index)


def test_split_is_stratified(patients_with_target):
    """Los tres conjuntos mantienen la proporción de ictus del total (20 %)."""
    splits = split_data(patients_with_target)

    for y in (splits.y_train, splits.y_val, splits.y_test):
        # approx: con pocos pacientes no sale un 20 % exacto, damos ±5 puntos
        assert y.mean() == pytest.approx(0.20, abs=0.05)


def test_split_is_reproducible(patients_with_target):
    """Misma semilla, mismo split: imprescindible para comparar modelos."""
    first = split_data(patients_with_target)
    second = split_data(patients_with_target)

    assert first.X_test.index.equals(second.X_test.index)


def test_split_uses_only_feature_columns(patients_with_target):
    """El objetivo no se cuela en X (sería fuga de datos) y las columnas van en orden fijo."""
    splits = split_data(patients_with_target)

    assert list(splits.X_train.columns) == FEATURE_COLS
    assert TARGET not in splits.X_train.columns

# --- build_preprocessor ---

@pytest.fixture
def fitted_preprocessor(patients):
    """Preprocesador ajustado con los pacientes de conftest (hace de train)."""
    return build_preprocessor().fit(patients)


def test_preprocessor_outputs_clean_column_names(fitted_preprocessor, patients):
    """Binarias en una sola columna 0/1 y nombres sin prefijos del ColumnTransformer."""
    X = fitted_preprocessor.transform(patients)

    assert "gender_Male" in X.columns
    assert "gender_Female" not in X.columns  # drop="if_binary" deja una sola columna
    assert "smoking_status_Unknown" in X.columns  # Unknown es una categoría, no un nulo
    assert not any("__" in col for col in X.columns)


def test_scaler_centers_training_data(fitted_preprocessor, patients):
    """StandardScaler aprende la media de los datos de ajuste: ahí la deja en 0."""
    X = fitted_preprocessor.transform(patients)

    assert X["age"].mean() == pytest.approx(0, abs=1e-9)


def test_missing_values_are_imputed(fitted_preprocessor, patients):
    """La API puede recibir nulos: tras transformar no debe quedar ningún NaN."""
    incomplete = patients.head(3).copy()
    incomplete.loc[:, ["bmi", "avg_glucose_level", "smoking_status"]] = np.nan

    X = fitted_preprocessor.transform(incomplete)

    assert not X.isna().any().any()  # ni un solo NaN en toda la tabla


def test_unknown_category_does_not_break(fitted_preprocessor, patients):
    """Una categoría nunca vista se ignora: todas sus columnas one-hot quedan a 0."""
    new_patient = patients.head(1).copy()
    new_patient["work_type"] = "Never_worked"

    X = fitted_preprocessor.transform(new_patient)

    work_type_cols = [col for col in X.columns if col.startswith("work_type_")]
    assert (X[work_type_cols] == 0).all().all()


def test_log_cols_only_accepts_numeric_columns():
    """Pedir log de una columna de texto es un error de configuración: falla al construir."""
    # pytest.raises: el test pasa SOLO si dentro salta ese error
    with pytest.raises(ValueError, match="gender"):
        build_preprocessor(log_cols=["gender"])


# --- save_preprocessor / load_preprocessor ---

def test_save_refuses_unfitted_preprocessor(tmp_path):
    """Guardar uno sin ajustar rompería la API en silencio: se corta al guardar."""
    with pytest.raises(NotFittedError):
        save_preprocessor(build_preprocessor(), tmp_path / "preprocessor.joblib")


def test_save_and_load_give_same_result(fitted_preprocessor, patients, tmp_path):
    """Lo que se carga transforma igual que lo que se guardó."""
    path = save_preprocessor(fitted_preprocessor, tmp_path / "preprocessor.joblib")
    loaded = load_preprocessor(path)

    pd.testing.assert_frame_equal(
        loaded.transform(patients), fitted_preprocessor.transform(patients)
    )


def test_load_missing_file_gives_clear_error(tmp_path):
    """Si falta el archivo, el error explica qué hacer."""
    with pytest.raises(FileNotFoundError, match="entrenamiento"):
        load_preprocessor(tmp_path / "no_existe.joblib")