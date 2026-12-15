"""Tests de la validación de entrada (api/schemas.py)."""

import pytest
from pydantic import ValidationError

from api.schemas import PatientData
from src.config import FEATURE_COLS


def test_fields_match_model_features():
    """Si cambian las features del modelo, el contrato de la API debe cambiar."""
    assert set(PatientData.model_fields) == set(FEATURE_COLS)


def test_accepts_every_dataset_category(patients):
    """Todo lo que hay en el dataset debe ser una entrada válida."""
    for record in patients.to_dict(orient="records"):
        PatientData(**record)


@pytest.mark.parametrize("field", ["bmi", "avg_glucose_level"])
def test_optional_measurements(patient_payload, field):
    """Estas dos medidas pueden venir como null o no venir."""
    assert getattr(PatientData(**{**patient_payload, field: None}), field) is None

    del patient_payload[field]
    assert getattr(PatientData(**patient_payload), field) is None


@pytest.mark.parametrize("field", sorted(set(FEATURE_COLS) - {"bmi", "avg_glucose_level"}))
def test_other_fields_are_required(patient_payload, field):
    del patient_payload[field]

    with pytest.raises(ValidationError, match=field):
        PatientData(**patient_payload)


@pytest.mark.parametrize(("field", "value"), [
    ("age", -1),
    ("age", 670),                  # errata típica: 67.0 sin el punto
    ("bmi", 0),
    ("hypertension", 2),
    ("hypertension", None),        # el preprocesador dejaría pasar un NaN
    ("gender", "Other"),           # el preprocesador lanzaría un error
    ("work_type", "Never_worked"),  # el preprocesador lo ignoraría sin avisar
    ("bmii", 30),                  # campo mal escrito
])
def test_invalid_values_are_rejected(patient_payload, field, value):
    with pytest.raises(ValidationError, match=field):
        PatientData(**{**patient_payload, field: value})
