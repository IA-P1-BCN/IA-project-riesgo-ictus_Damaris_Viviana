"""Contrato de la API: qué recibe y qué devuelve (#14).

Los campos de PatientData se llaman igual que las columnas del dataset
(FEATURE_COLS, ver docs/data_dictionary.md): así no hay que traducir nombres.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# 0/1 como en el dataset
BinaryFlag = Literal[0, 1]


class PatientData(BaseModel):
    """Datos en bruto de un paciente, sin preprocesar.

    Los límites numéricos descartan errores de tecleo, no pacientes atípicos:
    son más amplios que los del dataset de entrenamiento.
    """

    model_config = ConfigDict(
        # Un campo mal escrito da error. Sin esto, "bmii" se ignoraría y el bmi
        # se imputaría sin avisar.
        extra="forbid",
        json_schema_extra={"example": {
            "age": 67,
            "avg_glucose_level": 228.69,
            "bmi": 36.6,
            "hypertension": 0,
            "heart_disease": 1,
            "gender": "Male",
            "ever_married": "Yes",
            "Residence_type": "Urban",
            "work_type": "Private",
            "smoking_status": "formerly smoked",
        }},
    )

    age: float = Field(ge=0, le=120, description="Edad en años")
    # Los dos únicos campos opcionales: son medidas que pueden faltar, y el
    # preprocesador las imputa con la mediana de train.
    avg_glucose_level: float | None = Field(
        default=None, ge=20, le=1000,
        description="Glucosa media en sangre (mg/dL). Si falta, se imputa.",
    )
    bmi: float | None = Field(
        default=None, ge=10, le=100,
        description="Índice de masa corporal (kg/m²). Si falta, se imputa.",
    )
    hypertension: BinaryFlag = Field(description="1 si tiene hipertensión")
    heart_disease: BinaryFlag = Field(description="1 si tiene enfermedad cardíaca")
    # Literal y no str: con una categoría desconocida el preprocesador falla
    # (gender) o la ignora sin avisar (work_type). Aquí es un 422 claro.
    gender: Literal["Female", "Male"]
    ever_married: Literal["Yes", "No"]
    Residence_type: Literal["Urban", "Rural"]
    work_type: Literal["Private", "Self-employed", "children", "Govt_job"]
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


class PredictionResponse(BaseModel):
    """Resultado de la predicción para un paciente."""

    probability: float = Field(
        ge=0, le=1,
        description=(
            "Salida del modelo entre 0 y 1. No está calibrada: el modelo se entrena "
            "dando más peso a los ictus, así que sirve para ordenar pacientes por "
            "riesgo, no como porcentaje real."
        ),
    )
    prediction: BinaryFlag = Field(description="1 si probability >= threshold")
    threshold: float = Field(description="Umbral de decisión de este modelo")
    model_version: str


class HealthResponse(BaseModel):
    """Estado del servicio y modelo que está sirviendo."""

    status: Literal["ok"] = "ok"
    model_type: str
    model_version: str
    