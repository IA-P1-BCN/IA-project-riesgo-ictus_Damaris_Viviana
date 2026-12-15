"""API de predicción de ictus (#14).

Uso, desde la raíz del repo:
    uvicorn api.main:app --reload

Documentación interactiva en http://127.0.0.1:8000/docs
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, Request

from api.schemas import HealthResponse, PatientData, PredictionResponse
from src.predictor import StrokePredictor, load_bundle


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo una sola vez, al arrancar.

    Si falta o está corrupto, la API no arranca: el fallo se ve en el
    despliegue y no en la primera petición.
    """
    app.state.predictor = load_bundle()
    yield


app = FastAPI(
    title="API de riesgo de ictus",
    description=(
        "Clasifica si un paciente ha tenido un ictus a partir de sus datos clínicos. "
        "Proyecto educativo: no es un dispositivo médico ni sustituye un diagnóstico."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def get_predictor(request: Request) -> StrokePredictor:
    """Dependencia: los tests la sustituyen por un predictor falso."""
    return request.app.state.predictor


PredictorDep = Annotated[StrokePredictor, Depends(get_predictor)]


@app.get("/health")
def health(predictor: PredictorDep) -> HealthResponse:
    """Responde si la API está en marcha y con qué modelo."""
    return HealthResponse(
        model_type=predictor.metadata.model_type,
        model_version=predictor.metadata.version,
    )


# def y no async def: predecir ocupa CPU. FastAPI ejecuta las funciones
# normales en otro hilo, así que /health sigue respondiendo mientras tanto.
@app.post("/predict")
def predict(patient: PatientData, predictor: PredictorDep) -> PredictionResponse:
    """Devuelve la probabilidad y la clase para un paciente."""
    X_raw = pd.DataFrame([patient.model_dump()])  # una fila, datos en bruto
    y_proba = predictor.predict_proba(X_raw)
    return PredictionResponse(
        # float() e int(): de tipos de NumPy a tipos nativos
        probability=float(y_proba[0]),
        prediction=int(predictor.classify(y_proba)[0]),
        threshold=predictor.metadata.threshold,
        model_version=predictor.metadata.version,
    )
