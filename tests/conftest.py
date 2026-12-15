"""Fixtures compartidas: pytest las encuentra sin importarlas."""

import numpy as np
import pandas as pd
import pytest

from api.schemas import PatientData

N_PATIENTS = 80
SEED = 42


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


@pytest.fixture
def patient_payload() -> dict:
    """Un paciente válido: el mismo ejemplo que se ve en /docs.

    dict() hace una copia, para que un test pueda modificarlo sin afectar a otros.
    """
    return dict(PatientData.model_config["json_schema_extra"]["example"])
