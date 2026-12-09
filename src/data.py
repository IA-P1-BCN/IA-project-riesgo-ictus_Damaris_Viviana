from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el dataset original sin transformarlo.

    La limpieza NO va aquí (SRP): se hará en src/preprocesado.py.
    `path` es parametrizable para poder usar un CSV pequeño en tests.
    """
    path = Path(path)  # acepta str o Path
    if not path.exists():
        # Error explícito: data/ no está en el repo, así que el mensaje
        # le dice a quien clone el repo qué hacer.
        raise FileNotFoundError(
            f"No se encuentra el dataset en {path}. "
            "Descárgalo siguiendo la sección 'Datos' del README."
        )
    return pd.read_csv(path)
