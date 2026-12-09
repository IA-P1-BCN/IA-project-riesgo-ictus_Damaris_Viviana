from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURE_COLS, RANDOM_STATE, TARGET, TEST_SIZE, VAL_SIZE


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