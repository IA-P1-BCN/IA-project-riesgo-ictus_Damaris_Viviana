"""Validación cruzada del baseline (issue #19).

Uso, desde la raíz del repo:
    python -m src.cv_baseline

Evalúa la regresión logística con class_weight="balanced" (la elegida en la #8)
con StratifiedKFold de 5 folds sobre train + val, y reporta cada métrica como
media ± desviación. El test no se toca: sigue reservado para el modelo final (#13).
"""

import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_raw_data
from src.preprocesado import ScalerName, build_preprocessor, split_data
from src.tracking import setup_mlflow

# Misma configuración que en #6, #8 y #10: así los números son comparables
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()
MAX_ITER = 1000
N_SPLITS = 5

# Nombre en nuestras tablas -> nombre del scorer de scikit-learn.
# recall, precision y f1 usan el umbral 0.5 (model.predict).
SCORING = {
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def build_pipeline() -> Pipeline:
    """Preprocesador + modelo en un solo objeto.

    Así cross_validate ajusta el preprocesador SOLO con la parte de
    entrenamiento de cada fold: sin fuga de datos.
    """
    return Pipeline([
        ("preprocessor", build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)),
        ("model", LogisticRegression(
            class_weight="balanced", max_iter=MAX_ITER, random_state=RANDOM_STATE
        )),
    ])


def cross_validate_baseline(X: pd.DataFrame, y: pd.Series) -> dict[str, np.ndarray]:
    """Devuelve {métrica: array con el valor de cada fold}."""
    # shuffle=True + semilla: folds mezclados pero reproducibles.
    # Stratified: cada fold mantiene el ~5 % de ictus.
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(build_pipeline(), X, y, cv=cv, scoring=SCORING)
    # scikit-learn llama "test_" a la parte evaluada de cada fold
    # (no es nuestro test): quitamos ese prefijo
    return {name: scores[f"test_{name}"] for name in SCORING}


def print_markdown_table(scores: dict[str, np.ndarray]) -> None:
    """Imprime la tabla en Markdown, lista para pegar en docs/experiments.md."""
    folds = " | ".join(f"Fold {i}" for i in range(1, N_SPLITS + 1))
    print(f"\n| Métrica | {folds} | Media ± desv. |")
    print("|---" * (N_SPLITS + 2) + "|")
    for name, values in scores.items():
        per_fold = " | ".join(f"{v:.3f}" for v in values)
        print(f"| {name} | {per_fold} | {values.mean():.3f} ± {values.std():.3f} |")


def main() -> None:
    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split de siempre (semilla fija)

    # Juntamos train + val: la validación cruzada hace sus propios cortes
    X = pd.concat([splits.X_train, splits.X_val])
    y = pd.concat([splits.y_train, splits.y_val])

    with mlflow.start_run(run_name="cv-logreg-balanced"):
        mlflow.set_tags({"issue": "19", "model_type": "logistic_regression"})
        mlflow.log_params({
            "n_splits": N_SPLITS,
            "class_weight": "balanced",
            "max_iter": MAX_ITER,
            "scaler": SCALER,
            "threshold": DEFAULT_THRESHOLD,
        })

        scores = cross_validate_baseline(X, y)
        for name, values in scores.items():
            mlflow.log_metrics({
                f"cv_{name}_mean": float(values.mean()),
                f"cv_{name}_std": float(values.std()),
            })

    print(f"Validación cruzada ({N_SPLITS} folds) sobre {len(y)} pacientes, {int(y.sum())} con ictus")
    print_markdown_table(scores)


if __name__ == "__main__":
    main()