"""Baseline con regresión logística (issue #6).

Uso, desde la raíz del repo:
    python -m src.train_baseline

Entrena dos variantes (sin y con class_weight="balanced") y registra cada una
como un run de MLflow. Se evalúa SOLO en validación: el test se reserva para
el modelo final (#13).
"""

import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_raw_data
from src.preprocesado import ScalerName, build_preprocessor, split_data
from src.tracking import log_evaluation, log_preprocessor, setup_mlflow

# Misma configuración que la red (#7), para comparar los modelos en igualdad.
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()

# Variantes a probar: None = sin compensar el desbalance.
CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")

# Suficiente para que converja; el valor por defecto (100) puede quedarse corto.
MAX_ITER = 1000


def run_name(class_weight: str | None) -> str:
    """Nombre legible del run en la UI, p. ej. 'logreg-balanced'."""
    return f"logreg-{class_weight or 'none'}"


def train_and_log(splits, class_weight: str | None) -> dict[str, float]:
    """Ajusta preprocesador + regresión logística y lo registra todo en un run."""
    with mlflow.start_run(run_name=run_name(class_weight)):
        mlflow.set_tags({"issue": "6", "model_type": "logistic_regression"})
        mlflow.log_params({
            "scaler": SCALER,
            "log_cols": list(LOG_COLS),
            "class_weight": str(class_weight),  # str: MLflow no registra None
            "max_iter": MAX_ITER,
        })

        # fit SOLO con train; val solo se transforma (sin fuga de datos)
        preprocessor = build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)
        X_train = preprocessor.fit_transform(splits.X_train)
        X_val = preprocessor.transform(splits.X_val)

        model = LogisticRegression(
            class_weight=class_weight, max_iter=MAX_ITER, random_state=RANDOM_STATE
        )
        model.fit(X_train, splits.y_train)

        # [:, 1] = probabilidad de la clase positiva (ictus)
        y_val_proba = model.predict_proba(X_val)[:, 1]
        metrics = log_evaluation("val", splits.y_val, y_val_proba, DEFAULT_THRESHOLD)

        # Cada run guarda su preprocesador y su modelo: no se pisan con la red
        log_preprocessor(preprocessor)
        signature = infer_signature(X_train.head(), model.predict_proba(X_train.head()))
        mlflow.sklearn.log_model(model, name="model", signature=signature)

    return metrics


def main() -> None:
    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split que la red (semilla fija)

    for class_weight in CLASS_WEIGHTS:
        metrics = train_and_log(splits, class_weight)
        print(f"\n{run_name(class_weight)} | métricas en val (umbral {DEFAULT_THRESHOLD}):")
        for name, value in metrics.items():
            print(f"  {name:<10} {value:.3f}")


if __name__ == "__main__":
    main()