"""Comparativa de estrategias contra el desbalance (issue #8).

Uso, desde la raíz del repo:
    python -m src.train_imbalance

Misma regresión logística que el baseline (#6) con tres estrategias:
sin compensar, class_weight="balanced" y SMOTE. Cada una se evalúa en val con
el umbral por defecto (0.5) y con un umbral ajustado para TARGET_RECALL.
El test no se toca: se reserva para el modelo final (#13).
"""

import mlflow
from imblearn.over_sampling import SMOTE
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

from src.config import DEFAULT_THRESHOLD, RANDOM_STATE, TARGET_RECALL
from src.data import load_raw_data
from src.evaluation import find_threshold_for_recall
from src.preprocesado import ScalerName, build_preprocessor, split_data
from src.tracking import log_evaluation, log_preprocessor, setup_mlflow

# Misma configuración que el baseline y la red, para comparar en igualdad
SCALER: ScalerName = "standard"
LOG_COLS: tuple[str, ...] = ()
MAX_ITER = 1000

# Estrategias a comparar: nombre -> (class_weight, ¿usar SMOTE?)
STRATEGIES: dict[str, tuple[str | None, bool]] = {
    "none": (None, False),
    "class-weight": ("balanced", False),
    "smote": (None, True),
}


def train_and_log(splits, strategy: str) -> dict[str, dict[str, float]]:
    """Entrena una estrategia y registra sus métricas con ambos umbrales."""
    class_weight, use_smote = STRATEGIES[strategy]

    with mlflow.start_run(run_name=f"logreg-{strategy}"):
        mlflow.set_tags({"issue": "8", "model_type": "logistic_regression"})
        mlflow.log_params({
            "strategy": strategy,
            "scaler": SCALER,
            "log_cols": list(LOG_COLS),
            "class_weight": str(class_weight),  # str: MLflow no registra None
            "smote": use_smote,
            "max_iter": MAX_ITER,
            "target_recall": TARGET_RECALL,
        })

        # fit SOLO con train; val solo se transforma (sin fuga de datos)
        preprocessor = build_preprocessor(scaler=SCALER, log_cols=LOG_COLS)
        X_train = preprocessor.fit_transform(splits.X_train)
        X_val = preprocessor.transform(splits.X_val)
        y_train = splits.y_train

        if use_smote:
            # SMOTE inventa positivos SOLO en train: val debe seguir siendo "real"
            X_train, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)

        model = LogisticRegression(
            class_weight=class_weight, max_iter=MAX_ITER, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        y_val_proba = model.predict_proba(X_val)[:, 1]

        # 1) Umbral por defecto: métricas val_recall, val_precision...
        default = log_evaluation("val", splits.y_val, y_val_proba, DEFAULT_THRESHOLD)

        # 2) Umbral ajustado en val: métricas val_tuned_recall, val_tuned_precision...
        threshold = find_threshold_for_recall(splits.y_val, y_val_proba)
        tuned = log_evaluation("val_tuned", splits.y_val, y_val_proba, threshold)

        log_preprocessor(preprocessor)
        signature = infer_signature(X_train.head(), model.predict_proba(X_train.head()))
        mlflow.sklearn.log_model(model, name="model", signature=signature)

    return {"default": {"threshold": DEFAULT_THRESHOLD, **default},
            "tuned": {"threshold": threshold, **tuned}}


def main() -> None:
    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split que #6 y #7 (semilla fija)

    # Tabla resumen en consola, lista para copiar a docs/experiments.md
    print(f"\n{'estrategia':<14}{'umbral':<10}{'thr':>6}{'recall':>8}{'prec':>7}{'f1':>7}{'pr_auc':>8}")
    for strategy in STRATEGIES:
        results = train_and_log(splits, strategy)
        for label, m in results.items():
            print(f"{strategy:<14}{label:<10}{m['threshold']:>6.3f}{m['recall']:>8.3f}"
                  f"{m['precision']:>7.3f}{m['f1']:>7.3f}{m['pr_auc']:>8.3f}")


if __name__ == "__main__":
    main()