"""Evaluación final en test del modelo publicado en modelos/ (#13).

Uso, desde la raíz del repo:
    python -m src.evaluate_final

Es la ÚNICA vez que se usa el test. Se evalúa el modelo tal cual lo sirve la
API (load_bundle), con su umbral ya fijado en validación: aquí no se ajusta nada.
"""

import mlflow
from sklearn.metrics import confusion_matrix

from src.data import load_raw_data
from src.predictor import load_bundle
from src.preprocesado import split_data
from src.tracking import log_evaluation, log_overfitting_gap, setup_mlflow


def main() -> None:
    setup_mlflow()
    splits = split_data(load_raw_data())  # mismo split (semilla fija) que al entrenar
    predictor = load_bundle()             # el mismo modelo que carga la API
    meta = predictor.metadata

    # Los tres conjuntos en bruto: el predictor aplica él mismo el preprocesador
    sets = {
        "train": (splits.X_train, splits.y_train),
        "val": (splits.X_val, splits.y_val),
        "test": (splits.X_test, splits.y_test),
    }

    with mlflow.start_run(run_name="final-test"):
        mlflow.set_tags({
            "issue": "13",
            "model_type": meta.model_type,
            "model_version": meta.version,
            "source_run_id": meta.run_id,  # el run de MLflow del que sale el modelo
        })

        # Mismo umbral en los tres conjuntos: el que se fijó en val
        results = {}
        for name, (X, y) in sets.items():
            y_proba = predictor.predict_proba(X)
            results[name] = log_evaluation(name, y, y_proba, meta.threshold)

        # Gap train − test (en MLflow aparece como gap_pr_auc, gap_recall...)
        gap = log_overfitting_gap(results["train"], results["test"])

        # Matriz de confusión de test en números: ¿cuántos ictus detecta?
        y_test_pred = predictor.classify(predictor.predict_proba(splits.X_test))
        tn, fp, fn, tp = confusion_matrix(splits.y_test, y_test_pred).ravel()

    # Tabla en consola, lista para copiar al README
    print(f"\n{meta.version} ({meta.model_type}) | umbral {meta.threshold:.3f}")
    print(f"{'conjunto':<10}{'recall':>8}{'prec':>7}{'f1':>7}{'roc_auc':>9}{'pr_auc':>8}")
    for name, m in {**results, "gap":  gap}.items():
        print(f"{name:<10}{m['recall']:>8.3f}{m['precision']:>7.3f}{m['f1']:>7.3f}"
              f"{m['roc_auc']:>9.3f}{m['pr_auc']:>8.3f}")
    print(f"\nTest: detecta {tp} de {tp + fn} ictus | {fp} falsas alarmas | {tn} negativos correctos")


if __name__ == "__main__":
    main()