"""Informe de rendimiento del modelo final (#16).

Uso, desde la raíz del repo:
    python -m src.report_performance

Genera dos figuras en docs/figures/ para el README:
- confusion_matrix_test.png: matriz de confusión en test con el umbral del modelo.
- permutation_importance.png: qué variables pesan más en las predicciones.

No ajusta nada: describe el modelo ya publicado en modelos/ (#13).
"""

import matplotlib

matplotlib.use("Agg")  # sin ventanas: solo guardamos PNG

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score

from src.config import FEATURE_COLS, PROJECT_ROOT, RANDOM_STATE
from src.data import load_raw_data
from src.predictor import StrokePredictor, load_bundle
from src.preprocesado import split_data

FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
N_REPEATS = 30  # muchas repeticiones: con 37 ictus, el resultado varía bastante


def permutation_importance(
    predictor: StrokePredictor, X: pd.DataFrame, y: pd.Series,
    n_repeats: int = N_REPEATS, seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Cuánto cae la PR-AUC al desordenar cada variable (en bruto).

    Si al barajar una columna el modelo empeora mucho, es que la usaba mucho.
    """
    rng = np.random.default_rng(seed)  # semilla fija: mismo resultado siempre
    base = average_precision_score(y, predictor.predict_proba(X))

    rows = []
    for col in FEATURE_COLS:
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            # Barajamos SOLO esta columna: rompe su relación con el ictus
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            score = average_precision_score(y, predictor.predict_proba(X_perm))
            drops.append(base - score)  # caída respecto al modelo intacto
        rows.append({"feature": col, "mean": np.mean(drops), "std": np.std(drops)})

    # De más a menos importante
    return pd.DataFrame(rows).sort_values("mean", ascending=False, ignore_index=True)


def plot_confusion_matrix(y_true, y_pred, threshold: float) -> None:
    """Guarda la matriz de confusión con nombres legibles."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["Sin ictus", "Ictus"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Valor real")
    ax.set_title(f"Matriz de confusión en test (umbral {threshold:.3f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame) -> None:
    """Barras horizontales con su desviación (error)."""
    data = importance.iloc[::-1]  # la más importante arriba
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(data["feature"], data["mean"], xerr=data["std"], color="#5cc8d0")
    ax.axvline(0, color="grey", linewidth=0.8)  # 0 = no aporta nada
    ax.set_xlabel("Caída de PR-AUC al desordenar la variable")
    ax.set_title("Permutation importance en test")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    splits = split_data(load_raw_data())  # mismo split (semilla fija) que siempre
    predictor = load_bundle()             # el modelo que sirve la API
    threshold = predictor.metadata.threshold

    # 1) Matriz de confusión en test con el umbral fijado en val
    y_pred = predictor.classify(predictor.predict_proba(splits.X_test))
    plot_confusion_matrix(splits.y_test, y_pred, threshold)

    # 2) Importancia de las variables en test
    importance = permutation_importance(predictor, splits.X_test, splits.y_test)
    plot_importance(importance)

    # Tabla en consola, lista para copiar al README
    print(importance.to_string(index=False, float_format="%.3f"))
    print(f"\nFiguras guardadas en {FIGURES_DIR}")


if __name__ == "__main__":
    main()