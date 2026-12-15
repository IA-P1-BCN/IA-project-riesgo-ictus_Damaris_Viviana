"""Experimentos de control del overfitting (issue #9).

Uso, desde la raíz del repo:
    python -m src.run_overfitting

Entrena la red con varias formas de regularizar (o ninguna) y muestra una
tabla comparativa. Cada config es un run de MLflow con tags issue=9 y
experiment=overfitting-control para filtrarlos en la UI.
Todo se evalúa en validación; el test no se toca (#13).
"""

import pandas as pd

from src.model_nn import NNConfig
from src.train_nn import main as train_and_log

# Etiqueta legible → config. Cada una cambia una sola cosa respecto a otra,
# para poder atribuir el efecto: sin control → +early stopping → +dropout → ...
CONFIGS: dict[str, NNConfig] = {
    "sin control": NNConfig(dropout_rate=0.0, early_stopping=False),
    "solo early stopping": NNConfig(dropout_rate=0.0),
    "dropout 0.3 (red #7)": NNConfig(),
    "dropout 0.5": NNConfig(dropout_rate=0.5),
    "dropout 0.3 + L2": NNConfig(l2=1e-3),
    "red pequeña (8)": NNConfig(hidden_units=(8,)),
}

TAGS = {"issue": "9", "experiment": "overfitting-control"}

# Columnas de la tabla: rendimiento en val y gap de las métricas de ranking
SUMMARY_COLS = [
    "val_pr_auc", "val_roc_auc", "val_recall", "gap_pr_auc", "gap_roc_auc", "evaluated_epoch",
]


def run_all(configs: dict[str, NNConfig] = CONFIGS) -> pd.DataFrame:
    """Entrena y registra cada config. Devuelve una fila por config."""
    results = {
        # El tag variant guarda la etiqueta legible junto al run en MLflow.
        label: train_and_log(config, extra_tags={**TAGS, "variant": label})
        for label, config in configs.items()
    }
    return pd.DataFrame.from_dict(results, orient="index")


def main() -> None:
    summary = run_all()[SUMMARY_COLS].sort_values("val_pr_auc", ascending=False)
    print("\nControl del overfitting (val, umbral 0.5), ordenado por PR-AUC:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
