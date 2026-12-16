"""Búsqueda de hiperparámetros de la red (issue #12).

Uso, desde la raíz del repo:
    python -m src.run_experiments --author viviana
    python -m src.run_experiments --author damaris

Cada run cambia UNA cosa respecto a la red de la #9 (16-8, dropout 0.5,
lr 1e-3, pesos balanced). Todos registran el umbral 0.5 y el ajustado.
Todo se evalúa en validación; el test no se toca (#13).
"""

import argparse
from typing import NamedTuple

import pandas as pd

from src.model_nn import NNConfig
from src.train_nn import ClassWeightMode, main as train_and_log


class Experiment(NamedTuple):
    """Un experimento: hiperparámetros de la red + cómo pesar las clases."""
    config: NNConfig
    class_weight_mode: ClassWeightMode = "balanced"


# Autora → {etiqueta legible → experimento}
EXPERIMENTS: dict[str, dict[str, Experiment]] = {
    "viviana": {  # learning rate y pesos de clase
        "referencia (#9)": Experiment(NNConfig()),
        "lr 3e-3": Experiment(NNConfig(learning_rate=3e-3)),
        "lr 3e-4": Experiment(NNConfig(learning_rate=3e-4)),
        "sin pesos de clase": Experiment(NNConfig(), "none"),
        "pesos suaves": Experiment(NNConfig(), "soft"),
    },
    "damaris": {  # arquitectura y dropout
        "red 32-16": Experiment(NNConfig(hidden_units=(32, 16))),
        "red 8": Experiment(NNConfig(hidden_units=(8,))),
        "dropout 0.3": Experiment(NNConfig(dropout_rate=0.3)),
    },
}

TAGS = {"issue": "12", "experiment": "hyperparam-search"}

# Columnas de la tabla: ranking (AUC), decisión con umbral ajustado y gap
SUMMARY_COLS = [
    "val_pr_auc", "val_roc_auc", "tuned_threshold",
    "val_tuned_recall", "val_tuned_precision", "val_tuned_f1", "gap_pr_auc",
]


def run_all(author: str) -> pd.DataFrame:
    """Entrena y registra los experimentos de una autora. Una fila por run."""
    results = {}
    for label, exp in EXPERIMENTS[author].items():
        tags = {
            **TAGS,
            "author": author,  # para saber quién hizo cada run
            "variant": label,
            # Tag reservado de MLflow: sustituye el nombre del run. Sin él,
            # los runs de learning rate se llamarían igual que la referencia.
            "mlflow.runName": f"exp12-{author}-{label}",
        }
        results[label] = train_and_log(
            exp.config, extra_tags=tags, class_weight_mode=exp.class_weight_mode,
        )
    return pd.DataFrame.from_dict(results, orient="index")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimentos de hiperparámetros (#12)")
    # choices: argparse rechaza cualquier autora que no esté en EXPERIMENTS
    parser.add_argument("--author", required=True, choices=sorted(EXPERIMENTS))
    args = parser.parse_args()

    table = run_all(args.author)
    # to_string() y no to_markdown(): este último necesita la librería tabulate
    print("\n" + table[SUMMARY_COLS].round(3).to_string())


if __name__ == "__main__":
    main()