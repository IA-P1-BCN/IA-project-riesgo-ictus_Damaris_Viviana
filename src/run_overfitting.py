"""Experimentos de control del overfitting (issue #9).

Uso, desde la raíz del repo:
    python -m src.run_overfitting

Entrena la red con varias formas de regularizar (o ninguna) y muestra una
tabla comparativa. Cada config es un run de MLflow con tags issue=9 y
experiment=overfitting-control para filtrarlos en la UI.
Todo se evalúa en validación; el test no se toca (#13).
"""

import argparse

import pandas as pd

from src.model_nn import NNConfig
from src.train_nn import main as train_and_log

# Etiqueta legible → config. Cada una cambia una sola cosa respecto a otra,
# para poder atribuir el efecto: sin control → +early stopping → +dropout → ...
# El dropout va explícito en todas: si cambia el valor por defecto de NNConfig,
# el grid de la #9 sigue siendo el mismo.
CONFIGS: dict[str, NNConfig] = {
    "sin control": NNConfig(dropout_rate=0.0, early_stopping=False),
    "solo early stopping": NNConfig(dropout_rate=0.0),
    "dropout 0.3 (red #7)": NNConfig(dropout_rate=0.3),
    "dropout 0.5": NNConfig(dropout_rate=0.5),
    "dropout 0.3 + L2": NNConfig(dropout_rate=0.3, l2=1e-3),
    "red pequeña (8)": NNConfig(hidden_units=(8,), dropout_rate=0.3),
}

TAGS = {"issue": "9", "experiment": "overfitting-control"}

# Columnas de la tabla: rendimiento en val y gap de las métricas de ranking
SUMMARY_COLS = [
    "val_pr_auc", "val_roc_auc", "val_recall", "gap_pr_auc", "gap_roc_auc", "evaluated_epoch",
]


# Comprobación de robustez: la ganadora provisional frente a la referencia (#7).
# Con ~37 positivos, una diferencia de PR-AUC con una sola semilla puede ser azar.
SEED_CHECK = ("dropout 0.5", "dropout 0.3 (red #7)")
SEEDS = (42, 1, 2)
SEED_COLS = ["val_pr_auc", "val_roc_auc", "gap_pr_auc"]


def run_all(configs: dict[str, NNConfig] = CONFIGS) -> pd.DataFrame:
    """Entrena y registra cada config. Devuelve una fila por config."""
    results = {
        # El tag variant guarda la etiqueta legible junto al run en MLflow.
        label: train_and_log(config, extra_tags={**TAGS, "variant": label})
        for label, config in configs.items()
    }
    return pd.DataFrame.from_dict(results, orient="index")


def run_seed_check(
        labels: tuple[str, ...] = SEED_CHECK, seeds: tuple[int, ...] = SEEDS,
) -> pd.DataFrame:
    """Entrena cada config con varias semillas. Una fila por (config, semilla)."""
    rows = []
    for label in labels:
        for seed in seeds:
            result = train_and_log(
                CONFIGS[label],
                # Otro valor de experiment: estos runs se filtran aparte del grid.
                extra_tags={**TAGS, "experiment": "overfitting-seeds", "variant": label},
                seed=seed,
            )
            rows.append({"variant": label, "seed": seed, **result})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimentos de overfitting (#9)")
    parser.add_argument(
        "--seeds", action="store_true",
        help="Repite la ganadora y la referencia con varias semillas.",
    )
    args = parser.parse_args()

    if args.seeds:
        results = run_seed_check()
        summary = results.groupby("variant")[SEED_COLS].agg(["mean", "std"])
        print(f"\nRobustez con semillas {SEEDS} (val, media y desviación):")
    else:
        summary = run_all()[SUMMARY_COLS].sort_values("val_pr_auc", ascending=False)
        print("\nControl del overfitting (val, umbral 0.5), ordenado por PR-AUC:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
