"""Tests de la definición de experimentos de la #9 (no entrena nada)."""

from src.run_overfitting import CONFIGS, SEED_CHECK
from src.train_nn import run_name


def test_every_config_has_a_unique_run_name():
    names = [run_name(config) for config in CONFIGS.values()]

    assert len(names) == len(set(names))


def test_includes_uncontrolled_reference():
    """La conclusión 'antes y después' necesita un run sin ningún control."""
    assert any(
        config.dropout_rate == 0 and config.l2 == 0 and not config.early_stopping
        for config in CONFIGS.values()
    )


def test_seed_check_uses_existing_configs():
    """Si se renombra una etiqueta en CONFIGS, falla aquí y no tras minutos entrenando."""
    assert set(SEED_CHECK) <= CONFIGS.keys()
