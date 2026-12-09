# Clasificación de ictus

Proyecto del bootcamp IA School (Factoría F5): modelo de clasificación para detectar
si un paciente ha tenido un ictus.

## Datos

El dataset no se versiona (`data/` está en `.gitignore`).

1. Descarga `stroke-dataset.csv` desde la [carpeta de Google Drive del enunciado](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2).
2. Guárdalo, sin cambiarle el nombre, en `data/raw/stroke-dataset.csv`.
3. Descripción de columnas: [`docs/data_dictionary.md`](docs/data_dictionary.md).

> La ruta esperada está definida en `RAW_DATA_PATH` (`src/config.py`).
> Si cambia, actualízala allí y en este apartado.

## Seguimiento de experimentos (MLflow)

Tracking local con backend SQLite (`mlflow.db`) y artefactos en `mlartifacts/` (ambos fuera de git).

Uso en código:

```python
import mlflow
from src.tracking import setup_mlflow, log_evaluation

setup_mlflow()
with mlflow.start_run(run_name="baseline-logreg"):
    mlflow.log_params({...})
    log_evaluation("val", y_val, y_val_proba)
```

Lanzar la UI desde la raíz del repo y abrir http://127.0.0.1:5001:

```fish
mlflow ui --backend-store-uri "sqlite:///$PWD/mlflow.db" --port 5001
```