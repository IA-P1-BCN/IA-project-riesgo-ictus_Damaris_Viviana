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

## API de predicción (FastAPI)

Sirve el modelo publicado en `modelos/`, que sí está en git: no hace falta el
dataset ni MLflow para usarla.

Instalar dependencias y lanzarla desde la raíz del repo:

```fish
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Documentación interactiva, con un ejemplo ya relleno: http://127.0.0.1:8000/docs

| Endpoint | Qué hace |
|---|---|
| `GET /health` | Indica que la API está en marcha y qué modelo usa |
| `POST /predict` | Recibe los datos de un paciente y devuelve probabilidad y clase |

Ejemplo:

```fish
curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
        "age": 67, "avg_glucose_level": 228.69, "bmi": 36.6,
        "hypertension": 0, "heart_disease": 1, "gender": "Male",
        "ever_married": "Yes", "Residence_type": "Urban",
        "work_type": "Private", "smoking_status": "formerly smoked"
    }'
```

La respuesta incluye:

- `probability`: salida del modelo entre 0 y 1. No está calibrada: sirve para
  ordenar pacientes por riesgo, no como porcentaje real.
- `prediction`: 1 si `probability` llega al umbral, 0 si no.
- `threshold`: umbral de decisión, ajustado en validación para ese modelo.
- `model_version`: modelo que ha respondido.

`bmi` y `avg_glucose_level` son opcionales: si faltan, se imputan. Cualquier otro
dato que falte o no sea válido devuelve un error 422 que indica el campo.

### Publicar otro modelo

Exporta a `modelos/` un run de tu MLflow local, con su preprocesador y su umbral
(necesita el dataset):

```fish
python -m src.export_model --run-id <id> --version <nombre>
```

> Proyecto educativo: no es un dispositivo médico ni sustituye un diagnóstico.