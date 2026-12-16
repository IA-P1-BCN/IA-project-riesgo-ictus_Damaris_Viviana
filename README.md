# Clasificación de ictus

Proyecto del bootcamp IA School (Factoría F5): modelo de clasificación que detecta
si un paciente ha tenido un ictus a partir de datos clínicos y demográficos.

**Demo:** https://riesgo-ictus-api.onrender.com/docs (la primera petición puede
tardar un minuto o más)

Solo el 5 % de los pacientes del dataset ha tenido un ictus. Un modelo que
respondiera siempre «no» acertaría el 95 % de las veces sin detectar ningún caso,
así que priorizamos el **recall** y la **PR-AUC**, no la accuracy.

> Proyecto educativo: no es un dispositivo médico ni sustituye un diagnóstico.

## Instalación

Probado con Python 3.14. Desde la raíz del repo:

```bash
python -m venv .venv
source .venv/bin/activate        # en fish: source .venv/bin/activate.fish
pip install -r requirements.txt
```

Ejecutar los tests (no necesitan el dataset: usan pacientes de prueba de
`tests/conftest.py` y el modelo publicado en `modelos/`):

```bash
python -m pytest
```

Qué cubren:

- **Preprocesado** (`test_preprocesado.py`): split estratificado y reproducible,
  imputación de nulos, categorías nuevas, y guardar/cargar el preprocesador.
- **API** (`test_api.py`, `test_schemas.py`): `/health` y `/predict` con el
  `TestClient` de FastAPI, con casos válidos e inválidos (422 que dice qué campo falla).
- **Base de datos** (`test_database.py`): creación de la tabla, guardado de
  predicciones y ruta configurable.
- **Modelos y evaluación**: red densa, umbral, métricas, tracking en MLflow y exportación.

## Estructura

```text
api/         API con FastAPI
app/         app web con Streamlit
data/        dataset (fuera de git)
docs/        diccionario de datos, experimentos y base de datos
modelos/     modelo publicado, preprocesador y umbral
notebooks/   calidad de datos y EDA
src/         preprocesado, entrenamiento, evaluación y exportación
tests/       tests con pytest
```

## Datos

El dataset no se versiona (`data/` está en `.gitignore`).

1. Descarga `stroke-dataset.csv` desde la [carpeta de Google Drive del enunciado](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2).
2. Guárdalo, sin cambiarle el nombre, en `data/raw/stroke-dataset.csv`.
3. Descripción de columnas: [`docs/data_dictionary.md`](docs/data_dictionary.md).

> La ruta esperada está definida en `RAW_DATA_PATH` (`src/config.py`).
> Si cambia, actualízala allí y en este apartado.

4981 pacientes y 11 columnas: 10 variables (edad, glucosa media, IMC, hipertensión,
enfermedad cardíaca, tabaquismo, etc.) y el objetivo `stroke`. Hay 248 casos de
ictus (4,98 %). Es una versión filtrada del
[dataset de Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Entrenar los modelos

Necesita el dataset. Cada ejecución se registra en MLflow:

```bash
python -m src.train_baseline
python -m src.train_imbalance
python -m src.train_nn
python -m src.run_overfitting
python -m src.compare_models
python -m src.cv_baseline
```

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

## Decisiones principales

- **Split estratificado 70/15/15** con semilla fija. El test se reserva para
  evaluar una sola vez el modelo final.
- **Sin fuga de datos:** el preprocesador se ajusta solo con train.
- **Desbalance:** `class_weight="balanced"`. SMOTE se descartó por peor PR-AUC y
  precisión.
- **Umbral:** el de mejor precisión entre los que alcanzan un recall de al menos
  0.80 en validación.
- **Overfitting:** dropout 0.5 y early stopping.
- **`Unknown` en `smoking_status`** se mantiene como categoría: se concentra en
  menores, así que no es un dato perdido al azar.

## Resultados en validación

Con el umbral ajustado en validación (recall ≥ 0.80) y 37 casos de ictus:

| Modelo | Umbral | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (referencia) | – | – | – | – | 0.51 | 0.05 |
| Regresión logística (`balanced`) | 0.447 | 0.838 | 0.127 | 0.221 | 0.821 | 0.163 |
| Regresión logística (`balanced`), CV 5 folds | 0.5 | 0.806 ± 0.070 | 0.137 ± 0.005 | 0.234 ± 0.011 | 0.835 ± 0.014 | 0.194 ± 0.008 |
| Red densa, dropout 0.5 | 0.49997 | 0.811 | 0.120 | 0.209 | 0.818 | 0.216 |

La fila de validación cruzada (#19) usa `StratifiedKFold` de 5 folds sobre
train + val y umbral 0.5, porque el ajustado se eligió en val. La ROC-AUC es
estable (± 0.014) y el recall es lo que más varía entre folds (± 0.070). La
PR-AUC media (0.194) es más alta que la de una sola validación, así que la
ventaja de la red en esa métrica es menor de lo que parecía.

**Conclusión:** los dos modelos rinden prácticamente igual. La regresión logística
es ligeramente mejor donde importa, con el umbral de trabajo: detecta 31 de 37
ictus frente a 30, con algo más de precisión y F1. La red solo gana en PR-AUC, que
es optimista (usó validación para el early stopping) y con 3 semillas baja a
0.204 ± 0.011. A igualdad de rendimiento, la logística es más simple e
interpretable. La diferencia es de un solo ictus (2,7 puntos de recall), dentro
del ruido. Detalle y resultados con umbral 0.5 en
[`docs/experiments.md`](docs/experiments.md).

### Modelo final

**Regresión logística con `class_weight="balanced"`** (run `logreg-class-weight`
de la #8, versión `logreg-balanced-v1`), publicada en `modelos/`.

- **Criterio:** recall ≥ 0.80 sin hundir la precisión. Rinde igual que la red y
  detecta un ictus más en validación; además es más simple e interpretable (#10).
- **Umbral de decisión: 0.447.** El de mejor precisión entre los que alcanzan
  recall ≥ 0.80 en validación. Se guarda en `modelos/metadata.json`.
- No se reentrena con train+val: el umbral se fija en val, que debe seguir sin verse.

Evaluado una sola vez en test con `python -m src.evaluate_final` (umbral 0.447):

| Conjunto | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Train | 0.868 | 0.135 | 0.233 | 0.851 | 0.208 |
| Validación | 0.838 | 0.127 | 0.221 | 0.821 | 0.163 |
| **Test** | **0.892** | **0.147** | **0.253** | **0.840** | **0.173** |
| Gap train − test | −0.024 | −0.013 | −0.020 | 0.011 | 0.035 |

En test detecta **33 de 37 ictus**, con 191 falsas alarmas entre 711 pacientes
sin ictus. Sin overfitting: los gaps de ROC-AUC y PR-AUC quedan por debajo del
aviso de 0.05. Que test salga algo mejor que validación es ruido (cada ictus son
2,7 puntos de recall): confirma el resultado, no lo mejora.

**Uso previsto:** cribado. Con ~1 ictus real de cada 7 alarmas, sirve para
priorizar pruebas, no para diagnosticar.

## Informe de rendimiento
 
Resumen del modelo final (regresión logística `balanced`, umbral 0.447) en
**test**, que el modelo no vio ni para entrenar ni para elegir el umbral.
Las figuras se generan con:
 
```fish
python -m src.report_performance
```
 
### Métricas en test
 
| Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.892 | 0.147 | 0.253 | 0.840 | 0.173 |
 
Comparación con train y validación en [Modelo final](#modelo-final).
 
### Matriz de confusión
 
![Matriz de confusión en test](docs/figures/confusion_matrix_test.png)
 
| | Predice sin ictus | Predice ictus |
|---|---|---|
| **Sin ictus (711)** | 520 correctos | 191 falsas alarmas |
| **Ictus (37)** | 4 no detectados | 33 detectados |
 
De cada 7 alarmas, más o menos 1 es un ictus real. Es el precio de detectar 9
de cada 10 casos: en cribado, un ictus no detectado es mucho peor que una
prueba de más.
 
### Variables más influyentes
 
*Permutation importance* en test: cuánto cae la PR-AUC al desordenar cada
variable (30 repeticiones). Cuanto más cae, más se apoya el modelo en ella.
 
![Permutation importance en test](docs/figures/permutation_importance.png)
 
| Variable | Caída de PR-AUC | Desviación |
|---|---|---|
| `age` | 0.124 | 0.007 |
| `work_type` | 0.027 | 0.022 |
| `smoking_status` | 0.013 | 0.010 |
| `heart_disease` | 0.007 | 0.004 |
| Resto | entre −0.013 y 0.004 | — |
 
- **La edad domina con diferencia:** es la única variable con un efecto claro y
  estable (caída de 0.124 con desviación de 0.007).
- `work_type` y `smoking_status` aportan algo, pero su desviación es casi tan
  grande como su efecto. Parte de su peso viene de la edad: `children` y
  `Unknown` se concentran en menores.
- Las demás quedan en torno a 0: con 37 ictus en test no se distingue su efecto
  del ruido. Un valor negativo no significa que "estorben", equivale a 0.
- Que `hypertension` o `avg_glucose_level` salgan cerca de 0 no quiere decir que
  no sean factores de riesgo: son más frecuentes en mayores, y el modelo ya recoge
  buena parte de esa información con `age`.
 
### Limitaciones
 
El modelo **clasifica, no predice el futuro**: dice si un perfil se parece al de
pacientes que ya han tenido un ictus. Ver la lista completa en
[Limitaciones](#limitaciones-1).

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

- `probability`: salida del modelo entre 0 y 1. No está calibrada: indica cuánto se
  parece el paciente a los casos de ictus, no un porcentaje real.
- `prediction`: 1 si `probability` llega al umbral, 0 si no.
- `threshold`: umbral de decisión, ajustado en validación para ese modelo.
- `model_version`: modelo que ha respondido.

`bmi` y `avg_glucose_level` son opcionales: si faltan, se imputan. Cualquier otro
dato que falte o no sea válido devuelve un error 422 que indica el campo.

### Historial de predicciones

Cada predicción se guarda en SQLite (`data/predictions.db`, fuera de git).
La ruta se configura en `.env` (ver `.env.example`):

```fish
cp .env.example .env
uvicorn api.main:app --reload --env-file .env
```

Esquema de la tabla y cómo consultarla: [docs/database.md](docs/database.md).

### Publicar otro modelo

Exporta a `modelos/` un run de tu MLflow local, con su preprocesador y su umbral
(necesita el dataset):

```fish
python -m src.export_model --run-id <id> --version <nombre>
```

## Ejecutar la API con Docker

Construir la imagen:

```bash
docker build -t ictus-api .
```

Arrancar el contenedor:

```bash
docker run --rm -p 8000:8000 ictus-api
```

Para conservar el historial de predicciones aunque se borre el contenedor,
guárdalo en un volumen:

```bash
docker run --rm -p 8000:8000 -v ictus-data:/app/data ictus-api
```

- Documentación interactiva: http://localhost:8000/docs
- Estado de la API: http://localhost:8000/health

Probar una predicción:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender": "Female", "age": 67, "hypertension": 0, "heart_disease": 1, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}'
```

Respuesta de ejemplo (los valores dependen de la versión del modelo):

```json
{"probability": 0.844, "prediction": 1, "threshold": 0.447, "model_version": "logreg-balanced-v1"}
```

Para usar otro puerto interno, define `PORT`:

```bash
docker run --rm -e PORT=10000 -p 8000:10000 ictus-api
```

El modelo se copia en la imagen al construirla: si cambia `modelos/`, hay que repetir `docker build`.

## Demo en línea

- Documentación interactiva: https://riesgo-ictus-api.onrender.com/docs

Está desplegada en el plan gratuito de Render, que se duerme tras 15 minutos
sin uso: la primera petición puede tardar un minuto o más.

El historial de predicciones no se conserva en la demo: se borra cada vez que el servicio se duerme, se reinicia o se vuelve a desplegar. Es una demo pública que guarda lo que se envía: no introduzcas datos de pacientes reales.

## App web (Streamlit)

Formulario en 3 pasos que llama a la API y muestra el resultado con un medidor:
la aguja en la zona coral indica riesgo alto (por encima del umbral del modelo).

Con la API en marcha (ver arriba), en otra terminal:

```fish
streamlit run app/streamlit_app.py
```

Se abre en http://localhost:8501. Para usar la API desplegada en Render:

```fish
env API_URL=https://riesgo-ictus-api.onrender.com streamlit run app/streamlit_app.py
```

![App de riesgo de ictus](docs/figures/app_streamlit.png)

Si la API no responde, la app muestra un aviso en vez de fallar. La puntuación
no es un porcentaje (el modelo no está calibrado) y la app recuerda que no es
un diagnóstico médico.

## Limitaciones

- **Clasifica, no predice el futuro:** indica si el perfil de un paciente se parece
  al de quienes ya han tenido un ictus, no su riesgo de sufrir uno más adelante.
- **Pocos positivos:** 248 en total y unos 37 en validación, así que las métricas
  varían mucho según el split.
- **Muchas falsas alarmas:** la precisión es baja, 0.127 en validación y 0.147 en test.
- **Pacientes jóvenes:** hay unos 8 casos de ictus en menores de 40 años, por lo
  que sus predicciones son poco fiables.
- **Dataset ya filtrado** respecto al original de Kaggle, sin información sobre
  cómo se rellenaron los valores de `bmi` que faltaban.

## Equipo

- Damaris Castro ([@damcb1](https://github.com/damcb1))
- Viviana Andrango ([@alvi103-png](https://github.com/alvi103-png))