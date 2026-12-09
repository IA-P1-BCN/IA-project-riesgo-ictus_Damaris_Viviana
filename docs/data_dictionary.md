# Diccionario de datos – Stroke Dataset

- **Fuente del fichero:** carpeta de Google Drive del enunciado (ver sección "Datos" del README).
- **Descripción de columnas:** [Kaggle – fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Ruta local:** definida en `RAW_DATA_PATH` (`src/config.py`)
- **Dimensiones:** 4981 filas × 11 columnas
- **Variable objetivo:** `stroke`

> Este documento solo **describe** las columnas. El análisis de calidad
> (nulos, valores raros, decisiones) está en `notebooks/00_data_quality.ipynb`.

## Columnas

| Columna | Descripción (Kaggle) | Tipo pandas | Tipo semántico | Valores posibles / rango |
|---|---|---|---|---|
| `gender` | Género del paciente | str | binaria (texto) | `Female`, `Male` |
| `age` | Edad del paciente (años) | float64 | numérica continua | 0.08 – 82 (decimales en bebés) |
| `hypertension` | 0 si no tiene hipertensión, 1 si la tiene | int64 | binaria | `0`, `1` |
| `heart_disease` | 0 si no tiene enfermedad cardíaca, 1 si la tiene | int64 | binaria | `0`, `1` |
| `ever_married` | Si el paciente ha estado casado alguna vez | str | binaria (texto) | `Yes`, `No` |
| `work_type` | Tipo de trabajo | str | categórica nominal | `Private`, `Self-employed`, `children`, `Govt_job` |
| `Residence_type` | Tipo de zona de residencia | str | binaria (texto) | `Urban`, `Rural` |
| `avg_glucose_level` | Nivel medio de glucosa en sangre (unidad no indicada; previsiblemente mg/dL) | float64 | numérica continua | 55.12 – 271.74 |
| `bmi` | Índice de masa corporal (kg/m²) | float64 | numérica continua | 14.0 – 48.9 |
| `smoking_status` | Relación con el tabaco. `Unknown` = información no disponible | str | categórica nominal | `never smoked`, `formerly smoked`, `smokes`, `Unknown` |
| `stroke` | 1 si el paciente ha tenido un ictus, 0 si no | int64 | binaria (**target**) | `0`, `1` |

## Diferencias con la versión de Kaggle

Este fichero no es el original de Kaggle (5110 × 12). Diferencias observadas:

- No incluye la columna `id`.
- `gender` no contiene la categoría `Other`.
- `work_type` no contiene la categoría `Never_worked`.
- `bmi` no tiene nulos y su rango está acotado a 14 – 48.9.

Todo indica que es una versión ya filtrada. Sus implicaciones se analizan en el notebook de calidad.