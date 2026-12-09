# Diccionario de datos – Stroke Prediction Dataset

- **Fuente:** [Kaggle – fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Fichero:** `data/raw/healthcare-dataset-stroke-data.csv` (ver sección "Datos" del README)
- **Dimensiones:** 5110 filas × 12 columnas
- **Variable objetivo:** `stroke`

> Este documento solo **describe** las columnas. Los problemas de calidad
> (nulos, valores raros, decisiones) están en `notebooks/00_data_quality.ipynb`.

| Columna | Descripción (Kaggle) | Tipo pandas | Tipo semántico | Valores posibles / rango |
|---|---|---|---|---|
| `id` | Identificador único del paciente | int64 | identificador | Entero único; sin valor predictivo |
| `gender` | Género del paciente | object | categórica nominal | `Male`, `Female`, `Other` |
| `age` | Edad del paciente (años) | float64 | numérica continua | 0.08 – 82 (decimales en menores de 2 años) |
| `hypertension` | 0 si no tiene hipertensión, 1 si la tiene | int64 | binaria | `0`, `1` |
| `heart_disease` | 0 si no tiene enfermedad cardíaca, 1 si la tiene | int64 | binaria | `0`, `1` |
| `ever_married` | Si el paciente ha estado casado alguna vez | object | binaria (texto) | `Yes`, `No` |
| `work_type` | Tipo de trabajo | object | categórica nominal | `Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked` |
| `Residence_type` | Tipo de zona de residencia | object | binaria (texto) | `Urban`, `Rural` |
| `avg_glucose_level` | Nivel medio de glucosa en sangre | float64 | numérica continua | ≈ 55 – 272 (unidad no indicada en Kaggle; previsiblemente mg/dL) |
| `bmi` | Índice de masa corporal (kg/m²) | float64 | numérica continua | ≈ 10 – 98; contiene nulos (`N/A` en el CSV) |
| `smoking_status` | Relación con el tabaco. `Unknown` = información no disponible | object | categórica nominal | `never smoked`, `formerly smoked`, `smokes`, `Unknown` |
| `stroke` | 1 si el paciente ha tenido un ictus, 0 si no | int64 | binaria (**target**) | `0`, `1` (~5 % positivos) |