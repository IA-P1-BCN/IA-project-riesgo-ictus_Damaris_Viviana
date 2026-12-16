# Base de datos de predicciones (#23)

Cada petición válida a `POST /predict` se guarda con su resultado en una base de
datos SQLite: un único archivo, sin servidor. Las peticiones con error 422 no se
guardan, porque no llegan a predecir.

## Configuración

La ruta del archivo se lee de la variable de entorno `PREDICTIONS_DB_PATH`
(ver `.env.example`). Si no está definida, se usa `data/predictions.db`.
SQLite no tiene usuario ni contraseña; si se cambiara a PostgreSQL, sus
credenciales irían en esa misma variable, en `.env`, nunca en el código.

La tabla se crea sola al arrancar la API. Si ya existe, no se toca.

## Tabla `predictions`

| Columna | Tipo | Nulo | Descripción |
|---|---|---|---|
| `id` | INTEGER | no | Clave primaria, autoincremental |
| `created_at` | TEXT | no | Fecha y hora UTC, formato ISO 8601 |
| `age` | REAL | no | Edad en años |
| `avg_glucose_level` | REAL | sí | Glucosa media (mg/dL). NULL si no se envió |
| `bmi` | REAL | sí | Índice de masa corporal. NULL si no se envió |
| `hypertension` | INTEGER | no | 0 / 1 |
| `heart_disease` | INTEGER | no | 0 / 1 |
| `gender` | TEXT | no | `Female`, `Male` |
| `ever_married` | TEXT | no | `Yes`, `No` |
| `Residence_type` | TEXT | no | `Urban`, `Rural` |
| `work_type` | TEXT | no | `Private`, `Self-employed`, `children`, `Govt_job` |
| `smoking_status` | TEXT | no | `never smoked`, `formerly smoked`, `smokes`, `Unknown` |
| `probability` | REAL | no | Salida del modelo, entre 0 y 1 (no calibrada) |
| `prediction` | INTEGER | no | 1 si `probability` >= `threshold` |
| `threshold` | REAL | no | Umbral del modelo que respondió |
| `model_version` | TEXT | no | Versión del modelo que respondió |

Los datos del paciente se guardan tal como llegan, sin imputar: un NULL en
`bmi` significa que no se envió.

## Consultar los datos

```fish
sqlite3 data/predictions.db "SELECT created_at, age, probability, prediction FROM predictions ORDER BY id DESC LIMIT 5;"
```

## Limitaciones

- En Render (plan gratuito) el disco se borra en cada reinicio o despliegue:
  el historial no se conserva allí.
- Se guardan datos clínicos. Aunque no hay nombres, en un uso real habría que
  cumplir el RGPD (consentimiento, plazo de conservación, acceso restringido).