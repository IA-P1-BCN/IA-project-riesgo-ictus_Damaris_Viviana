from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "stroke-dataset.csv"

TARGET = "stroke"

# --- Split ---
RANDOM_STATE = 42   # semilla fija: mismo split en cada ejecución y en cada equipo
TEST_SIZE = 0.15    # proporción sobre el total
VAL_SIZE = 0.15     # proporción sobre el total (no sobre lo que queda tras el test)

# --- Grupos de columnas (ver docs/data_dictionary.md) ---
NUMERIC_COLS = ["age", "avg_glucose_level", "bmi"]
BINARY_NUM_COLS = ["hypertension", "heart_disease"]           # ya vienen como 0/1
BINARY_TEXT_COLS = ["gender", "ever_married", "Residence_type"]  # texto → 0/1
NOMINAL_COLS = ["work_type", "smoking_status"]                # → one-hot

# Todas las features, en orden fijo: el modelo y la API las esperan así
FEATURE_COLS = NUMERIC_COLS + BINARY_NUM_COLS + BINARY_TEXT_COLS + NOMINAL_COLS

# --- Artefactos ---
MODELS_DIR = PROJECT_ROOT / "modelos"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

# --- MLflow ---
# Backend en SQLite dentro del repo (ignorado por *.db en .gitignore).
# Ruta absoluta: funciona igual lanzando desde la raíz o desde notebooks/
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"  # ya ignorado en .gitignore
MLFLOW_EXPERIMENT_NAME = "stroke-classification"

# Umbral de decisión por defecto; se ajustará en val para el desbalance (#8)
DEFAULT_THRESHOLD = 0.5

# Recall mínimo que exigimos al elegir el umbral (#8).
# En cribado de ictus, un caso no detectado (FN) es mucho peor que una falsa alarma (FP).
TARGET_RECALL = 0.80

# --- Control del overfitting (#9) ---
# Gap train − val a partir del cual se avisa: 0.05 = 5 puntos (criterio del enunciado).
# Un aviso se explica en el informe; nunca se corrige mirando el test.
OVERFITTING_GAP_WARNING = 0.05
# Métricas que deciden el aviso: las de ranking no dependen del umbral de
# decisión (que se ajusta aparte con find_threshold_for_recall, #8).
GAP_METRICS = ("roc_auc", "pr_auc")
