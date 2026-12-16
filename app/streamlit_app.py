"""App web de riesgo de ictus (#15).

Formulario en 3 pasos que llama a la API y muestra el resultado.

Uso, desde la raíz del repo (con la API en marcha):
    streamlit run app/streamlit_app.py
"""

import os

import requests
import streamlit as st

# Dirección de la API. En local, la de uvicorn; para usar la desplegada:
#   API_URL=https://riesgo-ictus-api.onrender.com streamlit run app/streamlit_app.py
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
# Render (plan gratis) se duerme y tarda hasta ~1 min en despertar: margen amplio
TIMEOUT_SEGUNDOS = 90

# Nombres de los pasos, en orden. La posición en la lista es el número de paso.
PASOS = ["Sobre ti", "Salud", "Estilo de vida"]

# Valor con el que empieza cada campo. Las claves se llaman igual que en la API
# (PatientData), así luego enviamos el diccionario tal cual. None = vacío.
VALORES_INICIALES = {
    "age": None,
    "gender": "Female",
    "ever_married": "No",
    "Residence_type": "Urban",
    "hypertension": 0,
    "heart_disease": 0,
    "avg_glucose_level": None,
    "bmi": None,
    "work_type": "Private",
    "smoking_status": "never smoked",
}

# La API espera valores en inglés; al usuario le mostramos el texto en español.
# Clave = valor de la API, valor = lo que se ve en pantalla.
SEXO = {"Female": "Mujer", "Male": "Hombre"}
SI_NO_TEXTO = {"Yes": "Sí", "No": "No"}
RESIDENCIA = {"Urban": "Urbana", "Rural": "Rural"}
TRABAJO = {
    "Private": "Empresa privada",
    "Self-employed": "Autónomo/a",
    "Govt_job": "Sector público",
    "children": "Menor de edad",
}
TABACO = {
    "never smoked": "Nunca ha fumado",
    "formerly smoked": "Exfumador/a",
    "smokes": "Fuma",
    "Unknown": "Prefiero no decirlo",
}
SI_NO_NUMERO = {1: "Sí", 0: "No"}  # hypertension y heart_disease van como 0/1

st.set_page_config(page_title="Riesgo de ictus", layout="centered")

# Streamlit vuelve a ejecutar el script entero en cada clic.
# session_state es lo único que sobrevive entre ejecuciones: ahí guardamos el paso.
if "paso" not in st.session_state:
    st.session_state.paso = 0

# Cada campo vive en session_state con su nombre como clave.
# Ojo: Streamlit borra el valor de un widget cuando deja de pintarse (al cambiar de paso).
# Reasignarlo a sí mismo en cada ejecución le dice "este valor es mío, no lo borres".
# IMPORTANTE: esto va ANTES de crear cualquier widget.
for campo, valor in VALORES_INICIALES.items():
    st.session_state[campo] = st.session_state.get(campo, valor)


def ir_atras() -> None:
    """Retrocede un paso (callback de botón: se ejecuta antes de volver a pintar)."""
    st.session_state.paso -= 1
    # Si vuelve atrás es para cambiar datos: el resultado anterior ya no vale
    st.session_state.pop("resultado", None)


def ir_siguiente() -> None:
    """Avanza un paso."""
    st.session_state.paso += 1


def pintar_sobre_ti() -> None:
    """Paso 1: datos personales."""
    col1, col2 = st.columns(2)
    with col1:
        st.number_input(
            "Edad",
            key="age",
            min_value=0.0,
            max_value=120.0,
            step=1.0,
            placeholder="Ej.: 67",
        )
        st.selectbox(
            "¿Alguna vez casado/a?",
            options=list(SI_NO_TEXTO),
            key="ever_married",
            format_func=SI_NO_TEXTO.get,
        )
    with col2:
        # options = claves en inglés; format_func decide qué texto se ve
        st.selectbox("Sexo", options=list(SEXO), key="gender", format_func=SEXO.get)
        st.selectbox(
            "Zona de residencia",
            options=list(RESIDENCIA),
            key="Residence_type",
            format_func=RESIDENCIA.get,
        )


def pintar_salud() -> None:
    """Paso 2: salud. Glucosa e IMC son opcionales: si se dejan vacíos, la API los imputa."""
    col1, col2 = st.columns(2)
    with col1:
        st.radio(
            "¿Tiene hipertensión?",
            options=[1, 0],
            key="hypertension",
            format_func=SI_NO_NUMERO.get,
            horizontal=True,
        )
        st.number_input(
            "Glucosa media (mg/dL), si la sabes",
            key="avg_glucose_level",
            min_value=20.0,
            max_value=1000.0,
            step=1.0,
            placeholder="Opcional",
        )
    with col2:
        st.radio(
            "¿Tiene enfermedad cardíaca?",
            options=[1, 0],
            key="heart_disease",
            format_func=SI_NO_NUMERO.get,
            horizontal=True,
        )
        st.number_input(
            "IMC, si lo sabes",
            key="bmi",
            min_value=10.0,
            max_value=100.0,
            step=0.1,
            placeholder="Opcional",
        )


def pintar_estilo_de_vida() -> None:
    """Paso 3: trabajo y tabaco."""
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox(
            "Tipo de trabajo",
            options=list(TRABAJO),
            key="work_type",
            format_func=TRABAJO.get,
        )
    with col2:
        st.selectbox(
            "Tabaquismo",
            options=list(TABACO),
            key="smoking_status",
            format_func=TABACO.get,
        )


def pedir_prediccion(datos: dict) -> dict:
    """Envía los datos a POST /predict y devuelve la respuesta de la API.

    Lanza una excepción de requests si no hay conexión o la API responde con error.
    """
    respuesta = requests.post(
        f"{API_URL}/predict", json=datos, timeout=TIMEOUT_SEGUNDOS
    )
    respuesta.raise_for_status()  # 4xx o 5xx -> HTTPError
    return (
        respuesta.json()
    )  # {"probability", "prediction", "threshold", "model_version"}


# Una función por paso, en el mismo orden que PASOS
PINTAR_PASO = [pintar_sobre_ti, pintar_salud, pintar_estilo_de_vida]


# --- Cabecera ---
st.title("Calcula el riesgo de ictus")
st.caption("Tres pasos cortos. Herramienta educativa: no es un diagnóstico médico.")

paso = st.session_state.paso
ultimo = len(PASOS) - 1

# Barra de progreso: (paso + 1) / 3 da 0.33, 0.66 y 1.0
st.progress(
    (paso + 1) / len(PASOS), text=f"Paso {paso + 1} de {len(PASOS)} · {PASOS[paso]}"
)

# --- Contenido del paso actual ---
with st.container(border=True):
    st.subheader(PASOS[paso])
    PINTAR_PASO[paso]()  # llama a la función del paso actual

# --- Navegación ---
calcular = False  # se pone a True solo si se pulsa "Calcular riesgo"
col_atras, _, col_siguiente = st.columns(
    [1, 2, 1]
)  # el hueco del medio empuja los botones a los lados
with col_atras:
    # En el primer paso no hay a dónde volver
    st.button("Atrás", on_click=ir_atras, disabled=paso == 0)
with col_siguiente:
    if paso < ultimo:
        # La edad es obligatoria: sin ella no se puede salir del paso 1
        falta_edad = paso == 0 and st.session_state.age is None
        st.button(
            "Siguiente", on_click=ir_siguiente, type="primary", disabled=falta_edad
        )
    else:
        calcular = st.button("Calcular riesgo", type="primary")

# --- Llamada a la API ---
if calcular:
    # Un diccionario con los 10 campos, sacados de session_state con sus nombres de la API
    datos = {campo: st.session_state[campo] for campo in VALORES_INICIALES}
    try:
        with st.spinner(
            "Calculando... (si la API estaba dormida, puede tardar un minuto)"
        ):
            st.session_state.resultado = pedir_prediccion(datos)
    except (requests.ConnectionError, requests.Timeout):
        st.error(
            "No se ha podido conectar con la API. Comprueba que está en marcha e inténtalo de nuevo."
        )
    except requests.HTTPError as error:
        if error.response.status_code == 422:
            st.error("Algún dato no es válido. Revisa los pasos anteriores.")
        else:
            st.error("La API ha tenido un problema. Inténtalo de nuevo en un momento.")

# --- Resultado (provisional: en el paso 5 lo cambiamos por el medidor) ---
if "resultado" in st.session_state:
    st.write(st.session_state.resultado)
