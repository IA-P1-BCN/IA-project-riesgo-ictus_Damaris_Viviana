"""App web de riesgo de ictus (#15).

Formulario en 3 pasos que llama a la API y muestra el resultado.

Uso, desde la raíz del repo (con la API en marcha):
    streamlit run app/streamlit_app.py
"""

import math
import os

import requests
import streamlit as st

# Dirección de la API. En local, la de uvicorn; para usar la desplegada:
#   API_URL=https://riesgo-ictus-api.onrender.com streamlit run app/streamlit_app.py
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
# Render (plan gratis) se duerme y tarda hasta ~1 min en despertar: margen amplio
TIMEOUT_SEGUNDOS = 90

# Colores del medidor (los mismos del tema de .streamlit/config.toml)
COLOR_BAJO = "#5cc8d0"  # turquesa: por debajo del umbral
COLOR_ALTO = "#ff8a65"  # coral: por encima del umbral
COLOR_AGUJA = "#eef3f7"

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


def reiniciar() -> None:
    """Vuelve al paso 1 con el formulario vacío (callback del botón "Empezar de nuevo")."""
    st.session_state.paso = 0
    st.session_state.pop("resultado", None)
    # Dentro de un callback sí podemos cambiar el valor de los widgets:
    # todavía no se han pintado en esta ejecución.
    for campo, valor in VALORES_INICIALES.items():
        st.session_state[campo] = valor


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


def punto_en_arco(valor: float, radio: float) -> tuple[float, float]:
    """Convierte un valor 0-1 en un punto (x, y) del semicírculo.

    0 es el extremo izquierdo, 1 el derecho. El centro está en (150, 150).
    En SVG la y crece hacia abajo, por eso restamos el seno.
    """
    angulo = math.pi * valor  # 0 -> 0 rad, 1 -> pi rad (180 grados)
    x = 150 - radio * math.cos(angulo)
    y = 150 - radio * math.sin(angulo)
    return round(x, 1), round(y, 1)


def svg_medidor(probabilidad: float, umbral: float) -> str:
    """Dibuja el medidor: arco turquesa hasta el umbral, coral después, y la aguja."""
    ux, uy = punto_en_arco(umbral, 120)  # donde cambia de color el arco
    ax, ay = punto_en_arco(probabilidad, 100)  # punta de la aguja (algo más corta)
    return f"""
<svg viewBox="0 0 300 175" width="300" role="img"
     aria-label="Medidor de riesgo: puntuación {probabilidad:.2f}, umbral {umbral:.3f}">
  <!-- "A 120 120 0 0 1" = arco de radio 120 en sentido horario -->
  <path d="M30 150 A120 120 0 0 1 {ux} {uy}" fill="none" stroke="{COLOR_BAJO}" stroke-width="26"/>
  <path d="M{ux} {uy} A120 120 0 0 1 270 150" fill="none" stroke="{COLOR_ALTO}" stroke-width="26"/>
  <line x1="150" y1="150" x2="{ax}" y2="{ay}" stroke="{COLOR_AGUJA}" stroke-width="5" stroke-linecap="round"/>
  <circle cx="150" cy="150" r="10" fill="{COLOR_AGUJA}"/>
  <text x="18" y="172" font-size="14" font-family="sans-serif" fill="#b8c4cf">bajo</text>
  <text x="258" y="172" font-size="14" font-family="sans-serif" fill="#b8c4cf">alto</text>
</svg>"""


def mostrar_resultado(resultado: dict) -> None:
    """Pinta la tarjeta de resultado con el medidor y una explicación sencilla."""
    probabilidad = resultado["probability"]
    umbral = resultado["threshold"]
    riesgo_alto = resultado["prediction"] == 1  # la API ya compara con el umbral

    with st.container(border=True):
        col_medidor, col_texto = st.columns([1, 1.3], vertical_alignment="center")
        with col_medidor:
            st.image(
                svg_medidor(probabilidad, umbral)
            )  # st.image también acepta un SVG en texto
        with col_texto:
            if riesgo_alto:
                st.markdown("### :orange[Riesgo alto]")
                st.write(
                    "Su perfil se parece al de personas que han tenido un ictus. "
                    "Conviene revisar los factores de riesgo con un profesional sanitario."
                )
            else:
                st.markdown("### :blue[Riesgo bajo]")
                st.write(
                    "Su perfil no se parece al de las personas que han tenido un ictus "
                    "en nuestros datos. Aun así, cuidar la salud siempre suma."
                )
            # Diferencia con el umbral: positiva = por encima, negativa = por debajo
            distancia = probabilidad - umbral
            # La probabilidad no está calibrada: la mostramos como puntuación, nunca como %
            st.metric(
                "Puntuación (de 0 a 1)",
                f"{probabilidad:.2f}",
                delta=f"{distancia:+.2f} respecto al umbral",
                delta_color="inverse",  # subir el riesgo es "malo": en rojo; bajar, en verde
                help="Ordena a los pacientes por riesgo. No es un porcentaje de probabilidad.",
            )
            st.caption(
                f"Umbral del modelo: {umbral:.3f} · modelo {resultado['model_version']}"
            )

    st.info(
        "Esto no es un diagnóstico médico. Ante cualquier síntoma o duda, consulta a un profesional."
    )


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

# --- Resultado ---
if "resultado" in st.session_state:
    mostrar_resultado(st.session_state.resultado)
    st.button("Empezar de nuevo", on_click=reiniciar)
