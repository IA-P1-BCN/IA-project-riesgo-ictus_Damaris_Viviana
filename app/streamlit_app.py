"""App web de riesgo de ictus (#15).

Formulario en 3 pasos que llama a la API y muestra el resultado.

Uso, desde la raíz del repo (con la API en marcha):
    streamlit run app/streamlit_app.py
"""

import streamlit as st

# Nombres de los pasos, en orden. La posición en la lista es el número de paso.
PASOS = ["Sobre ti", "Salud", "Estilo de vida"]

st.set_page_config(page_title="Riesgo de ictus", layout="centered")

# Streamlit vuelve a ejecutar el script entero en cada clic.
# session_state es lo único que sobrevive entre ejecuciones: ahí guardamos el paso.
if "paso" not in st.session_state:
    st.session_state.paso = 0


def ir_atras() -> None:
    """Retrocede un paso (callback de botón: se ejecuta antes de volver a pintar)."""
    st.session_state.paso -= 1


def ir_siguiente() -> None:
    """Avanza un paso."""
    st.session_state.paso += 1


# --- Cabecera ---
st.title("Calcula el riesgo de ictus")
st.caption("Tres pasos cortos. Herramienta educativa: no es un diagnóstico médico.")

paso = st.session_state.paso
ultimo = len(PASOS) - 1

# Barra de progreso: (paso + 1) / 3 da 0.33, 0.66 y 1.0
st.progress((paso + 1) / len(PASOS), text=f"Paso {paso + 1} de {len(PASOS)} · {PASOS[paso]}")

# --- Contenido del paso actual ---
with st.container(border=True):
    st.subheader(PASOS[paso])
    st.write("Aquí irán los campos de este paso.")  # los añadimos en el paso 3

# --- Navegación ---
col_atras, _, col_siguiente = st.columns([1, 2, 1])  # el hueco del medio empuja los botones a los lados
with col_atras:
    # En el primer paso no hay a dónde volver
    st.button("Atrás", on_click=ir_atras, disabled=paso == 0)
with col_siguiente:
    if paso < ultimo:
        st.button("Siguiente", on_click=ir_siguiente, type="primary")
    else:
        st.button("Calcular riesgo", type="primary")  # la conectamos a la API en el paso 4