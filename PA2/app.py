import streamlit as st
import joblib
import numpy as np

# Configuración de la página
st.set_page_config(page_title="Predicción HAR - ISIL", layout="centered")

# Carga de artefactos
try:
    model = joblib.load("modelos/random_forest_har.pkl")
    mapa = joblib.load("idx_to_activity.pkl")
except Exception as e:
    st.error("Error al cargar los modelos. Asegúrate de que la carpeta 'modelos/' exista.")

# Sidebar institucional
st.sidebar.title("Datos del Estudiante")
st.sidebar.write("**Nombre:** Franco Sebastián Olaya Gonzaga")
st.sidebar.write("**Código ISIL:** 73244460")
st.sidebar.markdown("[🔗 Enlace al cuaderno de Colab](https://colab.research.google.com/drive/11mrnI_7DF-cSpXr_hLrKcEa7ArVaebIL?usp=sharing)")

st.title("🏃‍♂️ Clasificador de Actividad Física (HAR)")
st.write("Ingresa los datos de los sensores del smartphone para predecir la actividad.")

# Campos de entrada
cols = st.columns(2)
inputs = []
for i in range(6):
    val = cols[i%2].number_input(f"Variable de sensor {i+1}", value=0.0, step=0.01)
    inputs.append(val)

# Botón de predicción
if st.button("🔮 Predecir Actividad"):
    datos = np.array([inputs])
    pred = model.predict(datos)
    resultado = mapa[pred[0]]
    st.success(f"La actividad detectada es: **{resultado}**")