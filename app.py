import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ===== CONFIG UI =====
st.set_page_config(page_title="Sistema Aeronáutico IA", layout="centered")

st.title("✈️ Sistema de Riesgo Aeronáutico")
st.caption("Predicción de Evento + Severidad + Probabilidad")

# ===== CARGA MODELOS =====
model_evento = pickle.load(open("model_evento.pkl", "rb"))
model_sev = pickle.load(open("model_severidad.pkl", "rb"))
le_dict = pickle.load(open("encoders.pkl", "rb"))

# ===== INPUTS =====
clima = st.selectbox("🌦️ Clima", ["IMC", "VMC", "Lluvia"])
altitud = st.selectbox("🏔️ Altitud", ["Alta", "Baja"])
fase = st.selectbox("✈️ Fase de vuelo", ["Despegue", "Aterrizaje", "Aproximacion"])

# ===== BOTÓN =====
if st.button("📊 Calcular riesgo", type="primary"):

    entrada = pd.DataFrame([{
        "Clima": clima,
        "Altitud": altitud,
        "FaseVuelo": fase
    }])

    # encoding
    for col in entrada.columns:
        if col in le_dict:
            val = entrada[col].iloc[0]
            if val in le_dict[col].classes_:
                entrada[col] = le_dict[col].transform([val])
            else:
                entrada[col] = 0

    entrada = entrada.astype(float)

    # predicción
    evento_num = model_evento.predict(entrada)[0]
    sev_num = model_sev.predict(entrada)[0]

    evento = le_dict["Evento"].inverse_transform([evento_num])[0]
    severidad = le_dict["Severidad"].inverse_transform([sev_num])[0]

    evento_prob = np.max(model_evento.predict_proba(entrada))
    sev_prob = np.max(model_sev.predict_proba(entrada))

    riesgo = (evento_prob + sev_prob) / 2

    # ===== RESULTADOS =====
    st.markdown("---")
    st.subheader("📊 RESULTADOS")

    col1, col2, col3 = st.columns(3)

    col1.metric("📌 Evento", evento)
    col2.metric("⚠️ Severidad", severidad)
    col3.metric("📈 Riesgo", f"{riesgo:.2f}")

    # ===== COLORES UX =====
    if riesgo < 0.4:
        st.success("🟢 Riesgo Bajo")
    elif riesgo < 0.7:
        st.warning("🟡 Riesgo Medio")
    else:
        st.error("🔴 Riesgo Alto")