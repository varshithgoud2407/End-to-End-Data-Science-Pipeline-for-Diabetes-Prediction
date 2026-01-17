import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/xgb_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

st.title("🩺 Diabetes Risk Prediction (ML End-to-End)")
st.write("This app predicts diabetes risk using an XGBoost model trained on clinical features.")

with st.sidebar:
    st.header("Input Patient Data")

    patient_id = st.number_input("PatientID", min_value=0, value=1, step=1)
    pregnancies = st.number_input("Pregnancies", min_value=0, value=0, step=1)
    glucose = st.number_input("PlasmaGlucose", min_value=0, value=120, step=1)
    bp = st.number_input("DiastolicBloodPressure", min_value=0, value=70, step=1)
    triceps = st.number_input("TricepsThickness", min_value=0, value=20, step=1)
    insulin = st.number_input("SerumInsulin", min_value=0, value=80, step=1)
    bmi = st.number_input("BMI", min_value=0.0, value=28.0, step=0.1)
    pedigree = st.number_input("DiabetesPedigree", min_value=0.0, value=0.5, step=0.01)
    age = st.number_input("Age", min_value=0, value=30, step=1)

# Build input row in same column order as training
input_df = pd.DataFrame([{
    "PatientID": patient_id,
    "Pregnancies": pregnancies,
    "PlasmaGlucose": glucose,
    "DiastolicBloodPressure": bp,
    "TricepsThickness": triceps,
    "SerumInsulin": insulin,
    "BMI": bmi,
    "DiabetesPedigree": pedigree,
    "Age": age
}])

st.subheader("Patient Input")
st.dataframe(input_df, use_container_width=True)

# Optional: handle medically invalid zeros at inference too (same as training logic)
cols_zero_invalid = ["PlasmaGlucose", "DiastolicBloodPressure", "TricepsThickness", "SerumInsulin", "BMI"]
for c in cols_zero_invalid:
    if input_df.loc[0, c] == 0:
        st.warning(f"⚠️ {c} is 0 (medically unlikely). Consider entering a realistic value.")

if st.button("Predict Risk"):
    X_scaled = scaler.transform(input_df)
    proba = float(model.predict_proba(X_scaled)[:, 1][0])
    pred = int(proba >= 0.5)

    st.subheader("Result")
    st.metric("Diabetes Risk Probability", f"{proba*100:.2f}%")

    if pred == 1:
        st.error("Prediction: Diabetic (Positive)")
    else:
        st.success("Prediction: Not Diabetic (Negative)")

    st.caption("Disclaimer: This is a demo ML project for educational/portfolio purposes and not medical advice.")
