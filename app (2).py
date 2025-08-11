import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open("xgboost_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page config
st.set_page_config(page_title="Patient Risk Calculator", page_icon="🩺", layout="centered")

# Title
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🩺 Patient Risk Calculator</h1>", unsafe_allow_html=True)
st.write("---")

# Input layout
col1, col2 = st.columns(2)

with col1:
    patient_id = st.text_input("🆔 Patient ID")
    name = st.text_input("👤 Name")
    age = st.number_input("🎂 Age", min_value=20, max_value=100, value=30)
    gender = st.selectbox("🚻 Gender", ["Female", "Male"])

with col2:
    smoking = st.selectbox("🚬 Smoking", ["No", "Yes"])
    alcohol = st.selectbox("🍷 Alcohol Consumption", ["No", "Yes"])
    claim_count = st.number_input("📑 Claim Count", min_value=0, max_value=20, value=1)
    total_stay = st.number_input("🏥 Total Hospital Stay (days)", min_value=0, max_value=60, value=5)

# Disease selection
st.markdown("### 🧬 Diagnosed Diseases")
diseases = ["Cancer", "Diabetes", "Heart Disease", "Hypertension", "Kidney Disease", "None"]
selected_diseases = st.multiselect("Select all that apply", diseases)

# Prepare input data
disease_flags = [1 if d in selected_diseases else 0 for d in diseases]

input_data = pd.DataFrame([[
    age,
    1 if gender == "Male" else 0,
    claim_count,
    total_stay,
    1 if smoking == "Yes" else 0,
    1 if alcohol == "Yes" else 0,
    *disease_flags
]], columns=[
    "Age", "Gender", "Claim_Count", "Total_Stay", "Smoking", "Alcohol",
    "Diagnosed_Disease_Cancer", "Diagnosed_Disease_Diabetes",
    "Diagnosed_Disease_Heart Disease", "Diagnosed_Disease_Hypertension",
    "Diagnosed_Disease_Kidney Disease", "Diagnosed_Disease_None"
])

# Scale numeric features
input_data[["Age", "Claim_Count", "Total_Stay"]] = scaler.transform(
    input_data[["Age", "Claim_Count", "Total_Stay"]]
)

# Prediction button
if st.button("🔍 Predict Risk Score", use_container_width=True):
    prediction = model.predict(input_data)[0]
    risk_score = round(prediction)

    st.write("---")
    st.markdown(f"## 🧾 Predicted Risk Score: **{risk_score} / 5**")

    # Preventive suggestions with styling
    if risk_score <= 2:
        st.success("✅ Low Risk: Maintain current healthy lifestyle.")
    elif risk_score == 3:
        st.warning("⚠️ Moderate Risk: Schedule regular health check-ups.")
    else:
        st.error("🚨 High Risk: Consult a doctor and follow medical advice.")
