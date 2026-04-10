import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(page_title="Thyroid Recurrence Predictor")

st.title("🧠 Thyroid Cancer Recurrence Prediction")

# ---------- USER INPUT ----------
age = st.number_input("Age", 10, 100, 30)

gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox("Smoking", ["Yes", "No"])
adenopathy = st.selectbox("Adenopathy", ["Yes", "No"])
focality = st.selectbox("Focality", ["Uni-Focal", "Multi-Focal"])
stage = st.selectbox("Stage", ["Stage I", "Stage II", "Stage III", "Stage IV"])

# ---------- CREATE INPUT DATA ----------
input_dict = {
    "Age": age,
    "Gender_Male": 1 if gender == "Male" else 0,
    "Smoking_Yes": 1 if smoking == "Yes" else 0,
    "Adenopathy_Yes": 1 if adenopathy == "Yes" else 0,
    "Focality_Multi-Focal": 1 if focality == "Multi-Focal" else 0,
    "Stage_Stage II": 1 if stage == "Stage II" else 0,
    "Stage_Stage III": 1 if stage == "Stage III" else 0,
    "Stage_Stage IV": 1 if stage == "Stage IV" else 0
}

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Match columns
input_df = input_df.reindex(columns=columns, fill_value=0)

# ---------- PREDICTION ----------
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("📊 Result")

    if prediction == 1:
        st.error("⚠️ Recurrence Risk: HIGH")
    else:
        st.success("✅ Recurrence Risk: LOW")

    st.write(f"**Probability:** {probability:.2f}")
