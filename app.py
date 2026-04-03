import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# LOAD MODEL
# -----------------------------
xgb = joblib.load("xgb_model.pkl")

# -----------------------------
# LOAD TRAIN DATA FOR ENCODING
# -----------------------------
train_df = pd.read_csv("train.csv")

# Create encoders
label_encoders = {}
cat_cols = train_df.select_dtypes(include='object').columns

for col in cat_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    label_encoders[col] = le

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Loan Dashboard", layout="wide")

st.title("💰 Loan Payback Prediction")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 80, 30)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
    education = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD", "Other"])

with col2:
    annual_income = st.number_input("Annual Income", 1000, 1000000, 50000)
    employment = st.selectbox("Employment Status", ["Employed", "Self-employed", "Unemployed", "Student"])
    dti = st.slider("Debt to Income Ratio", 0.0, 1.0, 0.2)
    credit_score = st.slider("Credit Score", 300, 850, 650)
    loan_amount = st.number_input("Loan Amount", 500, 500000, 20000)

# -----------------------------
# PREDICT
# -----------------------------
if st.button("🚀 Predict"):
    try:
        # Create input dataframe
        input_data = pd.DataFrame({
            "age": [age],
            "gender": [gender],
            "marital_status": [marital_status],
            "education_level": [education],
            "annual_income": [annual_income],
            "employment_status": [employment],
            "debt_to_income_ratio": [dti],
            "credit_score": [credit_score],
            "loan_amount": [loan_amount],

            # Default features (important)
            "interest_rate": [10],
            "loan_purpose": ["Other"],
            "grade_subgrade": ["B3"],
            "id": [0]
        })

        # -----------------------------
        # FEATURE ENGINEERING (MATCH MODEL)
        # -----------------------------
        input_data["log_income"] = np.log(input_data["annual_income"] + 1)
        input_data["income_loan_ratio"] = input_data["annual_income"] / (input_data["loan_amount"] + 1)
        input_data["credit_score_scaled"] = input_data["credit_score"] / 850

        # -----------------------------
        # LABEL ENCODING (IMPORTANT FIX)
        # -----------------------------
        for col in label_encoders:
            if col in input_data.columns:
                le = label_encoders[col]

                input_data[col] = input_data[col].astype(str)

                input_data[col] = input_data[col].map(
                    lambda s: le.transform([s])[0] if s in le.classes_ else 0
                )

        # -----------------------------
        # MATCH MODEL FEATURES
        # -----------------------------
        model_cols = xgb.get_booster().feature_names

        for col in model_cols:
            if col not in input_data.columns:
                input_data[col] = 0

        input_data = input_data[model_cols]

        # -----------------------------
        # PREDICT
        # -----------------------------
        pred = xgb.predict_proba(input_data)[:, 1][0]

        # -----------------------------
        # OUTPUT
        # -----------------------------
        st.subheader("📊 Result")
        st.metric("Payback Probability", f"{pred:.2%}")

        if pred > 0.7:
            st.success("✅ Low Risk")
        elif pred > 0.4:
            st.warning("⚠️ Medium Risk")
        else:
            st.error("❌ High Risk")

    except Exception as e:
        st.error(f"Error: {e}")


