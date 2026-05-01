import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model and threshold
with open('/Users/radihowlader/Documents/fraud-detectionML/Data/model_info.pkl', 'rb') as f:
    model_info = pickle.load(f)

with open('/Users/radihowlader/Documents/fraud-detectionML/Data/preprocessed_data.pkl', 'rb') as f:
    X_train_res, X_test, y_train_res, y_test = pickle.load(f)

rf = model_info['model']
optimal_threshold = model_info['optimal_threshold']

# Get correct feature names from training data
feature_names = X_test.columns.tolist()

# App title
st.title("💳 Credit Card Fraud Detector")
st.write("Enter transaction details below to predict whether it's fraudulent.")

# Sidebar
st.sidebar.title("ℹ️ About")
st.sidebar.write("""
This app uses a **Random Forest** model trained on 284,807 real credit card transactions.

**Model Performance:**
- Precision: 96.25%
- Recall: 78.57%
- F1 Score: 86.52%
- AUC-ROC: 97.37%

**Optimal Threshold:** 0.76
""")
st.sidebar.write("Built by Radi Howlader")

# Input section
st.subheader("Transaction Details")
st.write("Adjust the top fraud predictors (others default to 0):")

col1, col2 = st.columns(2)

with col1:
    v14 = st.slider("V14 (Top Predictor)", -20.0, 10.0, 0.0, 0.1)
    v12 = st.slider("V12 (Top Predictor)", -20.0, 10.0, 0.0, 0.1)
    v4 = st.slider("V4", -5.0, 15.0, 0.0, 0.1)
    v10 = st.slider("V10", -15.0, 10.0, 0.0, 0.1)
    v11 = st.slider("V11", -5.0, 15.0, 0.0, 0.1)

with col2:
    v17 = st.slider("V17", -25.0, 10.0, 0.0, 0.1)
    v3 = st.slider("V3", -15.0, 10.0, 0.0, 0.1)
    v7 = st.slider("V7", -10.0, 10.0, 0.0, 0.1)
    v16 = st.slider("V16", -15.0, 10.0, 0.0, 0.1)
    amount = st.number_input("Transaction Amount ($)", 0.0, 10000.0, 100.0)

# Scale amount
amount_scaled = (amount - 88.35) / 250.12

# Build feature dict matching training columns exactly
feature_dict = {col: 0.0 for col in feature_names}
feature_dict['V3'] = v3
feature_dict['V4'] = v4
feature_dict['V7'] = v7
feature_dict['V10'] = v10
feature_dict['V11'] = v11
feature_dict['V12'] = v12
feature_dict['V14'] = v14
feature_dict['V16'] = v16
feature_dict['V17'] = v17
feature_dict['Amount_Scaled'] = amount_scaled

# Convert to dataframe with correct column order
input_df = pd.DataFrame([feature_dict])[feature_names]

# Predict button
st.subheader("🔍 Prediction")
if st.button("Analyze Transaction", type="primary"):

    fraud_proba = rf.predict_proba(input_df)[0][1]
    is_fraud = fraud_proba >= optimal_threshold

    if is_fraud:
        st.error("⚠️ FRAUDULENT TRANSACTION DETECTED")
        st.metric("Fraud Probability", f"{fraud_proba:.2%}")
        st.write("**Recommendation:** Block this transaction and alert the cardholder immediately.")
    else:
        st.success("✅ LEGITIMATE TRANSACTION")
        st.metric("Fraud Probability", f"{fraud_proba:.2%}")
        st.write("**Recommendation:** Approve this transaction.")

    st.info(f"Using optimal threshold of {optimal_threshold:.2f} to minimize false alarms.")

    # Risk gauge
    st.subheader("📊 Risk Level")
    st.progress(fraud_proba)

    if fraud_proba < 0.3:
        st.write("🟢 Low Risk")
    elif fraud_proba < 0.76:
        st.write("🟡 Medium Risk")
    else:
        st.write("🔴 High Risk")
