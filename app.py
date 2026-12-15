"""Streamlit app: score a customer's churn risk. Run: streamlit run app.py"""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
model = joblib.load("models/churn_model.joblib")
meta = json.load(open("models/metrics.json"))

st.title("📉 Customer Churn Predictor")
st.caption(f"Model: {meta['model']} · Test ROC-AUC {meta['test_roc_auc']:.3f}")

c1, c2 = st.columns(2)
with c1:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment method",
                           ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    senior = st.checkbox("Senior citizen")
with c2:
    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0)
    has_net = internet != "No"
    opts = ["Yes", "No"] if has_net else ["No internet service"]
    tech = st.selectbox("Tech support", opts)
    sec = st.selectbox("Online security", opts)
    tv = st.selectbox("Streaming TV", opts)

if st.button("Predict churn risk", type="primary"):
    total = monthly * tenure
    row = pd.DataFrame([{
        "SeniorCitizen": int(senior), "tenure": tenure, "Contract": contract,
        "InternetService": internet, "TechSupport": tech, "OnlineSecurity": sec,
        "StreamingTV": tv, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
        "AvgMonthlySpend": total / max(tenure, 1), "IsNewCustomer": int(tenure <= 6)}])
    p = model.predict_proba(row)[0, 1]
    st.metric("Churn probability", f"{p:.0%}")
    st.progress(float(p))
    if p >= meta["threshold"]:
        st.error("High risk: recommend a retention offer.")
    else:
        st.success("Low risk: no action needed.")
