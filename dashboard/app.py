import os
import requests
import streamlit as st

st.set_page_config(page_title="SmartBank Fraud Detection", layout="wide")
st.title("SmartBank – Fraud Detection")

api_url = os.getenv("API_URL", "http://localhost:8000")

tab_predict, tab_monitor = st.tabs(["Fraud Detection", "Model Monitoring"])

with tab_predict:
    col1, col2 = st.columns(2)
    time_value = col1.number_input("Time", min_value=0.0, value=86400.0)
    amount = col1.number_input("Amount", min_value=0.0, value=50.0)
    values = {"Time": time_value, "Amount": amount}
    for i in range(1, 29):
        target = col1 if i <= 14 else col2
        values[f"V{i}"] = target.number_input(f"V{i}", value=0.0, format="%.4f")
    if st.button("Analyze transaction", type="primary"):
        try:
            response = requests.post(f"{api_url}/predict", json=values, timeout=10)
            response.raise_for_status()
            result = response.json()
            st.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
            st.success(f"Decision: {result['prediction'].upper()}")
            st.caption(f"Transaction {result['transaction_id']} • Model {result['model_version']}")
        except Exception as exc:
            st.error(f"API unavailable: {exc}")

with tab_monitor:
    st.subheader("Model status")
    try:
        health = requests.get(f"{api_url}/health", timeout=5).json()
        st.json(health)
    except Exception as exc:
        st.warning(str(exc))
