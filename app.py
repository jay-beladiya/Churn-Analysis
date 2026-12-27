"""Streamlit demo: enter a customer profile, get a churn probability and top drivers.

Run:  streamlit run app.py   (trains the model on train.csv at startup)
"""
import pandas as pd
import streamlit as st

from src.data import load_data
from src.train import make_models

st.set_page_config(page_title="Churn Risk Demo", layout="centered")
st.title("Customer Churn Risk")
st.write("Enter a customer profile to estimate churn probability with the v2 LightGBM pipeline "
         "(preprocessing + SMOTE inside the pipeline, trained on the repo dataset).")


@st.cache_resource
def train():
    X, y = load_data("train.csv")
    pipe = make_models(X)["lightgbm"]
    pipe.fit(X, y)
    return X, pipe


X, pipe = train()
row = {}
cols = st.columns(2)
numeric_defaults = {
    "account_length": 100, "number_vmail_messages": 0, "total_day_minutes": 180.0,
    "total_day_calls": 100, "total_day_charge": 30.0, "total_eve_minutes": 200.0,
    "total_eve_calls": 100, "total_eve_charge": 17.0, "total_night_minutes": 200.0,
    "total_night_calls": 100, "total_night_charge": 9.0, "total_intl_minutes": 10.0,
    "total_intl_calls": 4, "total_intl_charge": 2.7, "number_customer_service_calls": 1,
}
for i, col in enumerate(X.columns):
    with cols[i % 2]:
        if col in numeric_defaults:
            row[col] = st.number_input(col, value=float(numeric_defaults[col]))
        elif col == "area_code":
            row[col] = st.selectbox(col, sorted(X[col].unique()))
        else:
            row[col] = st.selectbox(col, sorted(X[col].unique()))

if st.button("Predict churn risk"):
    sample = pd.DataFrame([row])[X.columns]
    proba = float(pipe.predict_proba(sample)[0, 1])
    st.metric("Churn probability", f"{proba:.1%}")
    st.write("Customers above the business-optimal threshold from the threshold sweep in "
             "`outputs/threshold_sweep.csv` are the ones worth a retention offer.")
