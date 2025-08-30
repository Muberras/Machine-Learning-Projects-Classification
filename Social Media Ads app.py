import streamlit as st
import pandas as pd
import numpy as np
import json, joblib, os

st.set_page_config(page_title="📣 Social Media Ads: Purchase Classifier", page_icon="📊", layout="wide")
st.title("📣 Social Media Ads — Purchase Propensity Classifier")

# --- Load artifacts ---
MODEL_PATH = os.environ.get("ADS_MODEL_PATH", "model_ads.joblib")
SCHEMA_PATH = os.environ.get("ADS_SCHEMA_PATH", "schema_ads.json")

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        model = None
        st.error(f"Could not load model from '{MODEL_PATH}': {e}")
    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema = json.load(f)
    except Exception as e:
        schema = None
        st.error(f"Could not load schema from '{SCHEMA_PATH}': {e}")
    return model, schema

model, schema = load_artifacts()

st.markdown("""This app predicts the probability that a user will **purchase** after seeing a social media ad.
Provide the user attributes below and click **Predict**.
""")

def build_inputs(schema):
    values = {}
    if not schema or "features" not in schema:
        st.warning("Schema not found or invalid. Falling back to common columns: Gender, Age, EstimatedSalary.")
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=10, max_value=100, value=35, step=1)
        salary = st.number_input("EstimatedSalary", min_value=0, max_value=1000000, value=50000, step=1000)
        values = {"Gender": gender, "Age": age, "EstimatedSalary": salary}
        return pd.DataFrame([values])
    cols = schema["features"]
    col1, col2 = st.columns(2)
    containers = [col1, col2]
    i = 0
    for feat in cols:
        c = containers[i % 2]
        i += 1
        ftype = feat.get("type", "number")
        name = feat["name"]
        if ftype == "categorical":
            choices = feat.get("choices", [])
            if not choices:
                choices = ["A", "B"]
            values[name] = c.selectbox(name, choices)
        elif ftype == "integer":
            mn = int(feat.get("min", 0)); mx = int(feat.get("max", 100)); dv = int(feat.get("default", mn))
            values[name] = int(c.number_input(name, min_value=mn, max_value=mx, value=dv, step=1))
        elif ftype == "number":
            mn = float(feat.get("min", 0)); mx = float(feat.get("max", 1_000_000)); dv = float(feat.get("default", mn))
            values[name] = float(c.number_input(name, min_value=mn, max_value=mx, value=dv))
        else:
            values[name] = c.text_input(name, feat.get("default",""))
    return pd.DataFrame([values])

with st.form("input_form"):
    X = build_inputs(schema)
    submitted = st.form_submit_button("🔮 Predict")

def predict_one(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, -1][0]
        pred = int(proba >= 0.5)
        return pred, float(proba)
    else:
        pred = int(model.predict(X)[0])
        proba = None
        return pred, proba

if submitted:
    if model is None:
        st.stop()
    try:
        yhat, p = predict_one(model, X)
        colA, colB = st.columns([1,2])
        with colA:
            st.metric("Prediction", "Purchased" if yhat==1 else "Not Purchased")
        with colB:
            if p is not None:
                st.progress(min(max(p,0.0),1.0))
                st.write(f"Estimated purchase probability: **{p:.3f}**")
        st.subheader("Inputs used")
        st.dataframe(X, use_container_width=True)
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.caption("Tip: The model can be a scikit‑learn **Pipeline** that handles preprocessing (e.g., scaling/encoding) internally.")
