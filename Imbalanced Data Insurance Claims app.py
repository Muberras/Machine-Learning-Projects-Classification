import streamlit as st
import pandas as pd
import joblib, json

st.set_page_config(page_title="Insurance Claims Classifier", page_icon="🛡️", layout="centered")
st.title("Insurance Claims Classifier")

@st.cache_resource
def load_artifacts(model_path="claims_rf_pipeline.joblib", schema_path="claims_schema.json", meta_path="claims_meta.json"):
    model = joblib.load(model_path)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        meta = {"threshold": 0.5}
    return model, schema, meta

model, schema, meta = load_artifacts()

vals = {}
for feat in schema.get("features", []):
    name = feat["name"]
    t = feat.get("type", "number")
    if t == "categorical":
        choices = feat.get("choices", [])
        vals[name] = st.selectbox(name, options=choices) if choices else st.text_input(name, "")
    elif t == "integer":
        vals[name] = int(st.number_input(name, value=0, step=1))
    else:
        vals[name] = float(st.number_input(name, value=0.0))

X_one = pd.DataFrame([vals])

thr = st.number_input("Threshold", min_value=0.0, max_value=1.0, value=float(meta.get("threshold", 0.5)))
if st.button("Predict"):
    p = float(model.predict_proba(X_one)[:, 1][0])
    pred = int(p >= thr)
    st.success("Claim" if pred == 1 else "No Claim")
    st.write(f"Probability of claim: {p:.3f}")
    st.dataframe(X_one, use_container_width=True)
