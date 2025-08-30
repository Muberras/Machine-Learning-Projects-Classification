import streamlit as st
import numpy as np
import joblib

model = joblib.load("heart_disease_predictor.pkl")

st.title("Heart Disease Prediction with Transformed Features")

age = st.number_input("Age", min_value=20, max_value=120, value=50)

age_bucket_options = ['30-40', '41-50', '51-60', '61-70', '71+']
age_bucket_selected = st.selectbox("Age Bucket", options=age_bucket_options)
age_bucket_30_40 = 1 if age_bucket_selected == '30-40' else 0
age_bucket_41_50 = 1 if age_bucket_selected == '41-50' else 0
age_bucket_51_60 = 1 if age_bucket_selected == '51-60' else 0
age_bucket_61_70 = 1 if age_bucket_selected == '61-70' else 0
age_bucket_71_plus = 1 if age_bucket_selected == '71+' else 0

sex = st.selectbox("Sex", options=[0,1], format_func=lambda x: "Female" if x == 0 else "Male")

cp = st.selectbox("Chest Pain Type (0-3)", options=[0,1,2,3])

trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)

chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)

fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", options=[0,1])

restecg = st.selectbox("Resting ECG Results (0-2)", options=[0,1,2])

thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)

exang = st.selectbox("Exercise Induced Angina?", options=[0,1])

oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, step=0.1, value=1.0)

slope = st.selectbox("Slope of the Peak Exercise ST Segment (0-2)", options=[0,1,2])

ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-4)", options=[0,1,2,3,4])

thal = st.selectbox("Thalassemia (1 = normal; 2 = fixed defect; 3 = reversible defect)", options=[1,2,3])

# Binary features derived or extra flags:
is_male = 1 if sex == 1 else 0
high_bp = 1 if trestbps >= 140 else 0
high_chol = 1 if chol >= 240 else 0
fasting_bs = fbs
peak_rate_zone = 1 if thalach >= 150 else 0
has_angina = exang
is_flat_slope = 1 if slope == 2 else 0
has_major_vessels = 1 if ca > 0 else 0
thal_fixed_defect = 1 if thal == 2 else 0
thal_reversible_defect = 1 if thal == 3 else 0

input_array = np.array([
    age,
    age_bucket_61_70,
    age_bucket_41_50,
    age_bucket_51_60,
    age_bucket_71_plus,
    age_bucket_30_40,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal,
    is_male,
    high_bp,
    high_chol,
    fasting_bs,
    peak_rate_zone,
    has_angina,
    is_flat_slope,
    has_major_vessels,
    thal_fixed_defect,
    thal_reversible_defect
]).reshape(1, -1)

if st.button("Predict Heart Disease"):
    prediction = model.predict(input_array)
    if prediction[0] == 1:
        st.error("Prediction: Patient likely HAS heart disease.")
    else:
        st.success("Prediction: Patient likely DOES NOT have heart disease.")
