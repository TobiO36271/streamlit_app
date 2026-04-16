# Save this entire cell content as app.py later for Streamlit

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load the saved pipeline
@st.cache_resource
def load_model():
    return joblib.load('diabetes_final_pipeline.pkl')

pipe = load_model()

st.title("🩸 Diabetes Onset Risk Predictor")
st.markdown("### Early Prediction System using Pima Indians Diabetes Dataset")

st.write("Enter patient details below to get a risk assessment.")

# Input form - clean and user-friendly
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.slider("Pregnancies", 0, 17, 3)
    glucose = st.slider("Glucose Level (mg/dL)", 44, 199, 120)
    blood_pressure = st.slider("Blood Pressure (mm Hg)", 24, 122, 72)
    skin_thickness = st.slider("Skin Thickness (mm)", 7, 99, 23)
    insulin = st.slider("Insulin Level (mu U/ml)", 14, 846, 79)

with col2:
    bmi = st.slider("BMI", 18.2, 67.1, 32.0)
    diabetes_pedigree = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.37)
    age = st.slider("Age (years)", 21, 81, 33)

# Create input dataframe (must match training features exactly)
input_data = pd.DataFrame({
    'Pregnancies': [pregnancies],
    'Glucose': [glucose],
    'BloodPressure': [blood_pressure],
    'SkinThickness': [skin_thickness],
    'Insulin': [insulin],
    'BMI': [bmi],
    'DiabetesPedigreeFunction': [diabetes_pedigree],
    'Age': [age],
    'glucose_insulin_ratio': [glucose / (insulin + 1)],
    'bmi_category_normal': [1 if 18.5 <= bmi < 25 else 0],
    'bmi_category_overweight': [1 if 25 <= bmi < 30 else 0],
    'bmi_category_obese': [1 if bmi >= 30 else 0],
    'age_group_30-40': [1 if 30 <= age < 40 else 0],
    'age_group_40-50': [1 if 40 <= age < 50 else 0],
    'age_group_50+': [1 if age >= 50 else 0]
})

# Make prediction
if st.button("Predict Diabetes Risk", type="primary"):
    prediction = pipe.predict(input_data)[0]
    probability = pipe.predict_proba(input_data)[0][1]
    
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.error(f"**HIGH RISK** - Predicted Diabetic (Probability: {probability:.1%})")
    else:
        st.success(f"**Low Risk** - Predicted Non-Diabetic (Probability: {probability:.1%})")
    
    # Risk gauge visualization
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.barh(['Risk'], [probability], color='red' if probability > 0.5 else 'green')
    ax.set_xlim(0, 1)
    ax.set_title("Diabetes Risk Probability")
    st.pyplot(fig)
    
    # Feature contribution (simple)
    st.write("### Key Contributing Factors")
    st.info("• Glucose level and glucose_insulin_ratio are the strongest predictors in this model.")

st.caption("Note: This tool is for educational/demo purposes only and should not replace professional medical advice.")
