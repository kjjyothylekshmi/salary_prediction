import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("salary_model.pkl")

st.title("Salary Prediction App")

st.write("Enter years of experience to predict salary")

# User input
experience = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, step=0.5)

if st.button("Predict Salary"):
    prediction = model.predict([[experience]])
    st.success(f"Predicted Salary: ₹ {int(prediction[0])}")