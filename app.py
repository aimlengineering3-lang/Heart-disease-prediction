import streamlit as st
import pickle
import numpy as np

model = pickle.load(open('model.pkl', 'rb'))

st.title("Heart Disease Prediction Using XGBoost")

st.subheader("Patient Information")

age = st.number_input("Age")

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

blood_pressure = st.number_input("Blood Pressure")

cholesterol = st.number_input("Cholesterol Level")

exercise = st.selectbox(
    "Exercise Habits",
    ["Low", "Medium", "High"]
)

smoking = st.selectbox(
    "Smoking",
    ["Yes", "No"]
)

family_history = st.selectbox(
    "Family Heart Disease",
    ["Yes", "No"]
)

diabetes = st.selectbox(
    "Diabetes",
    ["Yes", "No"]
)

bmi = st.number_input("BMI")

stress = st.selectbox(
    "Stress Level",
    ["Low", "Medium", "High"]
)

sleep = st.number_input("Sleep Hours")

# Manual Encoding

gender = 1 if gender == "Male" else 0

smoking = 1 if smoking == "Yes" else 0

family_history = 1 if family_history == "Yes" else 0

diabetes = 1 if diabetes == "Yes" else 0

exercise_map = {
    "Low":0,
    "Medium":1,
    "High":2
}

exercise = exercise_map[exercise]

stress_map = {
    "Low":0,
    "Medium":1,
    "High":2
}

stress = stress_map[stress]

if st.button("Predict"):

    features = np.array([[
        age,
        gender,
        blood_pressure,
        cholesterol,
        exercise,
        smoking,
        family_history,
        diabetes,
        bmi,
        0,
        0,
        0,
        0,
        stress,
        sleep,
        0,
        0,
        0,
        0,
        0
    ]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")