import streamlit as st
import numpy as np
import joblib

model = joblib.load("health_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("AI-Based Personal Health Monitoring System")

heart_rate = st.number_input("Heart Rate (bpm)", 40, 200, 70)
steps = st.number_input("Steps", 0, 20000, 5000)
sleep = st.slider("Sleep Hours", 0.0, 12.0, 7.0)
calories = st.number_input("Calories Burned", 1000, 5000, 2200)
temp = st.slider("Body Temperature (°C)", 34.0, 42.0, 36.6)

if st.button("Analyze Health"):
    input_data = np.array([[heart_rate, steps, sleep, calories, temp]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == -1:
        st.error("⚠️ Health Risk Detected")
    else:
        st.success("✅ Normal Health Condition")
