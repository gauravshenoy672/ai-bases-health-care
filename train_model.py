import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import joblib

# Load dataset
data = pd.read_csv("health_data.csv")

# Select wearable features
features = ["heart_rate", "steps", "sleep_hours", "calories", "body_temp"]
X = data[features]

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Isolation Forest (Anomaly Detection)
model = IsolationForest(
    n_estimators=100,
    contamination=0.1,
    random_state=42
)
model.fit(X_scaled)

# Save model & scaler
joblib.dump(model, "health_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model trained and saved successfully!")


import numpy as np
import joblib

# Load model
model = joblib.load("health_model.pkl")
scaler = joblib.load("scaler.pkl")

def predict_health_status(heart_rate, steps, sleep, calories, temp):
    input_data = np.array([[heart_rate, steps, sleep, calories, temp]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == -1:
        return "⚠️ Health Risk Detected"
    else:
        return "✅ Normal Health Condition"


result = predict_health_status(
    heart_rate=72,
    steps=1500,
    sleep=7.2,
    calories=2400,
    temp=37.3
)

print("Health Status:", result)
