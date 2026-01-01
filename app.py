import streamlit as st
import pandas as pd
import pickle
import time
import matplotlib.pyplot as plt
import winsound  # Windows ke liye beep sound (Linux/Mac pe alag hoga)

# Load trained model
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Tunnel Detection AI", layout="wide")

st.title("🚨 Real-time Tunnel Digging Detection System")
st.write("This demo simulates vibration sensor data and uses AI to detect digging activities.")

# Placeholder sections
chart_placeholder = st.empty()
status_placeholder = st.empty()
log_placeholder = st.empty()

# Simulated real-time data
simulation_data = pd.DataFrame({
    "vibration": [0.1, 0.2, 0.15, 2.5, 2.8, 3.0, 3.2, 3.1, 0.3, 2.6],
    "sound":     [0.2, 0.25, 0.18, 1.8, 2.1, 2.5, 2.3, 2.2, 0.3, 2.4],
    "frequency": [50, 52, 51, 120, 125, 130, 128, 127, 55, 122],
    "label":     ["Normal","Normal","Normal","Digging","Digging","Digging",
                  "Digging","Digging","Normal","Digging"]
})

# Empty log list
logs = []

st.write("### Simulating Sensor Readings...")

for i in range(len(simulation_data)):
    row = simulation_data.iloc[i]
    features = row[["vibration","sound","frequency"]].values.reshape(1, -1)
    true_label = row["label"]
    pred_label = model.predict(features)[0]

    # Update chart
    fig, ax = plt.subplots()
    ax.plot(simulation_data["vibration"][:i+1], label="Vibration")
    ax.plot(simulation_data["sound"][:i+1], label="Sound")
    ax.plot(simulation_data["frequency"][:i+1], label="Frequency")
    ax.legend()
    ax.set_title("Live Sensor Data")
    chart_placeholder.pyplot(fig)

    # Update status
    if true_label == "Digging" and pred_label == "Digging":
        status_placeholder.error(f"⏱️ Reading {i+1}: 🚨 ALERT! Digging Detected")
        winsound.Beep(1000, 500)  # Beep sound
    else:
        status_placeholder.success(f"⏱️ Reading {i+1}: ✅ Normal Activity")

    # Save to log
    logs.append({
        "Reading": i+1,
        "True": true_label,
        "Predicted": pred_label
    })
    log_placeholder.table(pd.DataFrame(logs))

    time.sleep(2)  # wait before next reading
