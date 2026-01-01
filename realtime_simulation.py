import numpy as np
import pickle
import pandas as pd
import time

# ====================
# 1. Load Trained Model
# ====================
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

print("✅ Model loaded successfully! Starting real-time simulation...\n")

# ====================
# 2. Feature Extractor
# ====================
def extract_features(signal):
    return [
        np.mean(signal),
        np.std(signal),
        np.max(signal)
    ]

# ====================
# 3. Signal Generators
# ====================
def generate_normal_vibration(duration=200):
    amplitude = np.random.uniform(0.1, 0.3)
    return np.random.normal(0, amplitude, duration)

def generate_digging_vibration(duration=200):
    time_axis = np.linspace(0, 10, duration)
    periodic = 2 * np.sin(2 * np.pi * 1.5 * time_axis)
    spikes = np.zeros(duration)
    spike_positions = np.random.choice(duration, size=5, replace=False)
    spikes[spike_positions] = np.random.uniform(3, 5, size=5)
    noise = np.random.normal(0, 0.8, duration)
    return periodic + spikes + noise

# ====================
# 4. Real-Time Simulation
# ====================
for i in range(10):  # 10 readings simulate karo
    # Randomly decide signal type
    true_label = np.random.choice([0, 1])  # 0=Normal, 1=Digging
    if true_label == 0:
        signal = generate_normal_vibration()
    else:
        signal = generate_digging_vibration()

    # Feature extraction
    features = extract_features(signal)

    # Convert to DataFrame to avoid warning
    df_input = pd.DataFrame([features], columns=["Mean", "Std", "Max"])
    prediction = model.predict(df_input)[0]

    # Label names
    label_map = {0: "Normal", 1: "Digging"}

    # Print result
    print(f"⏱️ Reading {i+1}: True={label_map[true_label]}, Predicted={label_map[prediction]}")

    # 🚨 Alert condition
    if true_label == 1 and prediction == 1:
        print("⚠️ ALERT: Possible Digging Activity Detected! 🚨")

    time.sleep(1)  # 1 second delay to simulate real-time
