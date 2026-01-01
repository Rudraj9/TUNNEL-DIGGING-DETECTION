"""
Tunnel Digging Detection System
A beginner-friendly ML project for detecting digging activities using vibration data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


# ====================
# 1. GENERATE SYNTHETIC DATASET
# ====================

def generate_normal_vibration(duration=1000):
    """
    Generate normal ground vibration (low amplitude random noise)
    Simulates typical environmental vibrations (traffic, wind, etc.)
    """
    # Low amplitude noise (0.1 to 0.3 range)
    amplitude = np.random.uniform(0.1, 0.3)
    signal = np.random.normal(0, amplitude, duration)
    return signal


def generate_digging_vibration(duration=1000):
    """
    Generate digging vibration pattern
    Characteristics:
    - Higher amplitude (digging creates stronger vibrations)
    - Periodic pattern (repetitive digging motion)
    - Random noise overlay (environmental factors)
    """
    time = np.linspace(0, 10, duration)

    # 1. Periodic component (digging rhythm) - frequency around 1-2 Hz
    frequency = np.random.uniform(1, 2)  # Digging frequency in Hz
    periodic = 2 * np.sin(2 * np.pi * frequency * time)

    # 2. Impact spikes (when tool hits ground)
    spikes = np.zeros(duration)
    spike_positions = np.random.choice(duration, size=20, replace=False)
    spikes[spike_positions] = np.random.uniform(3, 5, size=20)

    # 3. Higher baseline noise (vibration from loosened soil)
    noise = np.random.normal(0, 0.8, duration)

    # Combine all components
    signal = periodic + spikes + noise
    return signal


# Generate dataset
print("🔨 Generating synthetic vibration dataset...")
n_samples = 500  # 500 samples of each class

# Storage for all signals and labels
all_signals = []
labels = []

# Generate normal vibration samples
for i in range(n_samples):
    signal = generate_normal_vibration()
    all_signals.append(signal)
    labels.append(0)  # 0 = Normal

# Generate digging vibration samples
for i in range(n_samples):
    signal = generate_digging_vibration()
    all_signals.append(signal)
    labels.append(1)  # 1 = Digging

print(f"✅ Generated {len(all_signals)} vibration samples")
print(f"   - Normal vibrations: {n_samples}")
print(f"   - Digging vibrations: {n_samples}")


# ====================
# 2. FEATURE EXTRACTION
# ====================

def extract_features(signal):
    """
    Extract simple statistical features from vibration signal
    These features help the ML model understand signal characteristics
    """
    features = {
        'mean': np.mean(signal),  # Average amplitude
        'std': np.std(signal),  # Variation in amplitude
        'max': np.max(signal),  # Maximum spike
        'min': np.min(signal),  # Minimum value
        'peak_to_peak': np.max(signal) - np.min(signal),  # Range
        'rms': np.sqrt(np.mean(signal ** 2)),  # Root Mean Square (energy)
        'variance': np.var(signal),  # Signal variance
        'abs_mean': np.mean(np.abs(signal))  # Average absolute amplitude
    }
    return features


print("\n📊 Extracting features from signals...")

# Extract features for all signals
features_list = []
for signal in all_signals:
    features = extract_features(signal)
    features_list.append(features)

# Create DataFrame
df = pd.DataFrame(features_list)
df['label'] = labels

print("✅ Features extracted successfully!")
print("\nDataset shape:", df.shape)
print("\nFirst few samples:")
print(df.head())

print("\nFeature statistics by class:")
print(df.groupby('label')[['mean', 'std', 'max', 'rms']].mean().round(3))

# ====================
# 3. TRAIN ML MODELS
# ====================

# Prepare data for training
X = df.drop('label', axis=1)  # Features
y = df['label']  # Labels

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n🎯 Training set size: {len(X_train)} samples")
print(f"🎯 Testing set size: {len(X_test)} samples")

# Train Random Forest Classifier
print("\n🌲 Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# Train Logistic Regression
print("📈 Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

# ====================
# 4. MODEL EVALUATION
# ====================

print("\n" + "=" * 50)
print("MODEL PERFORMANCE RESULTS")
print("=" * 50)

# Random Forest Results
print("\n🌲 RANDOM FOREST RESULTS:")
print("-" * 30)
rf_accuracy = accuracy_score(y_test, rf_predictions)
print(f"Accuracy: {rf_accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, rf_predictions,
                            target_names=['Normal', 'Digging']))

# Logistic Regression Results
print("\n📈 LOGISTIC REGRESSION RESULTS:")
print("-" * 30)
lr_accuracy = accuracy_score(y_test, lr_predictions)
print(f"Accuracy: {lr_accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, lr_predictions,
                            target_names=['Normal', 'Digging']))

# Feature Importance (Random Forest)
print("\n🔍 FEATURE IMPORTANCE (Random Forest):")
print("-" * 30)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance)

# ====================
# 5. VISUALIZATION
# ====================

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Tunnel Digging Detection System - Vibration Analysis', fontsize=16)

# Plot 1: Normal vibration sample
ax1 = axes[0, 0]
normal_sample = generate_normal_vibration()
time_axis = np.arange(len(normal_sample)) / 100  # Convert to seconds (assuming 100Hz sampling)
ax1.plot(time_axis, normal_sample, 'b-', alpha=0.7, linewidth=0.5)
ax1.set_title('Normal Ground Vibration', fontsize=12, fontweight='bold')
ax1.set_xlabel('Time (seconds)')
ax1.set_ylabel('Amplitude')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(-6, 6)
stats_text = f'Mean: {np.mean(normal_sample):.2f}\nStd: {np.std(normal_sample):.2f}\nMax: {np.max(normal_sample):.2f}'
ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Digging vibration sample
ax2 = axes[0, 1]
digging_sample = generate_digging_vibration()
ax2.plot(time_axis, digging_sample, 'r-', alpha=0.7, linewidth=0.5)
ax2.set_title('Digging Activity Vibration', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time (seconds)')
ax2.set_ylabel('Amplitude')
ax2.grid(True, alpha=0.3)
ax2.set_ylim(-6, 6)
stats_text = f'Mean: {np.mean(digging_sample):.2f}\nStd: {np.std(digging_sample):.2f}\nMax: {np.max(digging_sample):.2f}'
ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 3: Feature importance
ax3 = axes[1, 0]
ax3.barh(feature_importance['feature'][:5], feature_importance['importance'][:5])
ax3.set_title('Top 5 Most Important Features', fontsize=12, fontweight='bold')
ax3.set_xlabel('Importance Score')
ax3.set_ylabel('Feature')
ax3.grid(True, alpha=0.3, axis='x')

# Plot 4: Model comparison
ax4 = axes[1, 1]
models = ['Random Forest', 'Logistic Regression']
accuracies = [rf_accuracy * 100, lr_accuracy * 100]
colors = ['green', 'blue']
bars = ax4.bar(models, accuracies, color=colors, alpha=0.7)
ax4.set_title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
ax4.set_ylabel('Accuracy (%)')
ax4.set_ylim(0, 105)
ax4.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2., height + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# ====================
# SUMMARY FOR HACKATHON
# ====================

print("\n" + "=" * 50)
print("🏆 HACKATHON SUMMARY")
print("=" * 50)
print(f"""
PROJECT: Tunnel Digging Detection System

CONCEPT:
- Detects unauthorized digging using vibration sensors
- Distinguishes between normal ground vibrations and digging patterns

KEY INSIGHTS:
1. Digging creates distinctive vibration patterns:
   - Higher amplitude (stronger vibrations)
   - Periodic patterns (repetitive digging motion)
   - Impact spikes (tool hitting ground)

2. Best performing model: {'Random Forest' if rf_accuracy > lr_accuracy else 'Logistic Regression'}
   - Accuracy: {max(rf_accuracy, lr_accuracy):.1%}

3. Most important features for detection:
   - {feature_importance.iloc[0]['feature']}: {feature_importance.iloc[0]['importance']:.3f}
   - {feature_importance.iloc[1]['feature']}: {feature_importance.iloc[1]['importance']:.3f}

REAL-WORLD APPLICATIONS:
✓ Prison security (prevent escape tunnels)
✓ Border security (detect smuggling tunnels)
✓ Infrastructure protection (prevent damage to pipes/cables)
✓ Archaeological site protection
✓ Mining safety monitoring

NEXT STEPS FOR IMPROVEMENT:
• Add more sensor types (acoustic, seismic)
• Implement real-time monitoring
• Add location triangulation
• Create mobile app for alerts
""")

print("\n✨ Code execution complete! Good luck with your hackathon! 🚀")