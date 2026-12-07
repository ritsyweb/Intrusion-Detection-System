import os
import sys
import pandas as pd

# Allow imports from src/
sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

from detect import predict, feature_names


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "MachineLearningCVE",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

TARGET_ATTACK = "DDoS"


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CICIDS2017 ML ATTACK DETECTION TEST")
print("=" * 70)

print()
print("Dataset:")
print(os.path.basename(DATASET))

print()
print("Target attack:")
print(TARGET_ATTACK)

print()
print("Expected model features:", len(feature_names))


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("Loading CICIDS2017 sample...")

df = pd.read_csv(DATASET)

# CICIDS2017 CSV has inconsistent leading spaces
df.columns = df.columns.str.strip()

print("Dataset rows:", len(df))
print("Dataset columns:", len(df.columns))


# ============================================================
# FIND ATTACK SAMPLE
# ============================================================

attack_rows = df[df["Label"] == TARGET_ATTACK]

if len(attack_rows) == 0:
    print()
    print("ERROR: No DDoS samples found.")
    sys.exit(1)

row = attack_rows.iloc[0]


# ============================================================
# BUILD 78-FEATURE DICTIONARY
# ============================================================

features = {}

missing_features = []

for feature in feature_names:

    if feature in row.index:
        features[feature] = row[feature]

    else:
        features[feature] = 0
        missing_features.append(feature)


# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

for feature in features:

    try:
        features[feature] = float(features[feature])

    except (ValueError, TypeError):
        features[feature] = 0.0


# ============================================================
# FEATURE VALIDATION
# ============================================================

print()
print("-" * 70)
print("FEATURE VALIDATION")
print("-" * 70)

print("Expected features :", len(feature_names))
print("Generated features:", len(features))
print("Missing features  :", len(missing_features))

if missing_features:

    print()
    print("Missing features:")

    for feature in missing_features:
        print(" -", feature)


# ============================================================
# MODEL PREDICTION
# ============================================================

print()
print("-" * 70)
print("RUNNING RANDOM FOREST PREDICTION")
print("-" * 70)

prediction = predict(features)


# ============================================================
# RESULT
# ============================================================

actual_label = row["Label"]

predicted_label = prediction["label"]

confidence = prediction["confidence"]

class_id = prediction["class_id"]


print()
print("=" * 70)
print("DETECTION RESULT")
print("=" * 70)

print()
print("Actual label    :", actual_label)
print("Predicted label :", predicted_label)
print("Class ID        :", class_id)
print("Confidence      :", f"{confidence * 100:.2f}%")

print()

if predicted_label == actual_label:

    print("RESULT: ✓ CORRECT DETECTION")

else:

    print("RESULT: ✗ MISCLASSIFICATION")

print()

if predicted_label != "BENIGN":

    print("SECURITY STATUS: ⚠ ATTACK DETECTED")

else:

    print("SECURITY STATUS: BENIGN")

print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)