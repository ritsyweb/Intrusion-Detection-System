import os
import re
import glob
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "model")
DATA_DIR = os.path.join(BASE_DIR, "data", "MachineLearningCVE")

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "ids_model.pkl"
)

FEATURE_FILE = os.path.join(
    MODEL_DIR,
    "feature_names.pkl"
)

LABEL_FILE = os.path.join(
    MODEL_DIR,
    "label_mapping.pkl"
)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLES_PER_CLASS = 20

RANDOM_STATE = 42


# ============================================================
# TARGET 15 CLASSES
# ============================================================

TARGET_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - Sql Injection",
    "Web Attack - XSS"
]


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(label):

    if pd.isna(label):
        return ""

    label = str(label).strip()

    # Normalize corrupted Unicode replacement character
    label = label.replace("\ufffd", "-")

    # Normalize different dash characters
    label = label.replace("–", "-")
    label = label.replace("—", "-")
    label = label.replace("−", "-")

    # Normalize multiple spaces
    label = re.sub(r"\s+", " ", label)

    # Remove spaces around hyphens
    label = re.sub(r"\s*-\s*", " - ", label)

    label = label.strip()

    return label


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 90)
print("CICIDS2017 - 15 CLASS ML DETECTION TEST")
print("=" * 90)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading IDS model...")

model = joblib.load(MODEL_FILE)
feature_names = joblib.load(FEATURE_FILE)
label_mapping = joblib.load(LABEL_FILE)

id_to_label = label_mapping["id_to_label"]

print(f"Model: {type(model).__name__}")
print(f"Expected features: {len(feature_names)}")
print(f"Classes: {len(id_to_label)}")


print("\nModel class mapping:")
print("-" * 90)

for class_id in sorted(id_to_label):

    print(
        f"{int(class_id):02d} -> {id_to_label[class_id]}"
    )


# ============================================================
# FIND DATASET FILES
# ============================================================

files = glob.glob(
    os.path.join(
        DATA_DIR,
        "*.csv"
    )
)

files.sort()

print("\nDataset files found:", len(files))

for file in files:

    print(
        " -",
        os.path.basename(file)
    )


# ============================================================
# LOAD DATASET
# ============================================================

print("\n")
print("=" * 90)
print("LOADING CICIDS2017 DATA")
print("=" * 90)

all_frames = []

for index, file in enumerate(files, start=1):

    filename = os.path.basename(file)

    print(
        f"\n[{index}/{len(files)}] Loading {filename}"
    )

    try:

        df = pd.read_csv(file)

        # Remove whitespace from column names
        df.columns = df.columns.str.strip()

        # Find label column
        if "Label" not in df.columns:

            print(
                "WARNING: Label column not found."
            )

            continue

        # Normalize labels
        df["NormalizedLabel"] = (
            df["Label"]
            .apply(normalize_label)
        )

        print(
            f"Rows: {len(df)} | "
            f"Columns: {len(df.columns) - 1}"
        )

        all_frames.append(df)

    except Exception as e:

        print(
            f"ERROR loading {filename}: {e}"
        )


if not all_frames:

    print("\nERROR: No dataset files could be loaded.")
    raise SystemExit(1)


# ============================================================
# COMBINE DATA
# ============================================================

print("\nCombining datasets...")

data = pd.concat(
    all_frames,
    ignore_index=True
)

print(
    f"Total rows loaded: {len(data)}"
)


# ============================================================
# SHOW ACTUAL LABELS
# ============================================================

print("\n")
print("=" * 90)
print("DATASET LABEL CHECK")
print("=" * 90)

label_counts = (
    data["NormalizedLabel"]
    .value_counts()
)

for label, count in label_counts.items():

    print(
        f"{label:<40} {count:>10}"
    )


# ============================================================
# SAMPLE COLLECTION
# ============================================================

print("\n")
print("=" * 90)
print("SAMPLE COLLECTION")
print("=" * 90)

test_frames = []

sample_counts = {}

for target in TARGET_CLASSES:

    matches = data[
        data["NormalizedLabel"] == target
    ]

    available = len(matches)

    if available == 0:

        print(
            f"{target:<35} -> NO SAMPLES FOUND"
        )

        continue

    sample_size = min(
        SAMPLES_PER_CLASS,
        available
    )

    samples = matches.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    test_frames.append(samples)

    sample_counts[target] = sample_size

    print(
        f"{target:<35} -> {sample_size} samples"
    )


# ============================================================
# CHECK ALL CLASSES
# ============================================================

missing_classes = [
    x for x in TARGET_CLASSES
    if x not in sample_counts
]

if missing_classes:

    print("\nWARNING:")
    print("The following classes could not be found:")

    for label in missing_classes:

        print(
            " -",
            label
        )


# ============================================================
# CREATE TEST DATA
# ============================================================

if not test_frames:

    print(
        "\nERROR: No test samples collected."
    )

    raise SystemExit(1)


test_data = pd.concat(
    test_frames,
    ignore_index=True
)

print("\n")
print("=" * 90)
print("FEATURE VALIDATION")
print("=" * 90)


# ============================================================
# FEATURE VALIDATION
# ============================================================

dataset_features = [
    x for x in test_data.columns
    if x not in ["Label", "NormalizedLabel"]
]

missing_features = [
    x for x in feature_names
    if x not in dataset_features
]

extra_features = [
    x for x in dataset_features
    if x not in feature_names
]


print(
    f"Expected features : {len(feature_names)}"
)

print(
    f"Dataset features  : {len(dataset_features)}"
)

print(
    f"Missing features  : {len(missing_features)}"
)

print(
    f"Extra features    : {len(extra_features)}"
)


if missing_features:

    print("\nMissing features:")

    for feature in missing_features:

        print(
            " -",
            feature
        )

    raise SystemExit(1)


# ============================================================
# PREPARE FEATURES
# ============================================================

print("\n")
print("=" * 90)
print("PREPARING TEST SAMPLES")
print("=" * 90)


X = test_data[
    feature_names
].copy()


# Convert everything to numeric
for column in X.columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


# Replace infinity
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# Fill missing values
X = X.fillna(0)


# Preserve feature names
X = pd.DataFrame(
    X,
    columns=feature_names
)


y_true = test_data[
    "NormalizedLabel"
].values


print(
    f"Total test samples: {len(X)}"
)

print(
    f"Feature dimensions: {X.shape}"
)


# ============================================================
# RUN MODEL
# ============================================================

print("\n")
print("=" * 90)
print("RUNNING RANDOM FOREST PREDICTION")
print("=" * 90)

print(
    f"\nPredicting {len(X)} samples..."
)


predicted_ids = model.predict(X)

probabilities = model.predict_proba(X)

predicted_labels = [
    id_to_label[int(x)]
    for x in predicted_ids
]


confidence = probabilities.max(
    axis=1
)


# ============================================================
# SAMPLE RESULTS
# ============================================================

print("\n")
print("=" * 90)
print("SAMPLE PREDICTION RESULTS")
print("=" * 90)

display_count = min(
    40,
    len(X)
)

for i in range(display_count):

    actual = y_true[i]

    predicted = predicted_labels[i]

    conf = confidence[i] * 100

    if actual == predicted:

        symbol = "✓"

    else:

        symbol = "✗"

    print(
        f"{symbol} "
        f"Actual={actual:<32} "
        f"Predicted={predicted:<32} "
        f"Confidence={conf:6.2f}%"
    )


if len(X) > display_count:

    print(
        f"\n... showing first "
        f"{display_count} of {len(X)} samples"
    )


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n")
print("=" * 90)
print("PER-CLASS DETECTION RESULTS")
print("=" * 90)

print(
    f"{'CLASS':<35}"
    f"{'SAMPLES':>10}"
    f"{'CORRECT':>10}"
    f"{'ACCURACY':>12}"
    f"{'AVG CONF.':>12}"
)

print("-" * 90)


for target in TARGET_CLASSES:

    indices = [
        i for i, label in enumerate(y_true)
        if label == target
    ]

    if not indices:

        print(
            f"{target:<35}"
            f"{0:>10}"
            f"{0:>10}"
            f"{'N/A':>12}"
            f"{'N/A':>12}"
        )

        continue


    correct = sum(
        y_true[i] == predicted_labels[i]
        for i in indices
    )


    accuracy = (
        correct /
        len(indices)
    ) * 100


    avg_confidence = (
        confidence[indices].mean()
    ) * 100


    print(
        f"{target:<35}"
        f"{len(indices):>10}"
        f"{correct:>10}"
        f"{accuracy:>11.2f}%"
        f"{avg_confidence:>11.2f}%"
    )


# ============================================================
# OVERALL ACCURACY
# ============================================================

overall_accuracy = accuracy_score(
    y_true,
    predicted_labels
)


print("\n")
print("=" * 90)
print("OVERALL TEST PERFORMANCE")
print("=" * 90)

print(
    f"Total samples       : {len(y_true)}"
)

print(
    f"Correct predictions : "
    f"{sum(y_true == np.array(predicted_labels))}"
)

print(
    f"Test accuracy       : "
    f"{overall_accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 90)
print("CLASSIFICATION REPORT")
print("=" * 90)

present_labels = [
    label for label in TARGET_CLASSES
    if label in set(y_true)
]

print(
    classification_report(
        y_true,
        predicted_labels,
        labels=present_labels,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("=" * 90)
print("CONFUSION MATRIX")
print("=" * 90)

print(
    "Rows = Actual"
)

print(
    "Columns = Predicted"
)

matrix = confusion_matrix(
    y_true,
    predicted_labels,
    labels=present_labels
)


# Print header
print()

print(
    "Actual / Predicted"
)

print(
    " " * 25 +
    " ".join(
        f"{i:>5}"
        for i in range(len(present_labels))
    )
)


for i, label in enumerate(present_labels):

    print(
        f"{label:<25}"
        +
        " ".join(
            f"{value:>5}"
            for value in matrix[i]
        )
    )


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n")
print("=" * 90)
print("INTERPRETATION")
print("=" * 90)

print(
    """
This test evaluates multiple samples from every
available CICIDS2017 attack category.

The dataset contains inconsistent Unicode/dash
representations for the Web Attack labels.

The test normalizes these labels before matching
them with the expected 15-class model mapping.

Therefore:

    Web Attack   Brute Force
    Web Attack - Brute Force

are treated as the same class.

The same normalization is applied to:

    Web Attack   Sql Injection
    Web Attack - Sql Injection

and:

    Web Attack   XSS
    Web Attack - XSS

This test is intended as a representative
multi-class sanity check.

For official model performance, use:

    python src\\evaluate_model.py

because that evaluates the complete CICIDS2017
dataset rather than a small sample.
"""
)


print("\n")
print("=" * 90)
print("TEST COMPLETE")
print("=" * 90)