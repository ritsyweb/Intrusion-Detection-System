import os
import glob
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "MachineLearningCVE")
MODEL_PATH = os.path.join(BASE_DIR, "model", "ids_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "model", "feature_names.pkl")
MAPPING_PATH = os.path.join(BASE_DIR, "model", "label_mapping.pkl")


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("NETWORK INTRUSION DETECTION SYSTEM")
print("OFFLINE MODEL EVALUATION")
print("=" * 70)

print("\nLoading model...")

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)
label_mapping = joblib.load(MAPPING_PATH)

id_to_label = label_mapping["id_to_label"]

print("Model:", type(model).__name__)
print("Expected features:", len(feature_names))
print("Classes:", len(id_to_label))


# ============================================================
# FIND DATASET FILES
# ============================================================

files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

print("\nDataset files found:", len(files))

for file in files:
    print(" -", os.path.basename(file))


# ============================================================
# PROCESS EACH FILE
# ============================================================

all_y_true = []
all_y_pred = []

total_rows = 0
total_removed = 0

for file_path in files:

    filename = os.path.basename(file_path)

    print("\n" + "=" * 70)
    print("Processing:", filename)
    print("=" * 70)

    # --------------------------------------------------------
    # Load CSV
    # --------------------------------------------------------

    df = pd.read_csv(file_path)

    print("Rows loaded:", len(df))

    # --------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------

    df.columns = df.columns.str.strip()

    # --------------------------------------------------------
    # Check Label
    # --------------------------------------------------------

    if "Label" not in df.columns:
        print("ERROR: Label column not found")
        continue

    # --------------------------------------------------------
    # Replace infinite values
    # --------------------------------------------------------

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # --------------------------------------------------------
    # Keep required columns
    # --------------------------------------------------------

    missing_features = [
        f for f in feature_names
        if f not in df.columns
    ]

    if missing_features:
        print("ERROR: Missing features:")
        for feature in missing_features:
            print("  -", feature)
        continue

    # --------------------------------------------------------
    # Extract features and labels
    # --------------------------------------------------------

    X = df[feature_names].copy()
    y = df["Label"].astype(str)

    # --------------------------------------------------------
    # Convert features to numeric
    # --------------------------------------------------------

    X = X.apply(pd.to_numeric, errors="coerce")

    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    valid_mask = X.notna().all(axis=1) & y.notna()

    removed = (~valid_mask).sum()

    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    print("Rows removed:", removed)
    print("Rows evaluated:", len(X))

    total_removed += removed
    total_rows += len(X)

    if len(X) == 0:
        continue

    # --------------------------------------------------------
    # Convert labels to numeric IDs
    # --------------------------------------------------------

    label_to_id = {
        label: int(class_id)
        for class_id, label in id_to_label.items()
    }

    unknown_labels = sorted(
        set(y.unique()) - set(label_to_id.keys())
    )

    if unknown_labels:
        print("WARNING: Unknown labels:")
        print(unknown_labels)

        mask = y.isin(label_to_id.keys())

        X = X.loc[mask]
        y = y.loc[mask]

    y_true = y.map(label_to_id).astype(int)

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print("Running model prediction...")

    y_pred = model.predict(X)

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    all_y_true.extend(y_true.tolist())
    all_y_pred.extend(y_pred.tolist())

    # --------------------------------------------------------
    # File-level accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    print(
        f"File accuracy: {accuracy:.4f}"
    )


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("FINAL MODEL PERFORMANCE")
print("=" * 70)

print("Total evaluated rows:", total_rows)
print("Total removed rows:", total_removed)

y_true = np.array(all_y_true)
y_pred = np.array(all_y_pred)

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nAccuracy:    ", f"{accuracy:.4f}")
print("Macro F1:    ", f"{macro_f1:.4f}")
print("Weighted F1: ", f"{weighted_f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

labels = sorted(id_to_label.keys())

target_names = [
    id_to_label[i]
    for i in labels
]

print("\n")
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

print("\nRows = Actual")
print("Columns = Predicted\n")

print("     ", end="")

for i in labels:
    print(f"{i:6}", end="")

print()

for i, row in enumerate(cm):

    print(f"{i:4} ", end="")

    for value in row:
        print(f"{value:6}", end="")

    print()


# ============================================================
# PER-CLASS DETECTION SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("PER-CLASS DETECTION SUMMARY")
print("=" * 70)

for i, label in id_to_label.items():

    actual = np.sum(y_true == i)
    detected = np.sum(
        (y_true == i) &
        (y_pred == i)
    )

    if actual > 0:
        recall = detected / actual
    else:
        recall = 0

    print(
        f"{label:35} "
        f"Actual={actual:8} "
        f"Detected={detected:8} "
        f"Recall={recall:.4f}"
    )


print("\n")
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)