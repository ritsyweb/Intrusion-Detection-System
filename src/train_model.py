import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)
import joblib

# ============================================================
# PATH SETUP
# ============================================================

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(base_dir, "data", "combined.csv")
model_dir = os.path.join(base_dir, "model")

model_path = os.path.join(model_dir, "ids_model.pkl")
features_path = os.path.join(model_dir, "feature_names.pkl")
label_mapping_path = os.path.join(model_dir, "label_mapping.pkl")

os.makedirs(model_dir, exist_ok=True)

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("NETWORK INTRUSION DETECTION SYSTEM")
print("MODEL TRAINING")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(data_path)

print(f"Dataset loaded: {df.shape[0]:,} rows")

# ============================================================
# DATA CLEANING
# ============================================================

print("\nCleaning data...")

# Remove whitespace from column names
df.columns = df.columns.str.strip()

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove missing values
before = len(df)

df.dropna(inplace=True)

removed = before - len(df)

print(f"Rows removed: {removed:,}")
print(f"Rows remaining: {len(df):,}")

# ============================================================
# LABEL PROCESSING
# ============================================================

label_column = "Label"

if label_column not in df.columns:
    raise ValueError(
        "'Label' column not found.\n"
        f"Available columns: {df.columns.tolist()}"
    )

# Convert labels to strings
labels = df[label_column].astype(str).str.strip()

# ------------------------------------------------------------
# IMPORTANT:
# Explicitly guarantee BENIGN = 0
# ------------------------------------------------------------

unique_labels = sorted(labels.unique())

if "BENIGN" not in unique_labels:
    raise ValueError("BENIGN label not found in dataset.")

attack_labels = sorted(
    label for label in unique_labels
    if label != "BENIGN"
)

ordered_labels = ["BENIGN"] + attack_labels

label_mapping = {
    label: index
    for index, label in enumerate(ordered_labels)
}

inverse_label_mapping = {
    index: label
    for label, index in label_mapping.items()
}

y = labels.map(label_mapping)

# Verify mapping
print("\nLabel mapping:")

for index, label in inverse_label_mapping.items():
    print(f"{index:2d} -> {label}")

# Make sure there are no unmapped labels
if y.isna().any():
    raise ValueError("Some labels could not be mapped.")

y = y.astype(int)

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

class_counts = labels.value_counts()

for label in ordered_labels:
    count = class_counts.get(label, 0)
    percentage = (count / len(labels)) * 100

    print(
        f"{label:<35} "
        f"{count:>10,} "
        f"({percentage:>6.3f}%)"
    )

# ============================================================
# FEATURE SELECTION
# ============================================================

print("\nPreparing features...")

X = df.drop(label_column, axis=1)

# Keep numeric features only
X = X.select_dtypes(include=[np.number])

print(f"Number of features: {X.shape[1]}")

# ============================================================
# SAVE FEATURE NAMES
# ============================================================

feature_names = X.columns.tolist()

joblib.dump(feature_names, features_path)

print("Feature names saved.")

# ============================================================
# SAVE LABEL MAPPING
# ============================================================

joblib.dump(
    {
        "label_to_id": label_mapping,
        "id_to_label": inverse_label_mapping
    },
    label_mapping_path
)

print("Label mapping saved.")

# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\nCreating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train):,}")
print(f"Testing samples:  {len(X_test):,}")

# ============================================================
# MODEL TRAINING
# ============================================================

print("\nTraining Random Forest...")
print("This may take some time...")

model = RandomForestClassifier(
    n_estimators=100,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Model trained successfully.")

# ============================================================
# PREDICTION
# ============================================================

print("\nEvaluating model...")

y_pred = model.predict(X_test)

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy:     {accuracy:.4f}")
print(f"Macro F1:     {macro_f1:.4f}")
print(f"Weighted F1:  {weighted_f1:.4f}")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(len(ordered_labels))),
        target_names=ordered_labels,
        zero_division=0
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(ordered_labels)))
)

print("\nConfusion Matrix:")

print(cm)

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nTop 20 Important Features:")

importance = model.feature_importances_

feature_importance = sorted(
    zip(feature_names, importance),
    key=lambda x: x[1],
    reverse=True
)

for rank, (feature, score) in enumerate(
    feature_importance[:20],
    start=1
):
    print(
        f"{rank:2d}. "
        f"{feature:<40} "
        f"{score:.6f}"
    )

# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(model, model_path)

print("\n" + "=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print(f"\nModel:          {model_path}")
print(f"Features:       {features_path}")
print(f"Label mapping:  {label_mapping_path}")

print("\nTraining complete.")