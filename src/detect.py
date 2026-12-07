import os
import joblib
import pandas as pd

# ============================================================
# PATH SETUP
# ============================================================

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(
    base_dir,
    "model",
    "ids_model.pkl"
)

features_path = os.path.join(
    base_dir,
    "model",
    "feature_names.pkl"
)

label_mapping_path = os.path.join(
    base_dir,
    "model",
    "label_mapping.pkl"
)

# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(model_path)
feature_names = joblib.load(features_path)
label_mapping = joblib.load(label_mapping_path)

id_to_label = label_mapping["id_to_label"]

print("IDS model loaded.")
print(f"Features: {len(feature_names)}")
print(f"Classes: {len(id_to_label)}")


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(features_dict):
    """
    Predict the attack class for a single flow.

    Returns:
        {
            "class_id": int,
            "label": str,
            "confidence": float
        }
    """

    # --------------------------------------------------------
    # Create dataframe
    # --------------------------------------------------------

    df = pd.DataFrame([features_dict])

    # --------------------------------------------------------
    # Add missing features
    # --------------------------------------------------------

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    # --------------------------------------------------------
    # Remove unexpected features and enforce exact order
    # --------------------------------------------------------

    df = df[feature_names]

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    class_id = int(model.predict(df)[0])

    # --------------------------------------------------------
    # Prediction probability
    # --------------------------------------------------------

    probabilities = model.predict_proba(df)[0]

    confidence = float(probabilities[class_id])

    # --------------------------------------------------------
    # Convert ID → readable attack name
    # --------------------------------------------------------

    label = id_to_label[class_id]

    return {
        "class_id": class_id,
        "label": label,
        "confidence": confidence
    }