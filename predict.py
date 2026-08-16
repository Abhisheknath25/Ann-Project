import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib

# Ensure UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Configure Keras backend
os.environ["KERAS_BACKEND"] = "torch"
import keras

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Cached model & preprocessor instances
_CACHE = {
    "ann_model": None,
    "perceptron_model": None,
    "scaler": None,
    "encoder": None,
    "metadata": None
}

SPECIES_DETAILS = {
    "setosa": {
        "botanical_name": "Iris setosa Pall. ex Link",
        "common_name": "Bristle-pointed Iris",
        "short_name": "Setosa",
        "color": "#818cf8",
        "gradient": "linear-gradient(135deg, #4f46e5 0%, #818cf8 100%)",
        "accent": "#6366f1",
        "badge_class": "badge-setosa",
        "description": "Easily identified by its distinctly short, narrow petals and broad sepals. Native to subarctic and coastal meadows.",
        "avg_measurements": {"sepal_length": 5.01, "sepal_width": 3.43, "petal_length": 1.46, "petal_width": 0.25},
        "petal_category": "Short & Slender Petals",
        "icon": "🌸"
    },
    "versicolor": {
        "botanical_name": "Iris versicolor L.",
        "common_name": "Harlequin Blueflag",
        "short_name": "Versicolor",
        "color": "#38bdf8",
        "gradient": "linear-gradient(135deg, #0284c7 0%, #38bdf8 100%)",
        "accent": "#0ea5e9",
        "badge_class": "badge-versicolor",
        "description": "Known as the Blue Flag iris. Exhibits balanced proportions with intermediate petal length and elegant purple-blue venation.",
        "avg_measurements": {"sepal_length": 5.94, "sepal_width": 2.77, "petal_length": 4.26, "petal_width": 1.33},
        "petal_category": "Intermediate Balanced Petals",
        "icon": "🪻"
    },
    "virginica": {
        "botanical_name": "Iris virginica L.",
        "common_name": "Virginia Iris",
        "short_name": "Virginica",
        "color": "#ec4899",
        "gradient": "linear-gradient(135deg, #db2777 0%, #f472b6 100%)",
        "accent": "#e11d48",
        "badge_class": "badge-virginica",
        "description": "Distinguished by significantly elongated petals, robust sepals, and deep violet blossoms. The largest flower profile of the three.",
        "avg_measurements": {"sepal_length": 6.59, "sepal_width": 2.97, "petal_length": 5.55, "petal_width": 2.03},
        "petal_category": "Long & Broad Petals",
        "icon": "🌺"
    }
}

def load_artifacts():
    global _CACHE
    if _CACHE["ann_model"] is None:
        keras_path = os.path.join(MODEL_DIR, "iris_ann_model.keras")
        if not os.path.exists(keras_path):
            raise FileNotFoundError(f"Model file not found at {keras_path}. Run train_and_save.py first.")
        
        _CACHE["ann_model"] = keras.models.load_model(keras_path)
        _CACHE["scaler"] = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        _CACHE["encoder"] = joblib.load(os.path.join(MODEL_DIR, "encoder.joblib"))
        _CACHE["perceptron_model"] = joblib.load(os.path.join(MODEL_DIR, "perceptron_model.joblib"))
        
        meta_path = os.path.join(MODEL_DIR, "model_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                _CACHE["metadata"] = json.load(f)
        else:
            _CACHE["metadata"] = {}

    return _CACHE

def get_model_meta():
    artifacts = load_artifacts()
    return artifacts["metadata"]

def predict_single(sepal_length, sepal_width, petal_length, petal_width, model_type="ann"):
    """
    Predict Iris species for a single set of 4 measurements.
    """
    artifacts = load_artifacts()
    scaler = artifacts["scaler"]
    encoder = artifacts["encoder"]
    ann_model = artifacts["ann_model"]
    perceptron_model = artifacts["perceptron_model"]

    # Format input array
    features = np.array([[float(sepal_length), float(sepal_width), float(petal_length), float(petal_width)]])
    features_scaled = scaler.transform(features)

    classes = list(encoder.classes_) # ['setosa', 'versicolor', 'virginica']

    if model_type.lower() == "perceptron":
        pred_idx = int(perceptron_model.predict(features_scaled)[0])
        pred_species = classes[pred_idx]
        
        # Approximate decision function confidence via softmax
        decision = perceptron_model.decision_function(features_scaled)[0]
        if hasattr(decision, '__len__') and len(decision) == 3:
            exp_d = np.exp(decision - np.max(decision))
            probs = (exp_d / np.sum(exp_d)).tolist()
        else:
            # Fallback one-hot probability
            probs = [1.0 if i == pred_idx else 0.0 for i in range(3)]
        
        confidence = float(probs[pred_idx])
    else:
        # Default: Keras Artificial Neural Network (ANN)
        probs_raw = ann_model.predict(features_scaled, verbose=0)[0]
        probs = [float(p) for p in probs_raw]
        pred_idx = int(np.argmax(probs))
        pred_species = classes[pred_idx]
        confidence = float(probs[pred_idx])

    # Probability map
    probability_map = {}
    for i, cls_name in enumerate(classes):
        probability_map[cls_name] = {
            "species": cls_name,
            "probability": round(float(probs[i]), 4),
            "percentage": round(float(probs[i]) * 100, 2),
            "info": SPECIES_DETAILS.get(cls_name, {})
        }

    # Species detail metadata
    species_info = SPECIES_DETAILS.get(pred_species, {})

    # Comparison metrics (difference from average species measurements)
    avg_diff = {}
    if "avg_measurements" in species_info:
        for k, v in species_info["avg_measurements"].items():
            user_val = float(locals()[k])
            diff = round(user_val - v, 2)
            avg_diff[k] = {"diff": diff, "avg": v, "user": user_val}

    return {
        "success": True,
        "model_used": "Keras Deep Learning ANN" if model_type.lower() != "perceptron" else "Scikit-Learn Perceptron",
        "predicted_species": pred_species,
        "class_index": pred_idx,
        "confidence": round(confidence, 4),
        "confidence_percentage": round(confidence * 100, 2),
        "probabilities": probability_map,
        "species_info": species_info,
        "input_features": {
            "sepal_length": float(sepal_length),
            "sepal_width": float(sepal_width),
            "petal_length": float(petal_length),
            "petal_width": float(petal_width)
        },
        "scaled_features": features_scaled[0].tolist(),
        "benchmark_comparison": avg_diff
    }

def predict_batch(records_or_df, model_type="ann"):
    """
    Predict species for multiple records (DataFrame or list of dicts/lists).
    """
    artifacts = load_artifacts()
    scaler = artifacts["scaler"]
    encoder = artifacts["encoder"]
    ann_model = artifacts["ann_model"]
    perceptron_model = artifacts["perceptron_model"]
    classes = list(encoder.classes_)

    if isinstance(records_or_df, pd.DataFrame):
        df = records_or_df.copy()
    else:
        df = pd.DataFrame(records_or_df)

    # Standardize column names if needed
    col_map = {}
    for c in df.columns:
        c_clean = str(c).strip().lower().replace(" ", "_").replace("-", "_")
        if "sepal" in c_clean and "len" in c_clean:
            col_map[c] = "sepal_length"
        elif "sepal" in c_clean and "wid" in c_clean:
            col_map[c] = "sepal_width"
        elif "petal" in c_clean and "len" in c_clean:
            col_map[c] = "petal_length"
        elif "petal" in c_clean and "wid" in c_clean:
            col_map[c] = "petal_width"
    
    if len(col_map) == 4:
        df = df.rename(columns=col_map)

    required_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    for col in required_cols:
        if col not in df.columns:
            # Fallback by positional index if 4 numerical columns exist
            if df.shape[1] >= 4:
                df.columns = required_cols + list(df.columns[4:])
                break
            else:
                raise ValueError(f"Missing required feature column: '{col}'")

    X_raw = df[required_cols].astype(float).values
    X_scaled = scaler.transform(X_raw)

    if model_type.lower() == "perceptron":
        preds_idx = perceptron_model.predict(X_scaled)
        decisions = perceptron_model.decision_function(X_scaled)
        results = []
        for i, idx in enumerate(preds_idx):
            sp = classes[int(idx)]
            results.append({
                "index": i,
                "sepal_length": float(X_raw[i, 0]),
                "sepal_width": float(X_raw[i, 1]),
                "petal_length": float(X_raw[i, 2]),
                "petal_width": float(X_raw[i, 3]),
                "predicted_species": sp,
                "confidence_percentage": 100.0,
                "botanical_name": SPECIES_DETAILS.get(sp, {}).get("botanical_name", "")
            })
    else:
        probs = ann_model.predict(X_scaled, verbose=0)
        preds_idx = np.argmax(probs, axis=1)
        results = []
        for i, idx in enumerate(preds_idx):
            sp = classes[int(idx)]
            conf = float(probs[i, idx])
            results.append({
                "index": i,
                "sepal_length": float(X_raw[i, 0]),
                "sepal_width": float(X_raw[i, 1]),
                "petal_length": float(X_raw[i, 2]),
                "petal_width": float(X_raw[i, 3]),
                "predicted_species": sp,
                "confidence_percentage": round(conf * 100, 2),
                "setosa_prob": round(float(probs[i, 0]) * 100, 2),
                "versicolor_prob": round(float(probs[i, 1]) * 100, 2),
                "virginica_prob": round(float(probs[i, 2]) * 100, 2),
                "botanical_name": SPECIES_DETAILS.get(sp, {}).get("botanical_name", "")
            })

    return {
        "success": True,
        "total_records": len(results),
        "model_used": "Keras Deep Learning ANN" if model_type.lower() != "perceptron" else "Scikit-Learn Perceptron",
        "predictions": results
    }

if __name__ == "__main__":
    test_res = predict_single(5.1, 3.5, 1.4, 0.2)
    print("Test Single Prediction (Iris Setosa sample):")
    print(json.dumps(test_res, indent=2))
