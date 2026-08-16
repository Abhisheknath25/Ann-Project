import os
import sys
import json
import warnings

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import joblib

# Set Keras backend to torch for Python 3.14 compatibility
os.environ["KERAS_BACKEND"] = "torch"
import keras
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.utils import to_categorical

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings('ignore')

def train_and_save():
    print("=" * 60)
    print("Training & Saving Iris Classification Models")
    print("=" * 60)

    # 1. Ensure model output directory exists
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)

    # 2. Load Iris Dataset
    iris = load_iris()
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.DataFrame(iris.data, columns=feature_names)
    target_names = list(iris.target_names)  # ['setosa', 'versicolor', 'virginica']
    df['species'] = [target_names[i] for i in iris.target]

    print(f"Dataset shape: {df.shape}")
    print(f"Target species: {target_names}")
    print("Class distribution:\n", df['species'].value_counts())

    X = df.drop(columns=['species'])
    y = df['species']

    # 3. Label Encoding
    encoder = LabelEncoder()
    y_int = encoder.fit_transform(y)
    
    # 4. Train/Test Split (80/20 Stratified, random_state=42 matching notebook)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_int, test_size=0.2, random_state=42, stratify=y_int
    )

    # 5. Feature Scaling (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # Note: use transform on test for best ML practice

    # 6. Train Linear Perceptron Model
    print("\n--- Training Scikit-Learn Perceptron Model ---")
    perceptron = Perceptron(max_iter=1000, random_state=42)
    perceptron.fit(X_train_scaled, y_train)
    y_pred_percep = perceptron.predict(X_test_scaled)
    percep_acc = float(accuracy_score(y_test, y_pred_percep))
    print(f"Perceptron Test Accuracy: {percep_acc * 100:.2f}%")

    # 7. Train Keras Artificial Neural Network (ANN)
    print("\n--- Training Keras ANN (Sequential Dense 16 -> 8 -> 3) ---")
    y_train_cat = to_categorical(y_train, num_classes=3)
    y_test_cat = to_categorical(y_test, num_classes=3)

    # Replicate exact architecture from notebook with Input layer
    ann_model = Sequential([
        Input(shape=(4,)),
        Dense(16, activation='relu', name='dense_1'),
        Dense(8, activation='relu', name='dense_2'),
        Dense(3, activation='softmax', name='output_layer')
    ])

    ann_model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    ann_model.summary()

    history = ann_model.fit(
        X_train_scaled,
        y_train_cat,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        verbose=1
    )

    ann_eval = ann_model.evaluate(X_test_scaled, y_test_cat, verbose=0)
    ann_loss, ann_acc = float(ann_eval[0]), float(ann_eval[1])
    print(f"\nANN Test Loss: {ann_loss:.4f} | Test Accuracy: {ann_acc * 100:.2f}%")

    # Get predictions and classification report
    y_pred_ann_probs = ann_model.predict(X_test_scaled)
    y_pred_ann = np.argmax(y_pred_ann_probs, axis=1)
    
    ann_cm = confusion_matrix(y_test, y_pred_ann).tolist()
    percep_cm = confusion_matrix(y_test, y_pred_percep).tolist()
    clf_report = classification_report(y_test, y_pred_ann, target_names=target_names, output_dict=True)

    # 8. Save Model Artifacts
    print("\n--- Saving Model Artifacts to 'model/' ---")
    
    # Save Keras Model & Weights
    keras_path = os.path.join(model_dir, "iris_ann_model.keras")
    ann_model.save(keras_path)
    print(f"Saved Keras ANN model: {keras_path}")

    # Save portable weights for lightweight cloud deployment (Zero-CUDA footprint)
    weights_list = [w.numpy().tolist() for w in ann_model.weights]
    joblib.dump(weights_list, os.path.join(model_dir, "iris_ann_weights.joblib"))
    with open(os.path.join(model_dir, "iris_ann_weights.json"), "w") as f:
        json.dump(weights_list, f)
    print("Saved portable ANN weights (joblib & json)")

    # Save Scaler and Encoder
    scaler_joblib_path = os.path.join(model_dir, "scaler.joblib")
    scaler_pkl_path = os.path.join(model_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_joblib_path)
    joblib.dump(scaler, scaler_pkl_path)
    print(f"Saved StandardScaler: {scaler_joblib_path}")

    encoder_joblib_path = os.path.join(model_dir, "encoder.joblib")
    encoder_pkl_path = os.path.join(model_dir, "encoder.pkl")
    joblib.dump(encoder, encoder_joblib_path)
    joblib.dump(encoder, encoder_pkl_path)
    print(f"Saved LabelEncoder: {encoder_joblib_path}")

    # Save Perceptron Model
    percep_joblib_path = os.path.join(model_dir, "perceptron_model.joblib")
    joblib.dump(perceptron, percep_joblib_path)
    print(f"Saved Perceptron model: {percep_joblib_path}")

    # Calculate feature stats for UI sliders and benchmarks
    stats = {}
    for col in feature_names:
        stats[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "q25": float(df[col].quantile(0.25)),
            "q50": float(df[col].quantile(0.50)),
            "q75": float(df[col].quantile(0.75))
        }

    # Species benchmarks (mean values per species)
    species_benchmarks = {}
    for sp in target_names:
        sp_df = df[df['species'] == sp]
        species_benchmarks[sp] = {
            col: round(float(sp_df[col].mean()), 2) for col in feature_names
        }

    # 9. Save Metadata JSON
    metadata = {
        "model_name": "Iris Flower Classification Neural Network",
        "framework": "Keras 3 (PyTorch backend) & Scikit-Learn",
        "features": feature_names,
        "classes": target_names,
        "metrics": {
            "ann_accuracy": ann_acc,
            "ann_loss": ann_loss,
            "perceptron_accuracy": percep_acc,
            "classification_report": clf_report,
            "ann_confusion_matrix": ann_cm,
            "perceptron_confusion_matrix": percep_cm
        },
        "training_history": {
            "accuracy": [float(x) for x in history.history.get('accuracy', [])],
            "val_accuracy": [float(x) for x in history.history.get('val_accuracy', [])],
            "loss": [float(x) for x in history.history.get('loss', [])],
            "val_loss": [float(x) for x in history.history.get('val_loss', [])]
        },
        "feature_statistics": stats,
        "species_benchmarks": species_benchmarks,
        "scaler_params": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist()
        },
        "model_architecture": [
            {"layer": "Input", "units": 4, "activation": "none", "description": "4 Iris morphology features"},
            {"layer": "Dense 1", "units": 16, "activation": "relu", "description": "Hidden layer with 16 neurons"},
            {"layer": "Dense 2", "units": 8, "activation": "relu", "description": "Hidden layer with 8 neurons"},
            {"layer": "Output", "units": 3, "activation": "softmax", "description": "Probability distribution over 3 species"}
        ]
    }

    metadata_path = os.path.join(model_dir, "model_meta.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved Model Metadata: {metadata_path}")

    print("\n[SUCCESS] All models and artifacts have been successfully trained and saved!")
    return metadata

if __name__ == "__main__":
    train_and_save()
