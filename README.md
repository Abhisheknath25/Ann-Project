# 🌸 IrisAI: Deep Learning Neural Network & Interactive Web UI

An end-to-end Machine Learning and Deep Learning application for classifying Iris flower species using an **Artificial Neural Network (ANN)** built with **Keras 3 / PyTorch backend** and a baseline **Linear Perceptron (Scikit-Learn)**. 

Features a **modern interactive Web UI** (Flask + Vanilla CSS/JS glassmorphism design), **dynamic 2D petal morphometry visualizer**, **batch CSV prediction**, and a **Streamlit data explorer**.

---

## 🌟 Key Features

- 🧠 **Dual Model Architecture**:
  - **Keras ANN Sequential Model**: `Input(4) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)` achieving **96.7% Test Accuracy** on stratified holdout test split.
  - **Scikit-Learn Linear Perceptron**: Fast baseline classifier achieving **93.3% Test Accuracy**.
- 🎨 **Modern Interactive Web UI**:
  - Dark glassmorphism aesthetic with responsive animations and glowing badges.
  - Real-time debounced sliders for Sepal Length, Sepal Width, Petal Length, and Petal Width.
  - 1-Click Quick Presets for *Setosa*, *Versicolor*, *Virginica*, and *Random* samples.
  - Morphing 2D SVG flower geometry visualizer dynamically reflecting flower measurements.
- 📁 **Batch CSV Classification**: Drag-and-drop CSV uploads with live tabular results preview and CSV export.
- 📊 **Model Metrics Dashboard**: Live convergence history curves over 100 epochs and classification confusion matrix.
- ⚡ **Interactive REST API Console**: Built-in developer console to test `POST /api/predict`.
- 🪻 **Streamlit Alternative UI**: Clean dashboard for data science workflows.

---

## 📁 Project Structure

```
├── model/
│   ├── iris_ann_model.keras      # Serialized Keras Deep Learning ANN
│   ├── perceptron_model.joblib   # Serialized Scikit-Learn Perceptron
│   ├── scaler.joblib             # Fitted StandardScaler
│   ├── encoder.joblib            # Fitted LabelEncoder
│   └── model_meta.json           # Metrics, training curves, confusion matrix
├── static/
│   ├── css/style.css             # Vanilla CSS glassmorphism styling
│   ├── js/app.js                 # Interactive UI logic & SVG visualizer
│   └── images/                   # High-resolution botanical reference illustrations
├── templates/
│   └── index.html                # Modern single-page web UI layout
├── Iris_prediction.ipynb         # Original exploratory data analysis & training notebook
├── train_and_save.py             # Script to train, evaluate, and save models & artifacts
├── predict.py                    # Modular inference engine
├── app.py                        # Flask backend web server & REST API
├── streamlit_app.py              # Streamlit dashboard alternative
├── run_ui.py                     # Universal application launcher
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Abhisheknath25/iris-neural-network-ui.git
cd iris-neural-network-ui
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:5000`**

### 4. (Optional) Run the Streamlit Dashboard
```bash
python -m streamlit run streamlit_app.py
```
Open your browser and navigate to **`http://127.0.0.1:8501`**

### 5. (Optional) Retrain and Export Models
```bash
python train_and_save.py
```

---

## 🔌 REST API Endpoints

### `POST /api/predict`
Predict the species for a single iris flower sample.

**Request Body (JSON):**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2,
  "model_type": "ann"
}
```

**Response (JSON):**
```json
{
  "success": true,
  "predicted_species": "setosa",
  "confidence_percentage": 99.93,
  "probabilities": {
    "setosa": { "percentage": 99.93 },
    "versicolor": { "percentage": 0.07 },
    "virginica": { "percentage": 0.0 }
  },
  "species_info": {
    "botanical_name": "Iris setosa Pall. ex Link",
    "common_name": "Bristle-pointed Iris",
    "petal_category": "Short & Slender Petals"
  }
}
```

---

## 📊 Dataset & Model Performance

- **Dataset**: Fisher's Iris Dataset (150 samples across 3 classes: *Setosa*, *Versicolor*, *Virginica*).
- **Features**: Sepal Length, Sepal Width, Petal Length, Petal Width (in cm).
- **Data Split**: 80% Train (120 samples), 20% Test (30 samples), stratified by class.
- **Preprocessing**: `StandardScaler` (Mean: `[5.84, 3.06, 3.76, 1.20]`).

| Model | Architecture | Optimizer / Loss | Test Accuracy |
| :--- | :--- | :--- | :--- |
| **Artificial Neural Network (ANN)** | 4 -> 16 (ReLU) -> 8 (ReLU) -> 3 (Softmax) | Adam / Categorical Cross-Entropy | **96.7%** |
| **Linear Perceptron** | Single-layer linear threshold unit | Scikit-Learn Perceptron | **93.3%** |

---

## 🛠️ Built With

- **Python 3.14**
- **Keras 3** (PyTorch backend)
- **PyTorch**
- **Scikit-Learn**
- **Flask**
- **Streamlit**
- **Vanilla HTML5 / CSS3 / JavaScript**
- **Chart.js**

---

## 📄 License

This project is licensed under the MIT License - feel free to use and adapt for your own machine learning projects!
