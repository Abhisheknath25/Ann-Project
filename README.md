# 🌸 IrisAI: Deep Learning Neural Network & Interactive Web UI

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-brightgreen?style=for-the-badge&logo=render)](https://ann-project-70aw.onrender.com)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Ann--Project-blue?style=for-the-badge&logo=github)](https://github.com/Abhisheknath25/Ann-Project)
[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Framework](https://img.shields.io/badge/Keras%203-PyTorch%20Backend-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://keras.io)
[![Accuracy](https://img.shields.io/badge/Test_Accuracy-96.7%25-success?style=for-the-badge)](https://ann-project-70aw.onrender.com)

An end-to-end Machine Learning and Deep Learning application for classifying Iris flower species using an **Artificial Neural Network (ANN)** built with **Keras 3 / PyTorch backend** and a baseline **Linear Perceptron (Scikit-Learn)**.

Features a **modern interactive Web UI** (Flask + Vanilla CSS/JS glassmorphism design), **dynamic 2D petal morphometry visualizer**, **batch CSV prediction**, and a **Streamlit data explorer**.

---

## 🌐 Live Web Application

🚀 **Experience the live deployed application:**  
### 👉 **[https://ann-project-70aw.onrender.com](https://ann-project-70aw.onrender.com)**

---

## 🌟 Key Features

- 🧠 **Dual Model Intelligence**:
  - **Keras ANN Sequential Model**: `Input(4) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)` achieving **96.7% Test Accuracy** on stratified holdout test split.
  - **Scikit-Learn Linear Perceptron**: Fast baseline classifier achieving **93.3% Test Accuracy**.
- 🎨 **Modern Interactive Web UI**:
  - Dark glassmorphism aesthetic with responsive animations, custom fonts (*Outfit* & *Inter*), and glowing badges.
  - Real-time debounced sliders for Sepal Length, Sepal Width, Petal Length, and Petal Width.
  - 1-Click Quick Presets for *Setosa*, *Versicolor*, *Virginica*, and *Random* samples.
  - Morphing 2D SVG flower geometry visualizer that dynamically reflects flower measurements in real-time.
- 📁 **Batch CSV Classification**: Drag-and-drop CSV uploads with live tabular results preview and CSV export.
- 📊 **Model Metrics Dashboard**: Live convergence history curves over 100 epochs and classification confusion matrix.
- ⚡ **Interactive REST API Console**: Built-in developer console to test `POST /api/predict`.
- 🪻 **Streamlit Alternative UI**: Clean dashboard for data science workflows.

---

## 📁 Project Structure

```
├── model/
│   ├── iris_ann_model.keras      # Serialized Keras Deep Learning ANN
│   ├── iris_ann_weights.joblib   # Portable zero-overhead ANN tensor weights
│   ├── iris_ann_weights.json     # JSON-formatted weights & biases
│   ├── perceptron_model.joblib   # Serialized Scikit-Learn Perceptron
│   ├── scaler.joblib             # Fitted StandardScaler
│   ├── encoder.joblib            # Fitted LabelEncoder
│   └── model_meta.json           # Metrics, training curves, confusion matrix
├── static/
│   ├── css/style.css             # Vanilla CSS glassmorphism design system
│   ├── js/app.js                 # Interactive UI logic & dynamic SVG morphometry
│   └── images/                   # High-resolution botanical reference illustrations
├── templates/
│   └── index.html                # Modern single-page web UI layout
├── Iris_prediction.ipynb         # Original exploratory data analysis & training notebook
├── train_and_save.py             # Script to train, evaluate, and save models & artifacts
├── predict.py                    # Modular lightweight inference engine
├── app.py                        # Flask backend web server & REST API
├── streamlit_app.py              # Streamlit dashboard alternative
├── run_ui.py                     # Universal application launcher
├── Procfile                      # Cloud production process declaration
├── requirements.txt              # Production Python dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Quick Start Guide (Local Setup)

### 1. Clone the Repository
```bash
git clone https://github.com/Abhisheknath25/Ann-Project.git
cd Ann-Project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application (Flask)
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

## 🔌 REST API Documentation

You can query the live cloud API directly from any application or terminal.

### Endpoint: `POST /api/predict`

**Live URL:**
```text
https://ann-project-70aw.onrender.com/api/predict
```

**cURL Example:**
```bash
curl -X POST https://ann-project-70aw.onrender.com/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
    "model_type": "ann"
  }'
```

**Response (JSON):**
```json
{
  "success": true,
  "model_used": "Keras Deep Learning ANN",
  "predicted_species": "setosa",
  "class_index": 0,
  "confidence": 0.9993,
  "confidence_percentage": 99.93,
  "probabilities": {
    "setosa": {
      "percentage": 99.93,
      "probability": 0.9993
    },
    "versicolor": {
      "percentage": 0.07,
      "probability": 0.0007
    },
    "virginica": {
      "percentage": 0.0,
      "probability": 0.0
    }
  },
  "species_info": {
    "botanical_name": "Iris setosa Pall. ex Link",
    "common_name": "Bristle-pointed Iris",
    "short_name": "Setosa",
    "petal_category": "Short & Slender Petals"
  }
}
```

---

## 📊 Dataset & Model Performance

- **Dataset**: Fisher's Iris Dataset (150 samples across 3 classes: *Setosa*, *Versicolor*, *Virginica*).
- **Features**: Sepal Length, Sepal Width, Petal Length, Petal Width (in cm).
- **Data Split**: 80% Train (120 samples), 20% Test (30 samples), stratified by class.
- **Normalization**: `StandardScaler` (Mean: `[5.84, 3.06, 3.76, 1.20]`).

| Model | Architecture | Optimizer / Loss | Test Accuracy |
| :--- | :--- | :--- | :--- |
| **Artificial Neural Network (ANN)** | 4 -> 16 (ReLU) -> 8 (ReLU) -> 3 (Softmax) | Adam / Categorical Cross-Entropy | **96.7%** |
| **Linear Perceptron** | Single-layer linear threshold unit | Scikit-Learn Perceptron | **93.3%** |

---

## 🛠️ Tech Stack

- **Deep Learning**: Keras 3, PyTorch, Scikit-Learn
- **Web Backend**: Flask, Gunicorn
- **Data Science Dashboard**: Streamlit
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism), JavaScript (ES6+), Chart.js
- **Cloud Deployment**: Render.com, GitHub

---

## 📄 License

This project is licensed under the [MIT License](LICENSE) - feel free to use, modify, and build upon it!
