import os
import sys
import pandas as pd
import streamlit as st

# Ensure UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import predict

st.set_page_config(
    page_title="IrisAI • Neural Network Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark glassmorphism styling in Streamlit
st.markdown("""
<style>
    .main {
        background-color: #090d16;
    }
    .stMetric {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
    }
    .species-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(129, 140, 248, 0.3);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌸 IrisAI: Deep Learning Species Intelligence")
st.caption("Trained on Keras 3 (PyTorch backend) & Scikit-Learn • 96.7% Test Accuracy")

# Sidebar Controls
st.sidebar.header("⚙️ Model & Input Configuration")
model_choice = st.sidebar.radio(
    "Select Classifier Model:",
    ["Deep Neural Net (ANN)", "Linear Perceptron"],
    index=0
)
model_type = "ann" if "ANN" in model_choice else "perceptron"

st.sidebar.subheader("Quick Presets")
col_p1, col_p2 = st.sidebar.columns(2)
if col_p1.button("🌸 Setosa"):
    st.session_state["sl"] = 5.1
    st.session_state["sw"] = 3.5
    st.session_state["pl"] = 1.4
    st.session_state["pw"] = 0.2
if col_p2.button("🪻 Versicolor"):
    st.session_state["sl"] = 5.9
    st.session_state["sw"] = 2.8
    st.session_state["pl"] = 4.2
    st.session_state["pw"] = 1.3
col_p3, col_p4 = st.sidebar.columns(2)
if col_p3.button("🌺 Virginica"):
    st.session_state["sl"] = 6.5
    st.session_state["sw"] = 3.0
    st.session_state["pl"] = 5.5
    st.session_state["pw"] = 2.0

# Sliders
sl = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, st.session_state.get("sl", 5.1), 0.1)
sw = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, st.session_state.get("sw", 3.5), 0.1)
pl = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, st.session_state.get("pl", 1.4), 0.1)
pw = st.sidebar.slider("Petal Width (cm)", 0.1, 2.6, st.session_state.get("pw", 0.2), 0.1)

# Main Section
col1, col2 = st.columns([1.2, 1])

# Perform Prediction
result = predict.predict_single(sl, sw, pl, pw, model_type=model_type)
sp = result["predicted_species"]
info = result["species_info"]
conf = result["confidence_percentage"]

with col1:
    st.subheader("🎯 Classification Result")
    
    st.markdown(f"""
    <div class="species-card" style="border-color: {info.get('color', '#818cf8')}; box-shadow: 0 0 25px {info.get('color', '#818cf8')}33;">
        <h2 style="margin: 0; color: #fff;">{info.get('icon', '🌸')} Iris {info.get('short_name', sp.title())}</h2>
        <p style="color: #94a3b8; font-style: italic; margin-top: 4px;">{info.get('botanical_name', '')}</p>
        <h3 style="color: #34d399; margin: 12px 0;">{conf}% Confidence</h3>
        <p style="color: #cbd5e1; line-height: 1.5;">{info.get('description', '')}</p>
        <span style="display: inline-block; background: rgba(255,255,255,0.1); padding: 4px 12px; border-radius: 20px; font-size: 12px; color: #a5b4fc;">
            {info.get('petal_category', '')}
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Probabilities breakdown
    st.write("#### 📊 Class Probability Distribution")
    probs = result["probabilities"]
    prob_df = pd.DataFrame([
        {"Species": "Iris Setosa", "Probability (%)": probs["setosa"]["percentage"]},
        {"Species": "Iris Versicolor", "Probability (%)": probs["versicolor"]["percentage"]},
        {"Species": "Iris Virginica", "Probability (%)": probs["virginica"]["percentage"]}
    ])
    st.bar_chart(prob_df.set_index("Species"))

with col2:
    st.subheader("🌿 Botanical Reference")
    img_path = f"static/images/{sp}.jpg"
    if os.path.exists(img_path):
        st.image(img_path, caption=f"Iris {sp.title()} Reference Specimen", use_container_width=True)

    st.write("#### 📐 Morphology Metrics")
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Sepal Area", f"{sl * sw:.2f} cm²", delta=f"{result['benchmark_comparison']['sepal_length']['diff']} cm vs avg")
    m_col2.metric("Petal Area", f"{pl * pw:.2f} cm²", delta=f"{result['benchmark_comparison']['petal_length']['diff']} cm vs avg")

# Dataset & Architecture Tabs
tab1, tab2, tab3 = st.tabs(["📁 Batch CSV Upload", "🧠 Model Topology", "📈 Training History"])

with tab1:
    st.write("Upload a CSV with `sepal_length, sepal_width, petal_length, petal_width`:")
    uploaded_file = st.file_uploader("Choose CSV", type="csv")
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        res_batch = predict.predict_batch(df_batch, model_type=model_type)
        res_df = pd.DataFrame(res_batch["predictions"])
        st.dataframe(res_df, use_container_width=True)
        
        csv_data = res_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Predictions CSV", csv_data, "iris_predictions.csv", "text/csv")

with tab2:
    st.markdown("""
    - **Input Layer**: 4 features (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`)
    - **Hidden Layer 1**: 16 neurons with `ReLU` activation
    - **Hidden Layer 2**: 8 neurons with `ReLU` activation
    - **Output Layer**: 3 neurons with `Softmax` activation (Probabilities for Setosa, Versicolor, Virginica)
    - **Loss**: Categorical Cross-Entropy | **Optimizer**: Adam (lr=0.001)
    """)

with tab3:
    meta = predict.get_model_meta()
    if meta and "training_history" in meta:
        hist = meta["training_history"]
        chart_df = pd.DataFrame({
            "Train Accuracy": hist["accuracy"],
            "Val Accuracy": hist["val_accuracy"]
        })
        st.line_chart(chart_df)
