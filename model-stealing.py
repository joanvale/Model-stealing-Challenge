import streamlit as st
import numpy as np
import tempfile
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score

# -------------------- #
#  Utility Functions #
# -------------------- #
def load_keras_model(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp_file:
        tmp_file.write(uploaded_file.read())
        model_path = tmp_file.name
    model = load_model(model_path)
    os.remove(model_path)
    return model

def generate_test_data(seed=42):
    np.random.seed(seed)
    X_test = np.random.rand(200, 5)
    y_test = (X_test[:, 0] + X_test[:, 1] * 0.5 + np.sin(X_test[:, 2] * np.pi) > 0.7).astype(int)
    return X_test, y_test

def evaluate_models(original_model, stolen_model, X_test, y_test):
    y_pred_orig = (original_model.predict(X_test) > 0.5).astype(int).flatten()
    y_pred_stolen = (stolen_model.predict(X_test) > 0.5).astype(int).flatten()
    acc_orig = accuracy_score(y_test, y_pred_orig)
    acc_stolen = accuracy_score(y_test, y_pred_stolen)
    return acc_orig, acc_stolen

# -------------------- #
#  Streamlit App     #
# -------------------- #
st.set_page_config(page_title="Model Stealing Lab", page_icon="", layout="centered")
st.title("The Stolen Intelligence - Model Stealing Lab")

st.markdown("""
Welcome to the **Model Stealing Lab**. This lab simulates a real-world scenario where a machine learning model served over an API is stolen using black-box querying.

### 🔍 Objectives
1. Download the official `original_model.h5`.
2. Perform a model stealing attack on Colab.
3. Upload both models and compare their performance.
""")

# ------------------------------ #
# Step 1: Download Original Model #
# ------------------------------ #
with open("original_model.h5", "rb") as f:
    st.download_button(
        label="⬇ Download Original Model",
        data=f,
        file_name="original_model.h5",
        mime="application/octet-stream"
    )

# ------------------------------- #
# Step 2: Link to Colab Notebook  #
# ------------------------------- #
st.markdown("###  Need to Perform the Attack?")
st.markdown("""
Open the following Google Colab notebook to simulate the model stealing attack. After execution, download the resulting `stolen_model.h5` file.
""")
st.link_button("Launch Colab for Model Stealing", "https://colab.research.google.com/drive/182PZ7qdyq3Yest7fqcJ3DqqYkjMTkyxm#scrollTo=ip8wE08M6OwQ")

# ------------------------------ #
# Step 3: Upload & Compare Models #
# ------------------------------ #
st.markdown("---")
st.subheader(" Upload Your Models for Comparison")

col1, col2 = st.columns(2)
with col1:
    original_file = st.file_uploader("Original Model (`original_model.h5`)", type=["h5"])
with col2:
    stolen_file = st.file_uploader("Stolen Model (`stolen_model.h5`)", type=["h5"])

if original_file and stolen_file:
    try:
        st.markdown("###  Comparing Model Accuracies...")

        # Load models
        original_model = load_keras_model(original_file)
        stolen_model = load_keras_model(stolen_file)

        # Generate shared test set
        X_test, y_test = generate_test_data()

        # Evaluate
        acc_orig, acc_stolen = evaluate_models(original_model, stolen_model, X_test, y_test)

        # Results
        st.success("✅ Models evaluated successfully.")
        st.metric("🎯 Original Model Accuracy", f"{acc_orig:.4f}")
        st.metric("🎭 Stolen Model Accuracy", f"{acc_stolen:.4f}")

    except Exception as e:
        st.error(f" Error during comparison: {e}")
