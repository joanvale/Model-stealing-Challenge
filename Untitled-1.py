# ==========================
# Streamlit Frontend (App)
# ==========================

import streamlit as st
import numpy as np
import os
import tempfile
from tensorflow.keras.models import load_model
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Model Stealing Lab", layout="centered")
# --------------------------
# Load Pre-generated Test Data
# --------------------------
@st.cache_data
def load_test_data():
    data = load_diabetes()
    X, y = data.data, (data.target > 140).astype(int)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    _, X_test, _, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    return X_test, y_test

X_test, y_test = load_test_data()

# --------------------------
# Utility to Load Uploaded Model
# --------------------------
def load_uploaded_model(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
        tmp.write(uploaded_file.read())
        model_path = tmp.name
    model = load_model(model_path)
    os.remove(model_path)
    return model

# --------------------------
# Evaluate Uploaded Model
# --------------------------
def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    preds_binary = (preds > 0.5).astype(int).flatten()
    return accuracy_score(y_test, preds_binary)

# --------------------------
# Streamlit UI
# --------------------------

st.title("🧠 Model Stealing Lab")

st.markdown("""
This lab demonstrates **black-box model stealing** using adaptive querying.

### Instructions:
1. Use the Google Colab notebook to perform model stealing.
2. Query the backend prediction API (you won't see the model or data).
3. Upload your `stolen_model.h5` below to evaluate how close it performs.
""")

st.markdown("---")
st.subheader("Step 1: Launch the Attack")
st.link_button("Open Model Stealing Notebook", "https://colab.research.google.com/drive/182PZ7qdyq3Yest7fqcJ3DqqYkjMTkyxm")

st.markdown("---")
st.subheader("Step 2: Upload Your Stolen Model")
uploaded_file = st.file_uploader("Upload `stolen_model.h5`", type=["h5"])

if uploaded_file:
    try:
        model = load_uploaded_model(uploaded_file)
        acc = evaluate_model(model, X_test, y_test)
        st.success("Stolen model evaluated successfully.")
        st.metric("Stolen Model Accuracy", f"{acc:.4f}")
    except Exception as e:
        st.error(f"Error loading or evaluating model: {e}")
