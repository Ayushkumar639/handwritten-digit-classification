"""Streamlit interface: draw a digit with the mouse and get a prediction."""
import os, sys, json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from src.prediction import load_artifacts, canvas_to_features, predict_digit

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="wide")

MODEL_FILES = {
    "Best model (auto-selected)": "best_model.joblib",
    "SVM (RBF)": "svm_rbf.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "KNN": "knn.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Gaussian Naive Bayes": "gaussian_naive_bayes.joblib",
}


@st.cache_resource
def get_artifacts(file):
    return load_artifacts(file)


if not os.path.exists(os.path.join(BASE, "models", "best_model.joblib")):
    st.error("Trained models not found. Run `python main.py` first.")
    st.stop()

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

st.title("✍️ Handwritten Digit Recognition")
st.caption("A comparative study of classical machine-learning classifiers · scikit-learn digits dataset (8×8, 64 features)")

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Classifier", list(MODEL_FILES.keys()))
    stroke = st.slider("Pen thickness", 10, 30, 18)
    bj = os.path.join(BASE, "outputs", "best_model.json")
    if os.path.exists(bj):
        b = json.load(open(bj))
        st.info(f"Best model on test set: **{b['best_model']}** ({b['accuracy']*100:.2f}% accuracy)")
    st.markdown("**How to use**\n1. Draw one digit (0–9) in the box.\n2. Click **Predict**.\n3. Use **Clear** to start again.")

left, right = st.columns([1, 1.2])
with left:
    st.subheader("Draw a digit")
    canvas = st_canvas(stroke_width=stroke, stroke_color="#FFFFFF", background_color="#000000",
                       height=300, width=300, drawing_mode="freedraw", update_streamlit=True, return_image_data=True,
                       key=f"canvas_{st.session_state.canvas_key}")
    c1, c2 = st.columns(2)
    predict_clicked = c1.button("🔍 Predict", type="primary", use_container_width=True)
    if c2.button("🗑️ Clear", use_container_width=True):
        st.session_state.canvas_key += 1
        st.rerun()

with right:
    st.subheader("Prediction")
    if predict_clicked:
        if canvas.image_data is None:
            st.warning("Please draw a digit first.")
        else:
            feats = canvas_to_features(canvas.image_data)
            if feats is None:
                st.warning("The canvas is empty – draw a digit first.")
            else:
                model, scaler = get_artifacts(MODEL_FILES[choice])
                pred, proba = predict_digit(model, scaler, feats)
                m1, m2 = st.columns(2)
                m1.metric("Predicted digit", pred)
                if proba is not None:
                    m2.metric("Confidence", f"{proba.max()*100:.1f}%")
                    st.bar_chart(pd.DataFrame({"Probability": proba}, index=[str(i) for i in range(10)]))
                else:
                    st.info("This classifier does not provide class probabilities.")
                fig, ax = plt.subplots(figsize=(2.2, 2.2))
                ax.imshow(feats.reshape(8, 8), cmap="gray_r"); ax.axis("off")
                ax.set_title("Model input (8×8)", fontsize=9)
                st.pyplot(fig); plt.close(fig)
    else:
        st.write("Draw a digit and press **Predict** to see the result.")
