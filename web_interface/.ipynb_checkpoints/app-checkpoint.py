import streamlit as st
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as transforms
from pathlib import Path

# Import model handlers
from thyroid_utils import load_thyroid_model, predict_thyroid
from breast_utils import load_breast_model, predict_breast

# Paths
MODEL_DIR = Path("../models")

# Load models
thyroid_model = load_thyroid_model(MODEL_DIR / "thyroid_model.pt")
breast_model = load_breast_model(MODEL_DIR / "breast_model.pt")

# App title
st.set_page_config(page_title="Early Cancer Detection", layout="centered")
st.title("🩺 Early Cancer Detection System")
st.write("Upload a thyroid ultrasound or breast mammogram image to get predictions.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Ask user to choose cancer type (for now, let user select manually)
    cancer_type = st.radio("What type of image is this?", ("Thyroid (Ultrasound)", "Breast (Mammogram)"))

    if st.button("Run Prediction"):
        with st.spinner("Analyzing image..."):
            if cancer_type.startswith("Thyroid"):
                result_img, label, score = predict_thyroid(img, thyroid_model)
                st.image(result_img, caption="Prediction", use_column_width=True)
                st.success(f"Nodule Type: {'Malignant' if label==1 else 'Benign'}")
            else:
                label, score = predict_breast(img, breast_model)
                st.success(f"Prediction: {'Malignant' if label==1 else 'Benign'}")

            # Determine label and severity description
            if label == 1:
                condition = "Malignant"
                if score < 0.6:
                    severity = "Low risk"
                elif score < 0.8:
                    severity = "Moderate risk"
                else:
                    severity = "High risk"
            else:
                condition = "Benign"
                severity = "No cancer detected"

            # Display proper result
            st.success(f"Prediction: {condition} (Confidence: {score:.2f})")
            st.info(f"Severity Assessment: {severity}")
