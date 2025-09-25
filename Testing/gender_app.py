import streamlit as st
import joblib
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import os

# === Load Haar cascade ===
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# === Load models ===
rf_model = joblib.load("rf_model_gender.pkl")
svm_model = joblib.load("svm_model_gender.pkl")
cnn_model = load_model("cnn_gender_model.h5")

# === Streamlit page setup ===
st.set_page_config(page_title="Gender Prediction", layout="centered")
st.title("🧠 Gender Prediction from Face Image")

# === Model selection ===
model_choice = st.radio("Select model for prediction", ["Random Forest", "SVM", "CNN"])

# === Upload image ===
uploaded = st.file_uploader("Upload a face image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert('RGB')
    st.image(image, caption="🖼 Uploaded Image", use_column_width=True)

    try:
        img = np.array(image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # === Detect face ===
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        if len(faces) == 0:
            st.error("🚫 No human face detected. This might be an animal or blurry image.")
        else:
            x, y, w, h = max(faces, key=lambda f: f[2]*f[3])

            # ✅ (Optional) relaxed aspect ratio filter — allow side views, smiles
            aspect_ratio = h / w
            if aspect_ratio < 0.9 or aspect_ratio > 2.0:
                st.warning("⚠️ Detected region has unusual proportions, but will be evaluated.")

            # === Preprocess face ===
            face = gray[y:y+h, x:x+w]
            face = cv2.equalizeHist(face)
            face = cv2.resize(face, (64, 64))
            norm = face.astype('float32') / 255.0

            # === Predict ===
            if model_choice == "CNN":
                input_img = np.expand_dims(norm, axis=(0, -1))  # shape (1, 64, 64, 1)
                proba = cnn_model.predict(input_img)[0][0]
            else:
                flat = norm.flatten().reshape(1, -1)
                if model_choice == "Random Forest":
                    proba = rf_model.predict_proba(flat)[0][1]
                elif model_choice == "SVM":
                    proba = svm_model.predict_proba(flat)[0][1]

            label = "Male" if proba >= 0.5 else "Female"
            confidence = proba if label == "Male" else 1 - proba

            st.success(f"🔍 Predicted Gender: **{label}**")
            st.info(f"Confidence: **{confidence:.2%}**")

    except Exception as e:
        st.error("⚠️ Error while processing the image.")
        st.caption(str(e))




