# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Violence Detection", page_icon="🎥", layout="centered")

IMG_SIZE = 128
MODEL_PATH = "violence_detection_model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title("🎥 Violence Detection System")
st.write("Upload an image and the model will predict whether it shows **Violence** or **NonViolence**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            prediction = model.predict(img_array)[0][0]
            label = "Violence" if prediction > 0.5 else "NonViolence"
            confidence = prediction if prediction > 0.5 else 1 - prediction

        if label == "Violence":
            st.error(f"⚠️ Prediction: **{label}** ({confidence*100:.1f}% confidence)")
        else:
            st.success(f"✅ Prediction: **{label}** ({confidence*100:.1f}% confidence)")
        st.caption(f"Raw model score: {prediction:.4f}")

st.markdown("---")
st.caption("Violence Detection using CNN (Transfer Learning - MobileNetV2) | Accuracy: 87%")