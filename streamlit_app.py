import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="CIFAR-10 Image Classifier", page_icon="🖼️", layout="centered")

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

st.title("🖼️ Image Classification using CNN (CIFAR-10)")
st.write("Developed as part of the **EncoderX Internship** using Python, TensorFlow/Keras, and CNN.")

@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model("image_classification_model.h5")

model = load_cnn()

uploaded_file = st.file_uploader("Upload an image (JPG/PNG) to classify", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_resized = image.resize((32, 32))
    img_array = np.array(img_resized, dtype="float32") / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_batch)[0]
    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx]) * 100

    st.success(f"**Prediction:** {CLASS_NAMES[pred_idx].upper()} ({confidence:.1f}% confidence)")
    st.bar_chart({CLASS_NAMES[i]: float(preds[i]) for i in range(10)})
