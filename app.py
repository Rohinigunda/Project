import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load model
model = load_model("plant_disease_model.h5")

st.title("🌿 Plant Disease Detection")

uploaded_file = st.file_uploader("Upload Plant Leaf Image")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")

    img = image.resize((224,224))
    img = np.array(img)/255.0
    img = img.reshape(1,224,224,3)

    prediction = model.predict(img)
    st.write("Prediction:", prediction)