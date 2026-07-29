"""
Image Recognition — Streamlit App
-----------------------------------
Uses a pretrained MobileNetV2 (trained on ImageNet) to classify any photo
you upload into one of 1,000 object categories. From Project 2 of the
"AI Playground: 4 Real-World AI Projects" notebook.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions


# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Image Recognition AI",
    page_icon="🖼️",
    layout="centered",
)


# ------------------------------------------------------------------
# Load the pretrained model once, cache across reruns/sessions
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MobileNetV2 (pretrained on ImageNet)...")
def load_model():
    return MobileNetV2(weights="imagenet")


def classify_image(pil_image, model, top_k=5):
    """Resize/preprocess a PIL image and return top_k (label, probability)."""
    img = pil_image.convert("RGB").resize((224, 224))
    image_array = tf.keras.utils.img_to_array(img)
    image_batch = np.expand_dims(image_array, axis=0)
    processed = preprocess_input(image_batch)

    start = time.time()
    predictions = model.predict(processed, verbose=0)
    elapsed_ms = (time.time() - start) * 1000

    decoded = decode_predictions(predictions, top=top_k)[0]
    results = [(label.replace("_", " ").title(), float(prob)) for _, label, prob in decoded]
    return results, elapsed_ms


FALLBACK_IMAGE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"


@st.cache_data(show_spinner=False)
def load_fallback_image():
    import urllib.request
    with urllib.request.urlopen(FALLBACK_IMAGE_URL) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.title("🖼️ Image Recognition AI")
st.caption(
    "Powered by MobileNetV2, a deep convolutional network pretrained on "
    "1.4 million ImageNet images across 1,000 categories. No training needed — "
    "this is **transfer learning**: we reuse a model someone else already trained."
)

model = load_model()

st.subheader("Provide an image")
uploaded_file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])

use_sample = False
if uploaded_file is None:
    use_sample = st.checkbox("No photo handy? Use a sample image instead")

image = None
if uploaded_file is not None:
    image = Image.open(uploaded_file)
elif use_sample:
    with st.spinner("Downloading sample image..."):
        image = load_fallback_image()

if image is not None:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Input image", use_container_width=True)

    with st.spinner("Running the model..."):
        results, elapsed_ms = classify_image(image, model, top_k=5)

    with col2:
        st.metric("Inference time", f"{elapsed_ms:.1f} ms")
        st.write(f"**Top prediction:** {results[0][0]} ({results[0][1] * 100:.1f}%)")

    st.subheader("Top 5 predictions")
    results_df = pd.DataFrame(results, columns=["Label", "Probability"])
    results_df["Probability"] = results_df["Probability"] * 100

    st.dataframe(
        results_df.style.format({"Probability": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(results_df.set_index("Label")["Probability"])

    with st.expander("What actually happened here?"):
        st.write(
            "The model didn't 'see' the image the way a human does. It converted "
            "the picture into a grid of numbers, resized it to 224x224 pixels, "
            "and passed it through many mathematical layers until the final layer "
            "produced a probability for each of the 1,000 categories it knows. "
            "A high confidence score means the pattern strongly matched something "
            "in its training data — not that the answer is guaranteed correct."
        )
else:
    st.info("Upload a photo above, or check the box to try a sample image.")

st.divider()
st.caption(
    "Built from Project 2 of *AI Playground: 4 Real-World AI Projects*. "
    "MobileNetV2 is a lightweight convolutional neural network — small enough "
    "to run on mobile devices, yet trained on the full ImageNet dataset."
)
