# Image Recognition — Streamlit App

Uses a pretrained **MobileNetV2** model (trained on ImageNet, 1,000 object
categories) to classify any photo you upload. This is Project 2 from the
notebook, wrapped in an interactive UI:

- Upload a photo (or use the built-in sample image)
- See the top prediction + a top-5 ranked table with confidence scores
- Bar chart of prediction probabilities
- Inference time in milliseconds
- A plain-English explanation of what the model is actually doing

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

The first run will download the MobileNetV2 ImageNet weights (~14 MB) —
this only happens once and gets cached by `st.cache_resource`.

## Deploy for free on Streamlit Community Cloud

1. Create a GitHub repo and push `app.py` and `requirements.txt` to it.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick your repo/branch, set the main file to `app.py`.
4. Click **Deploy**.

Note: TensorFlow is a heavy dependency (~500 MB+), so the free tier's first
deploy/build can take several minutes — that's normal.

## Deploy elsewhere (Render, Railway, Hugging Face Spaces, etc.)

Start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

For **Hugging Face Spaces**, choose the "Streamlit" SDK when creating the
Space and upload `app.py` + `requirements.txt`. If you hit memory limits on
a free CPU Space, MobileNetV2 is one of the lightest options available —
switching to a heavier model (ResNet, EfficientNet) would need more RAM.
