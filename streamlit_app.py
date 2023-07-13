"""Tiny Streamlit demo on top of the FastAPI server.

Run the API first, then in another shell:
    streamlit run streamlit_app.py
"""
import base64
import io
import os

import requests
import streamlit as st
from PIL import Image


API_URL = os.environ.get("SD_LORA_API_URL", "http://localhost:8000")


st.set_page_config(page_title="LoRA SD demo", layout="centered")
st.title("LoRA fine-tuned SD 1.5 - quick demo")

with st.sidebar:
    st.markdown("### Sampling")
    n = st.slider("num images", 1, 4, 1)
    steps = st.slider("steps", 10, 80, 30)
    guidance = st.slider("guidance scale", 1.0, 15.0, 7.5)
    seed_str = st.text_input("seed (blank = random)", value="")
    neg = st.text_area(
        "negative prompt",
        value="blurry, low quality, deformed",
        height=70,
    )

prompt = st.text_input(
    "prompt",
    value="a photo of a sks cat in a tiny astronaut suit",
)

if st.button("generate") and prompt.strip():
    payload = {
        "prompt": prompt,
        "negative_prompt": neg,
        "num_images": int(n),
        "num_inference_steps": int(steps),
        "guidance_scale": float(guidance),
    }
    if seed_str.strip():
        try:
            payload["seed"] = int(seed_str.strip())
        except ValueError:
            st.warning("seed must be an integer; ignoring")

    with st.spinner("generating..."):
        r = requests.post(f"{API_URL}/generate", json=payload, timeout=180)
    if r.status_code != 200:
        st.error(f"server error {r.status_code}: {r.text}")
    else:
        data = r.json()
        cols = st.columns(min(len(data["images_b64"]), 2))
        for i, b64 in enumerate(data["images_b64"]):
            img = Image.open(io.BytesIO(base64.b64decode(b64)))
            cols[i % len(cols)].image(img, use_column_width=True)
