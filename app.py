from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Baca X-ray Dada", layout="wide")


@st.cache_resource
def load_model(name):
    return tf.keras.models.load_model(MODELS / f"{name}.keras")


def gradcam(model, x, idx):
    """Area gambar yang paling memengaruhi prediksi MobileNetV2."""
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    scaled = x / 127.5 - 1
    with tf.GradientTape() as tape:
        feat = base(scaled, training=False)
        tape.watch(feat)
        h = model.get_layer("gap")(feat)
        score = model.get_layer("head")(h)[:, idx]
    grad = tape.gradient(score, feat)
    weight = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weight * feat, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (160, 160)).numpy()[..., 0]


st.title("Baca X-ray dada")
st.caption("Proyek pembelajaran, bukan alat diagnosis medis.")

choice = st.sidebar.radio("Model", ["MobileNetV2", "CNN", "Ensemble"])
file = st.file_uploader("Unggah foto X-ray dada (PNG atau JPG)", type=["png", "jpg", "jpeg"])

if file is None:
    st.info("Unggah satu gambar X-ray untuk melihat hasil prediksi.")
else:
    img = Image.open(file).convert("RGB")
    # resize sama persis dengan saat training
    x = tf.image.resize(np.array(img), (160, 160))[None]
    names = {"MobileNetV2": ["mobilenetv2"], "CNN": ["cnn"],
             "Ensemble": ["cnn", "mobilenetv2"]}[choice]
    prob = np.mean([load_model(n).predict(x, verbose=0)[0] for n in names], axis=0)
    idx = int(prob.argmax())

    left, right = st.columns(2)
    left.image(img, caption="Gambar asli", use_container_width=True)
    right.subheader(f"{CLASSES[idx]} ({prob[idx]:.1%})")
    right.bar_chart(pd.DataFrame({"Probabilitas": prob}, index=CLASSES), horizontal=True)

    if choice == "MobileNetV2":
        cam = gradcam(load_model("mobilenetv2"), x, idx)
        heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
        overlay = 0.6 * x[0].numpy() + 0.4 * heat
        right.image(overlay.astype(np.uint8), caption="Grad-CAM: area yang diperhatikan model")

if (MODELS / "metrics.csv").exists():
    st.subheader("Perbandingan model pada data uji")
    st.dataframe(pd.read_csv(MODELS / "metrics.csv"), hide_index=True)