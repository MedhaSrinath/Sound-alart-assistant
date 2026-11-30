import io
import numpy as np, librosa, torch, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

st.set_page_config(page_title="Sound Alert Assistant", page_icon="🔔")
st.title("🔔 Sound Alert Assistant")
st.caption("Student prototype for deaf / hard-of-hearing users. Not reliable enough for safety-critical use.")


@st.cache_resource
def load(name):
    m = get_model(name, pretrained=False)
    m.load_state_dict(torch.load(f"{name}.pt", map_location="cpu"))
    return m.eval()


name = st.sidebar.selectbox("Model", ["resnet", "cnn"])
thr = st.sidebar.slider("Alert confidence threshold", 0.3, 0.95, 0.6)
model = load(name)

up = st.file_uploader("Upload a .wav file", type=["wav"])
rec = st.audio_input("...or record a sound") if hasattr(st, "audio_input") else None
src = up or rec

if src:
    data = src.getvalue()
    st.audio(data)
    y, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True, duration=DUR)
    x = torch.tensor(mel(y))[None, None]
    cam, p = gradcam(model, target_layer(name, model), x)
    k = int(p.argmax()); label = CLASSES[k]

    if label != "other" and p[k] >= thr:
        st.error(f"🚨 ALERT: {label.replace('_', ' ').upper()}  ({p[k]:.0%} confident)")
    else:
        st.success(f"No alert. Top guess: {label.replace('_', ' ')} ({p[k]:.0%})")

    st.bar_chart(dict(zip(CLASSES, p.tolist())))

    spec = x[0, 0].numpy()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].imshow(spec, origin="lower", aspect="auto"); ax[0].set_title("Log-mel spectrogram")
    ax[1].imshow(spec, origin="lower", aspect="auto")
    ax[1].imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.5)
    ax[1].set_title("Grad-CAM: what the model looked at")
    for a in ax:
        a.set_xlabel("time"); a.set_ylabel("mel band")
    st.pyplot(fig)
