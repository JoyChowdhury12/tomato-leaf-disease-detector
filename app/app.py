"""
Tomato Leaf Disease Detector - Streamlit web app.

Run from the project folder:
    streamlit run app/app.py
"""
import os
import sys
import json

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import plant_disease as pdl  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "model")
def _model_parts():
    return sorted(f for f in os.listdir(MODEL_DIR) if f.startswith("best_model.keras.part"))


# The joined file is named after the parts' total size, so uploading a new model
# (new parts) automatically creates a fresh joined file instead of reusing an old one.
MODEL_PATH = os.path.join(
    MODEL_DIR, f"best_model_{sum(os.path.getsize(os.path.join(MODEL_DIR, f)) for f in _model_parts())}.keras")


def ensure_model_file():
    """The model is stored in GitHub as small parts (web upload limit); join them once."""
    if os.path.exists(MODEL_PATH):
        return
    tmp = MODEL_PATH + ".tmp"
    with open(tmp, "wb") as out:
        for part in _model_parts():
            with open(os.path.join(MODEL_DIR, part), "rb") as f:
                out.write(f.read())
    os.replace(tmp, MODEL_PATH)

DISEASE_INFO = {
    "Bacterial spot": ("Bacterium (Xanthomonas spp.). Small dark, water-soaked spots that may have yellow halos.",
                       "Use disease-free seed and transplants, avoid overhead watering, apply copper-based sprays, rotate crops."),
    "Early blight": ("Fungus (Alternaria solani). Brown spots with concentric rings ('target' look), usually on older leaves first.",
                     "Remove infected lower leaves, mulch, keep foliage dry, rotate crops, use a labelled fungicide if severe."),
    "Late blight": ("Oomycete (Phytophthora infestans). Large greasy grey-green patches that turn brown; spreads fast in cool, wet weather.",
                    "Remove and destroy infected plants promptly, avoid wet foliage, use resistant varieties and protective fungicides."),
    "Leaf Mold": ("Fungus (Passalora fulva). Pale yellow spots on the upper surface with olive-green mould underneath.",
                  "Improve ventilation, lower humidity (especially in greenhouses), prune for airflow, remove affected leaves."),
    "Septoria leaf spot": ("Fungus (Septoria lycopersici). Many small round spots with dark borders and grey centres.",
                           "Remove infected leaves, avoid splashing water, stake plants, rotate crops, use fungicide if needed."),
    "Spider Mites": ("Pest (Tetranychus urticae). Fine yellow speckling, bronzing and webbing on leaves.",
                     "Spray leaves with water, use insecticidal soap or miticide, encourage predatory mites, avoid drought stress."),
    "Target Spot": ("Fungus (Corynespora cassiicola). Brown lesions with light centres and concentric rings.",
                    "Improve airflow, remove crop debris, avoid long leaf wetness, apply a labelled fungicide."),
    "Yellow Leaf Curl Virus": ("Virus spread by whiteflies. Upward-curling, yellowing leaves and stunted growth.",
                                      "Control whiteflies, use insect netting and resistant varieties, remove infected plants."),
    "Mosaic Virus": ("Virus spread by contact, tools and seed. Light/dark green mottling and distorted leaves.",
                            "Remove infected plants, disinfect tools and hands, use certified seed and resistant varieties."),
    "Healthy": ("No disease symptoms detected.", "Keep up regular monitoring, balanced watering and fertilisation."),
}


@st.cache_resource
def load_model_and_classes():
    ensure_model_file()
    model = keras.models.load_model(MODEL_PATH)
    with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
        meta = json.load(f)
    return model, meta


def main():
    st.set_page_config(page_title="Tomato Leaf Disease Detector", page_icon="🍅", layout="wide")
    st.title("🍅 Tomato Leaf Disease Detector")
    st.caption("Deep learning (CNN) model trained on the PlantVillage tomato leaf images. "
               "Upload a photo of a single tomato leaf.")

    model, meta = load_model_and_classes()
    img_size = meta["img_size"]
    names = meta["pretty"]

    with st.sidebar:
        st.header("About")
        st.write(f"Model: **{model.name}**  \nInput size: {img_size}×{img_size}  \nClasses: {len(names)}")
        show_cam = st.checkbox("Show Grad-CAM explanation", value=True)
        st.info("This tool supports, but does not replace, an agricultural expert. "
                "It was trained on lab photos with plain backgrounds, so field photos may be less accurate.")

    file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "bmp"])
    if file is None:
        return

    img = np.array(Image.open(file).convert("RGB"))
    x = pdl.preprocess_array(img, img_size)  # same resize as in training
    probs = model.predict(x[None].astype("float32"), verbose=0)[0]
    order = np.argsort(probs)[::-1]
    top = order[0]

    c1, c2, c3 = st.columns([1, 1, 1.2])
    with c1:
        st.subheader("Uploaded image")
        st.image(img, use_container_width=True)
    with c2:
        if show_cam:
            st.subheader("Where the model looked")
            cam, _ = pdl.grad_cam(model, x, top)
            st.image(pdl.overlay_cam(x, cam), use_container_width=True)
            st.caption("Red areas had the most influence on the prediction.")
    with c3:
        st.subheader("Prediction")
        label = names[top]
        conf = probs[top] * 100
        if label == "Healthy":
            st.success(f"**{label}** ({conf:.1f}% confidence)")
        else:
            st.error(f"**{label}** ({conf:.1f}% confidence)")
        if conf < 60:
            st.warning("Low confidence - try a clearer, well-lit photo of a single leaf.")
        st.write("**Top 3 predictions**")
        for i in order[:3]:
            st.progress(float(probs[i]), text=f"{names[i]}: {probs[i]*100:.1f}%")
        info = {k.lower(): v for k, v in DISEASE_INFO.items()}
        about, manage = info.get(label.lower(), ("", ""))
        if about:
            st.write(f"**About:** {about}")
            st.write(f"**Suggested management:** {manage}")


if __name__ == "__main__":
    main()
