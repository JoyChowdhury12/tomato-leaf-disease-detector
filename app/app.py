"""
Tomato Leaf Disease Detector - Streamlit web app.

Run from the project folder:
    streamlit run app/app.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image
from tensorflow import keras

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import plant_disease as pdl  # noqa: E402

GITHUB_URL = "https://github.com/JoyChowdhury12/tomato-leaf-disease-detector"
MODEL_DIR = os.path.join(ROOT, "model")
SAMPLE_DIR = os.path.join(ROOT, "samples")

GREEN, RED, AMBER, BLUE = "#1f8a4c", "#c0392b", "#d68910", "#257de0"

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
INFO = {k.lower(): v for k, v in DISEASE_INFO.items()}

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1200px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, rgba(31,138,76,.14), rgba(37,125,224,.10));
       border: 1px solid rgba(31,138,76,.25);}
.hero h1 {font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {margin: 0; opacity: .85; font-size: 1.02rem;}
.badges {margin-top: .8rem; display: flex; flex-wrap: wrap; gap: .45rem; align-items: center;}
.badge {font-size: .78rem; padding: .22rem .65rem; border-radius: 999px;
        background: rgba(127,127,127,.12); border: 1px solid rgba(127,127,127,.25);}
.gh-btn {font-size: .8rem; padding: .25rem .75rem; border-radius: 999px; text-decoration: none !important;
         background: #24292f; color: #fff !important; font-weight: 600;}
.gh-btn:hover {background: #000;}
.result {border-radius: 14px; padding: 1.1rem 1.2rem; margin-bottom: .9rem; border: 1px solid;}
.result .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .75;}
.result .name {font-size: 1.65rem; font-weight: 700; line-height: 1.25; margin: .15rem 0 .35rem 0;}
.result .conf {font-size: .95rem;}
.ok {background: rgba(31,138,76,.10); border-color: rgba(31,138,76,.45);}
.bad {background: rgba(192,57,43,.08); border-color: rgba(192,57,43,.40);}
.warn-box {background: rgba(214,137,16,.10); border: 1px solid rgba(214,137,16,.45);
           border-radius: 10px; padding: .55rem .8rem; font-size: .9rem; margin-bottom: .8rem;}
.info-card {border-radius: 12px; padding: .9rem 1rem; background: rgba(127,127,127,.07);
            border: 1px solid rgba(127,127,127,.2); margin-bottom: .6rem; font-size: .93rem;}
.info-card b {display: block; margin-bottom: .2rem;}
.stat {border-radius: 12px; padding: .9rem 1rem; background: rgba(127,127,127,.07);
       border: 1px solid rgba(127,127,127,.2);}
.stat .v {font-size: 1.7rem; font-weight: 700;}
.stat .k {font-size: .82rem; opacity: .75;}
.footer {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid rgba(127,127,127,.25);
         font-size: .85rem; opacity: .8; text-align: center;}
</style>
"""


# ----------------------------------------------------------------------------- model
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


@st.cache_resource(show_spinner="Loading the model...")
def load_model_and_meta():
    ensure_model_file()
    model = keras.models.load_model(MODEL_PATH)
    with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
        meta = json.load(f)
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else None
    return model, meta, metrics


@st.cache_data(show_spinner=False)
def predict(img_bytes_key, img):
    model, meta, _ = load_model_and_meta()
    x = pdl.preprocess_array(img, meta["img_size"])
    probs = model.predict(x[None].astype("float32"), verbose=0)[0]
    return x, probs


def sample_files():
    if not os.path.isdir(SAMPLE_DIR):
        return []
    return sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))


# ----------------------------------------------------------------------------- UI parts
def hero(meta, metrics):
    acc = f"{metrics['accuracy'] * 100:.1f}% test accuracy" if metrics else "CNN classifier"
    st.markdown(f"""
<div class="hero">
  <h1>🍅 Tomato Leaf Disease Detector</h1>
  <p>Upload a photo of a tomato leaf. A fine-tuned MobileNetV2 CNN identifies 9 diseases or a healthy leaf,
     and shows which part of the leaf drove its decision.</p>
  <div class="badges">
    <span class="badge">🎯 {acc}</span>
    <span class="badge">🧠 MobileNetV2 · transfer learning</span>
    <span class="badge">🌿 {len(meta['classes'])} classes</span>
    <span class="badge">🔍 Grad-CAM explanations</span>
    <a class="gh-btn" href="{GITHUB_URL}" target="_blank">★ View on GitHub</a>
  </div>
</div>""", unsafe_allow_html=True)


def get_input_image():
    mode = st.radio("Choose an image source", ["📁 Upload a photo", "🌿 Try a sample leaf", "📷 Use camera"],
                    horizontal=True, label_visibility="collapsed")
    if mode.startswith("📁"):
        f = st.file_uploader("Leaf image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp"])
        if f is not None:
            return Image.open(f).convert("RGB"), f.name
    elif mode.startswith("🌿"):
        files = sample_files()
        chosen = st.session_state.get("sample")
        with st.expander("🌿 Pick a sample leaf (held out from training)", expanded=chosen not in files):
            cols = st.columns(5)
            for i, fname in enumerate(files):
                with cols[i % 5]:
                    st.image(os.path.join(SAMPLE_DIR, fname), width="stretch")
                    if st.button(fname.rsplit(".", 1)[0].replace("_", " "), key=f"s_{fname}", width="stretch"):
                        st.session_state["sample"] = fname
                        st.rerun()
        chosen = st.session_state.get("sample")
        if chosen in files:
            return Image.open(os.path.join(SAMPLE_DIR, chosen)).convert("RGB"), f"sample: {chosen}"
    else:
        shot = st.camera_input("Take a photo of a single leaf on a plain background")
        if shot is not None:
            return Image.open(shot).convert("RGB"), "camera photo"
    return None, None


def confidence_chart(probs, names, top_k=5):
    order = np.argsort(probs)[::-1][:top_k]
    df = pd.DataFrame({"Class": [names[i] for i in order], "Confidence": [float(probs[i]) for i in order]})
    df["Rank"] = ["Top prediction"] + ["Other"] * (len(df) - 1)
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("Confidence:Q", axis=alt.Axis(format="%", title=None, grid=False), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Class:N", sort=None, title=None),
        color=alt.Color("Rank:N", scale=alt.Scale(domain=["Top prediction", "Other"], range=[BLUE, "#9dc8f7"]),
                        legend=None),
        tooltip=["Class", alt.Tooltip("Confidence:Q", format=".1%")])
    text = bars.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text("Confidence:Q", format=".1%"),
                                                                   color=alt.value("#666666"))
    return (bars + text).properties(height=34 * len(df))


def diagnose_tab(model, meta):
    names = meta["pretty"]
    img, source = get_input_image()
    if img is None:
        st.info("👆 Upload a leaf photo, pick a sample leaf, or use your camera to get a diagnosis.")
        return

    arr = np.array(img)
    x, probs = predict(source + str(arr.shape) + str(int(arr.sum()) % 100003), arr)
    order = np.argsort(probs)[::-1]
    top, conf = int(order[0]), float(probs[order[0]])
    label = names[top]
    healthy = label.lower() == "healthy"

    st.divider()
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        show_cam = st.toggle("Show Grad-CAM heat map", value=True,
                             help="Highlights the leaf regions that most influenced the prediction.")
        display = np.array(img.resize((384, 384)))
        if show_cam:
            alpha = st.slider("Heat-map strength", 0.1, 0.9, 0.45, 0.05)
            cam, _ = pdl.grad_cam(model, x, top)
            c1, c2 = st.columns(2)
            c1.image(display, caption="Your image", width="stretch")
            c2.image(pdl.overlay_cam(display, cam, alpha=alpha), caption="Where the model looked (red = most important)",
                     width="stretch")
        else:
            st.image(display, caption=f"Your image ({source})", width="stretch")

    with right:
        css = "ok" if healthy else "bad"
        icon = "✅" if healthy else "⚠️"
        status = "Leaf looks healthy" if healthy else "Disease detected"
        st.markdown(f"""
<div class="result {css}">
  <div class="label">{icon} {status}</div>
  <div class="name">{label}</div>
  <div class="conf">Confidence: <b>{conf * 100:.1f}%</b></div>
</div>""", unsafe_allow_html=True)
        st.progress(conf)
        if conf < 0.6:
            st.markdown('<div class="warn-box">⚠️ Low confidence. Try a clearer, well-lit photo of a single '
                        'leaf on a plain background.</div>', unsafe_allow_html=True)
        st.markdown("**Top predictions**")
        st.altair_chart(confidence_chart(probs, names), width="stretch")

        about, manage = INFO.get(label.lower(), ("", ""))
        if about:
            st.markdown(f'<div class="info-card"><b>🔬 About</b>{about}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card"><b>🌱 Suggested management</b>{manage}</div>', unsafe_allow_html=True)

        report = (f"Tomato Leaf Disease Detector - result\nImage: {source}\nPrediction: {label} ({conf * 100:.1f}%)\n"
                  + "".join(f"  {names[i]}: {probs[i] * 100:.1f}%\n" for i in order[:3])
                  + (f"About: {about}\nManagement: {manage}\n" if about else "")
                  + f"Model: MobileNetV2, {meta['img_size']}x{meta['img_size']} input\nSource code: {GITHUB_URL}\n")
        st.download_button("⬇️ Download result", report, file_name="leaf_diagnosis.txt", width="stretch")


def stat(col, value, key):
    col.markdown(f'<div class="stat"><div class="v">{value}</div><div class="k">{key}</div></div>',
                 unsafe_allow_html=True)


def performance_tab(meta, metrics):
    if not metrics:
        st.info("Performance metrics are not available.")
        return
    names = meta["pretty"]
    st.markdown(f"Evaluated on **{metrics['test_images']} held-out test images** that the model never saw during training.")
    c = st.columns(4)
    stat(c[0], f"{metrics['accuracy'] * 100:.1f}%", "Accuracy")
    stat(c[1], f"{metrics['f1_macro']:.3f}", "Macro F1-score")
    stat(c[2], f"{metrics['top3_accuracy'] * 100:.1f}%", "Top-3 accuracy")
    stat(c[3], f"+{(metrics['accuracy'] - metrics['v1_accuracy']) * 100:.1f} pts", "vs. first model (87.3%)")

    st.markdown("#### Confusion matrix")
    st.caption("Rows are the true disease, columns the prediction. Hover over a cell for details.")
    cm = np.array(metrics["confusion_matrix"])
    rows = []
    for i, t in enumerate(names):
        for j, p in enumerate(names):
            rows.append({"True": t, "Predicted": p, "Count": int(cm[i, j]),
                         "Share": cm[i, j] / max(cm[i].sum(), 1)})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(x=alt.X("Predicted:N", sort=names, title="Predicted class"),
                                y=alt.Y("True:N", sort=names, title="True class"))
    heat = base.mark_rect().encode(
        color=alt.Color("Share:Q", scale=alt.Scale(range=["#f4f8fd", "#0e3d7e"], domain=[0, 1]),
                        legend=alt.Legend(format="%", title="Share of true class")),
        tooltip=["True", "Predicted", "Count", alt.Tooltip("Share:Q", format=".1%")])
    txt = base.mark_text(fontSize=11).encode(
        text=alt.condition("datum.Count > 0", "Count:Q", alt.value("")),
        color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value("#191919")))
    st.altair_chart((heat + txt).properties(height=430), width="stretch")

    st.markdown("#### Per-class scores")
    pc = pd.DataFrame(metrics["per_class"]).T.rename(columns={"f1-score": "F1", "precision": "Precision",
                                                             "recall": "Recall", "support": "Test images"})
    pc["Test images"] = pc["Test images"].astype(int)
    st.dataframe(pc.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
                 width="stretch")


def about_tab(meta, metrics):
    st.markdown(f"""
#### Project
A deep learning lab project on **plant disease detection with CNNs**. The full code, training notebook and
experiments are on **[GitHub]({GITHUB_URL})**.

#### Dataset
**PlantVillage** (Hughes & Salathé, 2015), tomato subset with 10 classes: Bacterial spot, Early blight,
Late blight, Leaf Mold, Septoria leaf spot, Spider mites, Target spot, Yellow Leaf Curl Virus, Mosaic virus
and Healthy. All images are lab photos of single leaves on plain backgrounds.

#### Method
- Compared a **custom CNN** (trained from scratch), **MobileNetV2 with a frozen backbone**, and **fine-tuned MobileNetV2**.
- The final model is MobileNetV2 pre-trained on ImageNet and fine-tuned from block 10 onwards.
  Input is {meta['img_size']}×{meta['img_size']} with data augmentation (flips, rotation, zoom, brightness, contrast) and class weighting.
- **Grad-CAM** shows which image regions drove each prediction.
- Robustness was tested against blur, noise, lighting changes, JPEG compression and occlusion.

#### Limitations
- Trained on lab images, so accuracy drops on real field photos with busy backgrounds, several leaves or poor lighting.
- Only covers tomato leaves and these 10 classes. Other plants or diseases will still get one of these labels.
- This is a decision-support demo, not a replacement for an agricultural expert.
""")


def main():
    st.set_page_config(page_title="Tomato Leaf Disease Detector", page_icon="🍅", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    model, meta, metrics = load_model_and_meta()

    with st.sidebar:
        st.markdown("### 🍅 Leaf Disease Detector")
        st.link_button("★ Source code on GitHub", GITHUB_URL, width="stretch")
        st.markdown("---")
        st.markdown("**Model**")
        st.markdown(f"MobileNetV2 (fine-tuned)  \nInput: {meta['img_size']}×{meta['img_size']} px  \n"
                    f"Classes: {len(meta['classes'])}")
        if metrics:
            st.markdown(f"Test accuracy: **{metrics['accuracy'] * 100:.1f}%**")
        st.markdown("---")
        st.markdown("**Tips for best results**")
        st.markdown("- One leaf per photo\n- Plain, light background\n- Good, even lighting\n- Leaf fills most of the frame")
        st.markdown("---")
        st.caption("Decision-support tool trained on lab images. Not a substitute for an agricultural expert.")

    hero(meta, metrics)
    t1, t2, t3 = st.tabs(["🔍 Diagnose", "📊 Model performance", "ℹ️ About"])
    with t1:
        diagnose_tab(model, meta)
    with t2:
        performance_tab(meta, metrics)
    with t3:
        about_tab(meta, metrics)

    st.markdown(f'<div class="footer">Built with TensorFlow & Streamlit · Deep Learning Lab Project · '
                f'<a href="{GITHUB_URL}" target="_blank">GitHub repository</a></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
