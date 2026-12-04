# 🍅 Tomato Leaf Disease Detector

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://tomato-leafs-detector.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20accuracy-95.8%25-1f8a4c)

A deep learning web app that identifies **9 tomato leaf diseases** (or a healthy leaf) from a photo. It uses a fine-tuned **MobileNetV2** CNN and **Grad-CAM** to show which part of the leaf drove each prediction.

### 👉 Try it live: **[tomato-leafs-detector.streamlit.app](https://tomato-leafs-detector.streamlit.app)**

---

## Features

- **Three ways to test:** upload a photo, pick one of 10 built-in sample leaves, or use your camera
- **Instant diagnosis:** predicted disease, confidence, and an interactive top-5 chart
- **Explainable AI:** Grad-CAM heat map with an adjustable strength slider
- **Disease guidance:** short description and suggested management for each class
- **Model performance tab:** accuracy, F1 and top-3 accuracy, an interactive confusion matrix and per-class scores
- **Download result:** save the diagnosis as a text summary

## Classes

Bacterial spot · Early blight · Late blight · Leaf Mold · Septoria leaf spot · Spider mites · Target spot · Yellow Leaf Curl Virus · Mosaic virus · Healthy

## Results

All scores are on the same **450 held-out test images** that the models never saw during training.

| Model | Input | Training images | Accuracy | Macro F1 |
|---|---|---|---|---|
| Custom CNN (from scratch) | 128 px | 2,099 | 84.7% | 0.847 |
| MobileNetV2, frozen backbone | 128 px | 2,099 | 74.7% | 0.741 |
| MobileNetV2, fine-tuned | 128 px | 2,099 | 87.3% | 0.873 |
| **MobileNetV2, fine-tuned (v2, deployed)** | **160 px** | **5,986** | **95.8%** | **0.958** |

The deployed model's top-3 accuracy is **99.6%**.

### Key findings
- Transfer learning with fine-tuning beat the CNN trained from scratch.
- More training data plus a higher input resolution raised accuracy from 87.3% to 95.8%. The biggest gains were on visually similar classes (Early vs Late blight, Leaf Mold vs Septoria).
- Pretrained models are far more robust to image noise, low light and preprocessing changes than a CNN trained from scratch.
- Grad-CAM shows that the fine-tuned model focuses on the leaf and its lesions rather than the background.

## Method

1. **Data:** [PlantVillage](https://arxiv.org/abs/1511.08060) tomato subset, stratified train / validation / test split.
2. **Preprocessing:** one shared resize function for training, evaluation and the app, so preprocessing stays consistent.
3. **Augmentation:** flips, rotation, zoom, shift, brightness and contrast, plus class weighting for the smaller classes.
4. **Model:** MobileNetV2 pretrained on ImageNet. The classifier head is trained first, then the backbone is fine-tuned from `block_10` at a low learning rate with BatchNorm frozen.
5. **Evaluation:** accuracy, macro precision / recall / F1, confusion matrix, Grad-CAM, and robustness tests against blur, noise, lighting, JPEG compression and occlusion.

## Project structure

```
app/app.py              Streamlit web app
src/plant_disease.py    data pipeline, model builders, Grad-CAM, metrics
model/                  trained model (stored in 3 parts, joined automatically) + class names + metrics
samples/                10 held-out sample leaves used in the app
requirements.txt
```

## Run locally

```bash
git clone https://github.com/JoyChowdhury12/tomato-leaf-disease-detector.git
cd tomato-leaf-disease-detector
pip install -r requirements.txt
streamlit run app/app.py
```

## Limitations

- Trained on lab photos of single leaves on plain backgrounds, so accuracy drops on field photos with busy backgrounds, several leaves or poor lighting.
- Only covers tomato leaves and these 10 classes.
- A decision-support demo, not a replacement for an agricultural expert.

## Dataset

Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.

## Author

**Joy Roy Chowdhury** — AI Engineer · Full-Stack Developer · Researcher

[GitHub](https://github.com/JoyChowdhury12) · [LinkedIn](https://www.linkedin.com/in/joyroychowdhury-researcher) · [ORCID](https://orcid.org/0009-0004-7132-1255)
