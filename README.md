# Tomato Leaf Disease Detector

Streamlit web app for a deep learning lab project: a MobileNetV2 CNN, fine-tuned on PlantVillage tomato leaf images, classifies 10 classes (9 diseases + healthy). It shows the top-3 predictions, a Grad-CAM heat map and short management notes.

Test accuracy 95.8% (macro F1 0.958) on a held-out test set of 450 images (model v2: MobileNetV2 fine-tuned from block 10, 160x160 input, 7,123 training/validation images).

Run locally:
```
pip install -r requirements.txt
streamlit run app/app.py
```

The trained model is stored in `model/` as three parts (to stay under the web upload size limit); the app joins them automatically on first start.
