"""
Plant Disease Detection Using CNN - core library.

Contains everything shared by the training script, the Colab notebook and the web app:
  * dataset indexing and stratified train/val/test split
  * tf.data input pipelines with augmentation
  * model builders (custom CNN baseline, MobileNetV2 transfer learning)
  * evaluation helpers (metrics, confusion matrix, sample predictions)
  * Grad-CAM explanations
  * robustness tests with field-like image corruptions
"""
import os
import json
import time
import random

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def pretty_name(cls):
    """'Tomato___Tomato_Yellow_Leaf_Curl_Virus' -> 'Yellow Leaf Curl Virus'."""
    name = cls.split("___")[-1].replace("_", " ").strip()
    name = name.replace("Tomato ", "")
    name = name.replace("Spider mites Two-spotted spider mite", "Spider Mites")
    return name.title() if name.islower() else name


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def index_dataset(root, max_per_class=None, seed=SEED):
    """Return (paths, labels, class_names) for a folder-per-class dataset."""
    class_names = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    rng = random.Random(seed)
    paths, labels = [], []
    for idx, cls in enumerate(class_names):
        files = sorted(f for f in os.listdir(os.path.join(root, cls)) if f.lower().endswith(IMG_EXTS))
        if max_per_class:
            rng.shuffle(files)
            files = files[:max_per_class]
        paths += [os.path.join(root, cls, f) for f in files]
        labels += [idx] * len(files)
    return np.array(paths), np.array(labels), class_names


def split_dataset(paths, labels, val_size=0.15, test_size=0.15, seed=SEED):
    """Stratified train / validation / test split (70/15/15 by default)."""
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        paths, labels, test_size=test_size, stratify=labels, random_state=seed)
    rel_val = val_size / (1 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def resize_uint8(img, img_size):
    """THE single resize used everywhere (training pipeline, evaluation and the web app).

    Using one function matters: an earlier version resized test images with OpenCV
    (INTER_AREA) while training used tf.image.resize. The images differed by only ~3 grey
    levels per pixel on average, but test accuracy of the custom CNN fell from 84.7% to 66.4%.
    """
    img = tf.image.resize(img, (img_size, img_size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)


def load_image(path, img_size):
    """Read an image from disk as uint8 RGB numpy array resized to img_size x img_size."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return resize_uint8(img, img_size).numpy()


def preprocess_array(img, img_size):
    """For an already-decoded RGB array (e.g. an upload in the web app)."""
    return resize_uint8(np.asarray(img)[..., :3], img_size).numpy()


def load_images(paths, img_size):
    return np.stack([load_image(p, img_size) for p in paths])


def _decode(path, label, img_size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    # uint8 keeps the in-memory cache small (~150 KB per 224px image)
    return resize_uint8(img, img_size), label


def make_dataset(paths, labels, img_size, batch_size=32, training=False, cache=True):
    """tf.data pipeline producing float32 images in [0, 255] (models normalise internally)."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: _decode(p, y, img_size), num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def class_weights(labels, n_classes):
    """Inverse-frequency class weights (useful for the imbalanced full dataset)."""
    counts = np.bincount(labels, minlength=n_classes)
    total = counts.sum()
    return {i: total / (n_classes * c) for i, c in enumerate(counts) if c > 0}


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def augmentation_block():
    """Light augmentation that mimics natural variation in leaf photos."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="augmentation")


def build_custom_cnn(n_classes, img_size, dropout=0.4):
    """Baseline CNN trained from scratch: 4 conv blocks + global pooling head.

    BatchNorm momentum is 0.9 (Keras default 0.99). With the default, the moving mean/variance
    lagged far behind the fast-changing weights on a small dataset, so validation accuracy stayed
    near 25% while training accuracy was above 70%. A faster momentum fixed the gap."""
    inp = keras.Input((img_size, img_size, 3), name="image")
    x = augmentation_block()(inp)
    x = layers.Rescaling(1.0 / 255, name="rescale")(x)
    for i, filters in enumerate([32, 64, 128, 256]):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{i+1}a")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i+1}a")(x)
        x = layers.ReLU(name=f"relu{i+1}a")(x)
        name = "last_conv" if i == 3 else f"conv{i+1}b"
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=name)(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i+1}b")(x)
        x = layers.ReLU(name="last_conv_relu" if i == 3 else f"relu{i+1}b")(x)
        x = layers.MaxPooling2D(name=f"pool{i+1}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout / 2, name="dropout2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inp, out, name="CustomCNN")


def build_mobilenetv2(n_classes, img_size, weights="imagenet", dropout=0.3):
    """MobileNetV2 transfer-learning model.

    The backbone layers are built directly into this model (not nested) so Grad-CAM
    can reach the last convolutional activation ('out_relu').
    `weights` can be 'imagenet' or a path to a local no-top .h5 file.
    """
    inp = keras.Input((img_size, img_size, 3), name="image")
    x = augmentation_block()(inp)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mnv2_preprocess")(x)  # == preprocess_input
    base = keras.applications.MobileNetV2(include_top=False, weights=weights,
                                          input_tensor=x, input_shape=(img_size, img_size, 3))
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(n_classes, activation="softmax", name="predictions")(x)
    model = keras.Model(inp, out, name="MobileNetV2")
    set_backbone_trainable(model, trainable=False)
    return model


def backbone_layers(model):
    head = {"image", "augmentation", "mnv2_preprocess", "gap", "dropout", "predictions"}
    return [l for l in model.layers if l.name not in head and not isinstance(l, keras.layers.InputLayer)]


def set_backbone_trainable(model, trainable, unfreeze_from=None):
    """Freeze the backbone, or unfreeze it from layer name `unfreeze_from` onwards.
    BatchNorm layers stay frozen during fine-tuning (standard practice for small datasets)."""
    unfreeze = False
    for layer in backbone_layers(model):
        if unfreeze_from is None or layer.name == unfreeze_from:
            unfreeze = trainable
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = unfreeze if trainable else False


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def standard_callbacks(ckpt_path, patience=5):
    return [
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ]


def last_conv_layer_name(model):
    for name in ("out_relu", "last_conv_relu"):
        try:
            model.get_layer(name)
            return name
        except ValueError:
            pass
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            return layer.name
    raise ValueError("No 4D layer found")


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def predict_array(model, images, batch_size=64):
    return model.predict(images.astype("float32"), batch_size=batch_size, verbose=0)


def compute_metrics(y_true, y_prob, class_names):
    y_pred = y_prob.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    top3 = np.mean([t in np.argsort(pr)[-3:] for t, pr in zip(y_true, y_prob)])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": float(top3),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f1),
        "precision_weighted": float(pw), "recall_weighted": float(rw), "f1_weighted": float(f1w),
        "report": classification_report(y_true, y_pred, target_names=[pretty_name(c) for c in class_names],
                                        digits=4, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(class_names))).tolist(),
    }


def measure_latency(model, img_size, runs=30):
    """Average single-image inference time in milliseconds."""
    x = np.random.randint(0, 255, (1, img_size, img_size, 3)).astype("float32")
    model(x, training=False)
    t = time.perf_counter()
    for _ in range(runs):
        model(x, training=False)
    return (time.perf_counter() - t) / runs * 1000


def model_size_mb(path):
    return os.path.getsize(path) / 1e6


# ----------------------------------------------------------------------------
# Grad-CAM
# ----------------------------------------------------------------------------
def grad_cam(model, image, class_idx=None, layer_name=None):
    """Return a [0,1] heat map (H x W of the conv layer) explaining the prediction."""
    layer_name = layer_name or last_conv_layer_name(model)
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    x = tf.convert_to_tensor(image[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    return cam / (cam.max() + 1e-8), class_idx


def overlay_cam(image, cam, alpha=0.45):
    heat = cv2.resize(cam, (image.shape[1], image.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(image * (1 - alpha) + heat * alpha)


# ----------------------------------------------------------------------------
# Robustness: field-like corruptions applied to the clean test set
# ----------------------------------------------------------------------------
def corrupt(images, kind, level, seed=SEED):
    """Apply a corruption at severity `level` (1..5) to a uint8 batch."""
    rng = np.random.default_rng(seed)
    out = []
    for img in images:
        if kind == "gaussian_blur":
            k = [3, 5, 9, 13, 17][level - 1]
            o = cv2.GaussianBlur(img, (k, k), 0)
        elif kind == "gaussian_noise":
            s = [8, 16, 28, 40, 55][level - 1]
            o = np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)
        elif kind == "low_light":
            f = [0.8, 0.6, 0.45, 0.3, 0.2][level - 1]
            o = np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
        elif kind == "overexposure":
            a = [30, 60, 90, 120, 150][level - 1]
            o = np.clip(img.astype(np.float32) + a, 0, 255).astype(np.uint8)
        elif kind == "jpeg":
            q = [50, 30, 15, 8, 4][level - 1]
            _, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
            o = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        elif kind == "occlusion":
            frac = [0.15, 0.25, 0.35, 0.45, 0.55][level - 1]
            o = img.copy()
            h, w = img.shape[:2]
            ch, cw = int(h * frac), int(w * frac)
            y0, x0 = rng.integers(0, h - ch), rng.integers(0, w - cw)
            o[y0:y0 + ch, x0:x0 + cw] = 0
        else:
            raise ValueError(kind)
        out.append(o)
    return np.stack(out)


CORRUPTIONS = ["gaussian_blur", "gaussian_noise", "low_light", "overexposure", "jpeg", "occlusion"]


def robustness_eval(model, images, labels, kinds=CORRUPTIONS, levels=(1, 2, 3, 4, 5)):
    """Accuracy for each corruption type and severity. Level 0 = clean."""
    clean = float((predict_array(model, images).argmax(1) == labels).mean())
    res = {"clean": clean}
    for kind in kinds:
        res[kind] = [clean] + [float((predict_array(model, corrupt(images, kind, lv)).argmax(1) == labels).mean())
                               for lv in levels]
    return res


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
