"""Predict on a single image. Used by the web apps and for quick checks.

Note: tensorflow is imported INSIDE load_model on purpose, so that the small
predict_image() helper (and the smoke tests) do not need TensorFlow at all.
"""
import numpy as np
from PIL import Image


def load_model(path: str = "artifacts/model.keras"):
    import tensorflow as tf
    return tf.keras.models.load_model(path)


def predict_image(model, pil_image, img_size: int = 224):
    """Take a PIL image and a loaded model, return (label, confidence)."""
    img = pil_image.convert("RGB").resize((img_size, img_size))
    arr = np.expand_dims(np.array(img), axis=0).astype("float32")  # 0-255; model rescales
    prob = float(model.predict(arr, verbose=0)[0][0])              # P(PNEUMONIA)
    label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
    confidence = prob if label == "PNEUMONIA" else 1 - prob
    return label, round(confidence, 4)


if __name__ == "__main__":
    import sys
    m = load_model()
    lbl, conf = predict_image(m, Image.open(sys.argv[1]))
    print(f"{lbl} ({conf:.0%} confident)")
