"""Hugging Face Space app (Track A deployment - the easy, free one).

Put these THREE files in your Gradio Space:
    app.py            (this file)
    requirements.txt  (in this same folder)
    model.keras       (the file you downloaded from Kaggle)
Hugging Face builds and hosts it for free and gives you a public link.
"""
import numpy as np
import tensorflow as tf
import gradio as gr

MODEL_PATH = "model.keras"
IMG_SIZE = 224

model = tf.keras.models.load_model(MODEL_PATH)


def classify(image):
    """image is a PIL image from the upload box. Return label scores."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.array(img), axis=0).astype("float32")
    prob = float(model.predict(arr, verbose=0)[0][0])     # probability of PNEUMONIA
    return {"PNEUMONIA": prob, "NORMAL": 1 - prob}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Upload a chest X-ray"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="Pneumonia X-Ray Classifier",
    description=("Upload a chest X-ray image and the model predicts NORMAL or "
                 "PNEUMONIA. Student learning project - not a medical device."),
)

if __name__ == "__main__":
    demo.launch()
