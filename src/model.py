"""Builds the model: a MobileNetV2 backbone (pre-trained on ImageNet) + a small head.

MobileNetV2 is chosen on purpose: it is small and fast, so it trains comfortably
on a free Kaggle or Colab GPU, and even on a laptop CPU if you are patient.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_model(cfg: dict) -> Model:
    size = cfg["data"]["img_size"]
    inputs = layers.Input(shape=(size, size, 3))

    # MobileNetV2 expects pixel values scaled to the range [-1, 1].
    # We bake that rescaling into the model, so the serving code can just
    # send a normal 0-255 image and not worry about preprocessing.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights="imagenet")
    base.trainable = False               # phase 1: keep the backbone frozen
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(cfg["model"]["dropout"])(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)   # 1 number = P(PNEUMONIA)

    return Model(inputs, outputs, name="pneumonia_mobilenetv2")


def compile_model(model: Model, lr: float) -> None:
    """Set the optimiser, loss, and the metrics we actually care about."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.AUC(name="auc")])
