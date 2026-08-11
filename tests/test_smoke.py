"""Smoke tests: fast checks that the basic logic works.

These deliberately do NOT need TensorFlow or the dataset, so the GitHub
Actions check stays fast and green. We pass in a tiny fake model.
"""
import numpy as np
from PIL import Image

from src.config import load_config
from src.predict import predict_image


class FakeModel:
    """Stands in for the real model so we can test predict_image quickly."""
    def __init__(self, prob):
        self.prob = prob

    def predict(self, arr, verbose=0):
        return np.array([[self.prob]])


def test_config_loads():
    cfg = load_config()
    assert cfg["data"]["img_size"] == 224
    assert cfg["data"]["batch_size"] == 32


def test_predict_pneumonia():
    img = Image.new("RGB", (60, 60), color=(120, 120, 120))
    label, conf = predict_image(FakeModel(0.92), img)
    assert label == "PNEUMONIA"
    assert conf >= 0.5


def test_predict_normal():
    img = Image.new("RGB", (60, 60))
    label, conf = predict_image(FakeModel(0.08), img)
    assert label == "NORMAL"
    assert conf >= 0.5
