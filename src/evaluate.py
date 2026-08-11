"""Evaluates the saved model on the test set and writes metrics + a confusion matrix."""
import json
import numpy as np
import tensorflow as tf

from src.config import load_config
from src.data import make_datasets


def evaluate(cfg=None):
    cfg = cfg or load_config()
    _, _, test_ds, class_names = make_datasets(cfg)
    model = tf.keras.models.load_model(cfg["paths"]["model_out"])

    # Collect the true labels and the model's predicted probabilities.
    y_true, y_prob = [], []
    for images, labels in test_ds:
        y_true.extend(labels.numpy().ravel().tolist())
        y_prob.extend(model.predict(images, verbose=0).ravel().tolist())
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, confusion_matrix)
    metrics = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall":    round(float(recall_score(y_true, y_pred)), 4),
        "f1":        round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_prob)), 4),
    }
    with open(cfg["paths"]["metrics_out"], "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics:", metrics)

    # Save a simple confusion-matrix image you can put in your README.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(cfg["paths"]["confusion_out"])
    print("Saved confusion matrix to", cfg["paths"]["confusion_out"])
    return metrics


if __name__ == "__main__":
    evaluate()
