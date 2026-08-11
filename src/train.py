"""Trains the model in two phases and saves it. MLflow logging is optional:
if MLflow is not installed, the code simply skips it and still works.
"""
import tensorflow as tf

from src.config import load_config, ensure_dirs
from src.data import make_datasets, class_weights_from_dir
from src.model import build_model, compile_model


def _find_base(model):
    """Find the MobileNetV2 backbone inside our model so we can fine-tune it."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    return None


def train(cfg=None):
    cfg = cfg or load_config()
    ensure_dirs(cfg)

    train_ds, val_ds, test_ds, class_names = make_datasets(cfg)
    cw = class_weights_from_dir(f"{cfg['data']['data_dir']}/train", class_names)
    print("Classes:", class_names, "| class weights:", cw)

    model = build_model(cfg)

    # ---- optional experiment tracking ----
    try:
        import mlflow
        mlflow.set_experiment("pneumonia-xray")
        mlflow.start_run()
        mlflow.log_params({"backbone": "MobileNetV2",
                           "lr_head": cfg["train"]["lr_head"],
                           "epochs_head": cfg["train"]["epochs_head"]})
    except Exception:
        mlflow = None

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=3, restore_best_weights=True)

    # ---- phase 1: train the new head only ----
    compile_model(model, cfg["train"]["lr_head"])
    model.fit(train_ds, validation_data=val_ds,
              epochs=cfg["train"]["epochs_head"],
              class_weight=cw, callbacks=[early_stop])

    # ---- phase 2: unfreeze the top of the backbone and fine-tune slowly ----
    base = _find_base(model)
    if base is not None:
        base.trainable = True
        for layer in base.layers[:-30]:      # keep most layers frozen
            layer.trainable = False
    compile_model(model, cfg["train"]["lr_finetune"])
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=cfg["train"]["epochs_finetune"],
                        class_weight=cw, callbacks=[early_stop])

    model.save(cfg["paths"]["model_out"])
    print("Saved model to", cfg["paths"]["model_out"])

    if mlflow is not None:
        mlflow.log_metric("val_auc", float(history.history["val_auc"][-1]))
        mlflow.log_metric("val_recall", float(history.history["val_recall"][-1]))
        mlflow.end_run()
    return model


if __name__ == "__main__":
    train()
