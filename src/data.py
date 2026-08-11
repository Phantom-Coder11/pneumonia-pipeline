"""Turns the folders of images into TensorFlow datasets the model can train on."""
import os
import tensorflow as tf


def _augment():
    """A small set of random changes that make the model more robust (a regulariser)."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
    ], name="augment")


def make_datasets(cfg: dict):
    """Return (train_ds, val_ds, test_ds, class_names).

    The dataset's own val/ folder has only 16 images, so we ignore it and
    build a proper validation split out of the train/ folder instead.
    """
    d = cfg["data"]
    size = (d["img_size"], d["img_size"])

    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{d['data_dir']}/train",
        validation_split=d["val_split"], subset="training", seed=d["seed"],
        image_size=size, batch_size=d["batch_size"], label_mode="binary",
        color_mode="rgb")

    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{d['data_dir']}/train",
        validation_split=d["val_split"], subset="validation", seed=d["seed"],
        image_size=size, batch_size=d["batch_size"], label_mode="binary",
        color_mode="rgb")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{d['data_dir']}/test",
        image_size=size, batch_size=d["batch_size"], label_mode="binary",
        color_mode="rgb", shuffle=False)

    class_names = train_ds.class_names   # usually ['NORMAL', 'PNEUMONIA']

    # Apply augmentation only to training data; prefetch makes everything faster.
    aug = _augment()
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y),
                            num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def class_weights_from_dir(train_dir: str, class_names: list) -> dict:
    """Count images per class and return 'balanced' class weights.

    There are more PNEUMONIA images than NORMAL, so we tell the model to pay
    proportionally more attention to the smaller class.
    """
    counts = [len(os.listdir(os.path.join(train_dir, c))) for c in class_names]
    total = sum(counts)
    n = len(class_names)
    return {i: total / (n * counts[i]) for i in range(n)}
