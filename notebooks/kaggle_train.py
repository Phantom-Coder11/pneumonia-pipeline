# ============================================================
# Pneumonia X-Ray - Train on Kaggle (FREE GPU)
# ------------------------------------------------------------
# HOW TO USE (about 15-20 minutes, costs nothing):
#   1. Go to https://www.kaggle.com/code  ->  "New Notebook".
#   2. Right panel  ->  "Add Input"  ->  search
#      "Chest X-Ray Images (Pneumonia)" by Paul Mooney  ->  Add.
#   3. Right panel  ->  "Settings"  ->  Accelerator  ->  "GPU T4 x2" (free).
#   4. Paste this WHOLE file into one cell, then press "Run All".
#   5. When it finishes, open the "Output" tab on the right and
#      download  model.keras  - that one file is your trained model.
# ============================================================
import os
import tensorflow as tf
from tensorflow.keras import layers, Model

DATA = "/kaggle/input/chest-xray-pneumonia/chest_xray"
IMG = 224
BATCH = 32
SEED = 42

# ---- 1. load the images ----
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/train", validation_split=0.2, subset="training", seed=SEED,
    image_size=(IMG, IMG), batch_size=BATCH, label_mode="binary")
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/train", validation_split=0.2, subset="validation", seed=SEED,
    image_size=(IMG, IMG), batch_size=BATCH, label_mode="binary")
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/test", image_size=(IMG, IMG), batch_size=BATCH,
    label_mode="binary", shuffle=False)

class_names = train_ds.class_names
print("Classes:", class_names)

# ---- 2. class weights (there are more PNEUMONIA images than NORMAL) ----
counts = [len(os.listdir(f"{DATA}/train/{c}")) for c in class_names]
total = sum(counts)
class_weight = {i: total / (2 * counts[i]) for i in range(2)}
print("Class weights:", class_weight)

# ---- 3. speed-ups + augmentation ----
AUTO = tf.data.AUTOTUNE
aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y), AUTO).prefetch(AUTO)
val_ds = val_ds.prefetch(AUTO)
test_ds = test_ds.prefetch(AUTO)

# ---- 4. build the model (MobileNetV2 + small head) ----
inp = layers.Input((IMG, IMG, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inp)        # MobileNetV2 wants [-1, 1]
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = Model(inp, out)


def compile_it(lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy",
                  metrics=["accuracy",
                           tf.keras.metrics.Recall(name="recall"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.AUC(name="auc")])


early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_auc", mode="max", patience=3, restore_best_weights=True)

# ---- 5. phase 1: train the head ----
compile_it(1e-3)
model.fit(train_ds, validation_data=val_ds, epochs=6,
          class_weight=class_weight, callbacks=[early_stop])

# ---- 6. phase 2: fine-tune the top of the backbone ----
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
compile_it(2e-5)
model.fit(train_ds, validation_data=val_ds, epochs=4,
          class_weight=class_weight, callbacks=[early_stop])

# ---- 7. test + save ----
results = model.evaluate(test_ds)
print("TEST:", dict(zip(model.metrics_names, results)))
model.save("/kaggle/working/model.keras")
print("Saved to /kaggle/working/model.keras - download it from the Output tab.")
