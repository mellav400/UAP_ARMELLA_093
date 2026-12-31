import json, random
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
SEED, SIZE, BATCH = 42, 160, 32
tf.keras.utils.set_random_seed(SEED)
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
OUT = Path("models"); OUT.mkdir(exist_ok=True)

base_dir = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("data")
root = next(p for p in base_dir.rglob("COVID") if (p / "images").is_dir()).parent
paths, labels = [], []
for i, c in enumerate(CLASSES):
    files = sorted((root / c / "images").glob("*.png"))
    files = random.Random(SEED).sample(files, min(2000, len(files)))  
    paths += [str(f) for f in files]; labels += [i] * len(files)
print("Total:", len(paths))
pd.Series(labels).map(dict(enumerate(CLASSES))).value_counts().plot.bar(title="Distribusi kelas")
plt.tight_layout(); plt.savefig(OUT / "distribusi.png"); plt.show()


x_tr, x_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=0.3, stratify=labels, random_state=SEED)
x_val, x_te, y_val, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

def load(path, y):
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (SIZE, SIZE)), y

def make_ds(x, y, train=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(x_tr, y_tr, True), make_ds(x_val, y_val), make_ds(x_te, y_te)
weights = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=y_tr)))

augment = models.Sequential([layers.RandomRotation(0.03), layers.RandomZoom(0.1),
                             layers.RandomContrast(0.1)], name="augment")

def build_cnn():
    inp = layers.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 255)(augment(inp))
    for f in (32, 64, 128, 256):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return models.Model(inp, layers.Dense(4, activation="softmax")(x), name="cnn")

def build_mobilenet():
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                             input_shape=(SIZE, SIZE, 3))
    base.trainable = False
    inp = layers.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(augment(inp))
    x = base(x, training=False)  
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop")(x)
    out = layers.Dense(4, activation="softmax", name="head")(x)
    return models.Model(inp, out, name="mobilenetv2"), base

def fit(model, lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [callbacks.EarlyStopping(patience=4, restore_best_weights=True),
          callbacks.ReduceLROnPlateau(patience=2, factor=0.3)]
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     class_weight=weights, callbacks=cb).history

cnn = build_cnn()
h_cnn = fit(cnn, 1e-3, 10)
cnn.save(OUT / "cnn.keras")

mob, base = build_mobilenet()
h1 = fit(mob, 1e-3, 4)               
base.trainable = True                
for layer in base.layers[:-40]:
    layer.trainable = False
h2 = fit(mob, 1e-5, 4)
h_mob = {k: h1[k] + h2[k] for k in h1}
mob.save(OUT / "mobilenetv2.keras")

for name, h in [("cnn", h_cnn), ("mobilenetv2", h_mob)]:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    for a, m in zip(ax, ["loss", "accuracy"]):
        a.plot(h[m], label="train"); a.plot(h["val_" + m], label="val")
        a.set_title(f"{name} {m}"); a.legend()
    plt.tight_layout(); plt.savefig(OUT / f"kurva_{name}.png"); plt.show()

probs = {"CNN": cnn.predict(test_ds), "MobileNetV2": mob.predict(test_ds)}
probs["Ensemble"] = (probs["CNN"] + probs["MobileNetV2"]) / 2
rows = []
for name, p in probs.items():
    pred = p.argmax(1)
    rows.append({"Model": name, "Accuracy": accuracy_score(y_te, pred),
                 "Macro F1": f1_score(y_te, pred, average="macro")})
    print(name); print(classification_report(y_te, pred, target_names=CLASSES, digits=4))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=CLASSES, xticks_rotation=45)
    plt.title(name); plt.tight_layout(); plt.savefig(OUT / f"cm_{name}.png"); plt.show()
result = pd.DataFrame(rows); result.to_csv(OUT / "metrics.csv", index=False)
print("TensorFlow", tf.__version__); result
