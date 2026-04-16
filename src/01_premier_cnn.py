import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # supprime les warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np

# ── 1. CHARGEMENT ────────────────────────────────────────────
print("Chargement CIFAR-10...")
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
print(f"Train : {X_train.shape} | Test : {X_test.shape}")

# ── 2. NORMALISATION ─────────────────────────────────────────
X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32")  / 255.0

# ── 3. MODELE CNN ─────────────────────────────────────────────
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation="relu", padding="same"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.summary()

# ── 4. COMPILATION ────────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ── 5. ENTRAINEMENT ───────────────────────────────────────────
print("\nEntrainement...")
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# ── 6. EVALUATION ─────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nPrecision finale : {acc:.2%}")

# ── 7. COURBES ────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["accuracy"],     label="Train")
ax1.plot(history.history["val_accuracy"], label="Validation")
ax1.set_title("Précision")
ax1.legend()

ax2.plot(history.history["loss"],     label="Train")
ax2.plot(history.history["val_loss"], label="Validation")
ax2.set_title("Loss")
ax2.legend()

plt.tight_layout()
plt.savefig("data/courbes.png")
plt.show()
print("Courbes sauvegardées dans data/courbes.png")