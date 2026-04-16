import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ── 1. CONFIGURATION ─────────────────────────────────────────
DATA_DIR    = "data/plantvillage dataset/color"
IMG_SIZE    = (128, 128)
BATCH_SIZE  = 32
EPOCHS      = 10

# ── 2. CHARGEMENT AUTOMATIQUE DES IMAGES ─────────────────────
# Keras lit les sous-dossiers comme des classes automatiquement
print("Chargement du dataset...")

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Noms des classes
class_names = train_ds.class_names
print(f"\n{len(class_names)} classes détectées :")
print(class_names)

# ── 3. OPTIMISATION DU PIPELINE ──────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ── 4. NORMALISATION + DATA AUGMENTATION ─────────────────────
# Data augmentation = créer des variantes des images pour éviter l'overfitting
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# ── 5. MODELE CNN ─────────────────────────────────────────────
num_classes = len(class_names)

model = keras.Sequential([
    # Normalisation des pixels (0-255 → 0-1)
    layers.Rescaling(1./255, input_shape=(128, 128, 3)),

    # Augmentation (seulement pendant l'entraînement)
    data_augmentation,

    # BLOC 1
    layers.Conv2D(32, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # BLOC 2
    layers.Conv2D(64, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # BLOC 3
    layers.Conv2D(128, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # BLOC 4
    layers.Conv2D(128, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # CLASSIFICATION
    layers.Flatten(),
    layers.Dropout(0.4),       # évite l'overfitting
    layers.Dense(256, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.summary()

# ── 6. COMPILATION ────────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ── 7. ENTRAINEMENT ───────────────────────────────────────────
print("\nEntrainement sur PlantVillage...")
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    verbose=1
)

# ── 8. EVALUATION ─────────────────────────────────────────────
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"\nPrécision finale : {acc:.2%}")

# ── 9. SAUVEGARDER LE MODELE ──────────────────────────────────
model.save("data/plant_disease_model.keras")
print("Modèle sauvegardé dans data/plant_disease_model.keras")

# ── 10. COURBES ───────────────────────────────────────────────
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
plt.savefig("data/courbes_plantvillage.png")
plt.show()