import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ── 1. CONFIGURATION ─────────────────────────────────────────
DATA_DIR   = "data/plantvillage dataset/color"
IMG_SIZE   = (96 , 96)   # MobileNetV2 attend 224x224
BATCH_SIZE = 16
EPOCHS_A   = 5            # Feature extraction
EPOCHS_B   = 5            # Fine tuning

# ── 2. CHARGEMENT ────────────────────────────────────────────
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

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"{num_classes} classes détectées")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ── 3. MODELE DE BASE (MobileNetV2) ──────────────────────────
print("\nTéléchargement de MobileNetV2...")
base_model = keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,       # on retire la tête de classification
    weights="imagenet"       # poids pré-entraînés sur ImageNet
)

# ETAPE A : on gèle tous les poids du modèle de base
base_model.trainable = False
print(f"Couches totales : {len(base_model.layers)}")
print(f"Couches entraînables : {len([l for l in base_model.layers if l.trainable])}")

# ── 4. CONSTRUCTION DU MODELE COMPLET ────────────────────────
inputs = keras.Input(shape=(96, 96, 3))

# Normalisation pour MobileNetV2 (-1 à 1)
x = keras.applications.mobilenet_v2.preprocess_input(inputs)

# Modèle de base (gelé)
x = base_model(x, training=False)

# Notre tête de classification
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

# ── 5. ETAPE A : FEATURE EXTRACTION ──────────────────────────
print("\n=== ETAPE A : Feature Extraction ===")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_a = model.fit(
    train_ds,
    epochs=EPOCHS_A,
    validation_data=val_ds,
    verbose=1
)

loss_a, acc_a = model.evaluate(val_ds, verbose=0)
print(f"\nPrécision après Feature Extraction : {acc_a:.2%}")

# ── 6. ETAPE B : FINE TUNING ──────────────────────────────────
print("\n=== ETAPE B : Fine Tuning ===")

# On dégèle les 30 dernières couches
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

print(f"Couches entraînables après fine tuning : {len([l for l in base_model.layers if l.trainable])}")

# Learning rate plus petit pour ne pas détruire les poids appris
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_b = model.fit(
    train_ds,
    epochs=EPOCHS_B,
    validation_data=val_ds,
    verbose=1
)

loss_b, acc_b = model.evaluate(val_ds, verbose=0)
print(f"\nPrécision après Fine Tuning : {acc_b:.2%}")

# ── 7. SAUVEGARDER ───────────────────────────────────────────
model.save("data/mobilenetv2_plantdisease.keras")
print("Modèle sauvegardé !")

# ── 8. COURBES COMBINÉES ──────────────────────────────────────
acc_combined  = history_a.history["accuracy"]     + history_b.history["accuracy"]
val_combined  = history_a.history["val_accuracy"] + history_b.history["val_accuracy"]
loss_combined = history_a.history["loss"]         + history_b.history["loss"]
valloss_combined = history_a.history["val_loss"]  + history_b.history["val_loss"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(acc_combined,  label="Train")
ax1.plot(val_combined,  label="Validation")
ax1.axvline(x=EPOCHS_A, color="red", linestyle="--", label="Fine Tuning →")
ax1.set_title("Précision — Transfer Learning")
ax1.legend()

ax2.plot(loss_combined,     label="Train")
ax2.plot(valloss_combined,  label="Validation")
ax2.axvline(x=EPOCHS_A, color="red", linestyle="--", label="Fine Tuning →")
ax2.set_title("Loss — Transfer Learning")
ax2.legend()

plt.tight_layout()
plt.savefig("data/courbes_transferlearning.png")
plt.show() 