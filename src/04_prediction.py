import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ── 1. CHARGER LE MODELE ─────────────────────────────────────
print("Chargement du modèle...")
model = keras.models.load_model("data/mobilenetv2_plantdisease.keras")

# ── 2. CHARGER LES NOMS DES CLASSES ──────────────────────────
DATA_DIR = "data/plantvillage dataset/color"
class_names = sorted(os.listdir(DATA_DIR))
print(f"{len(class_names)} classes chargées")

# ── 3. FONCTION DE PREDICTION ─────────────────────────────────
def predict_image(image_path):
    # Charger et préparer l'image
    img = keras.utils.load_img(image_path, target_size=(96, 96))
    img_array = keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # (1, 96, 96, 3)

    # Prédiction
    predictions = model.predict(img_array, verbose=0)
    confidence  = np.max(predictions) * 100
    class_index = np.argmax(predictions)
    class_name  = class_names[class_index]

    # Formater le résultat
    parts  = class_name.split("___")
    plant  = parts[0].replace("_", " ")
    status = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

    return plant, status, confidence

# ── 4. TESTER SUR UNE IMAGE ALEATOIRE DU DATASET ─────────────
print("\n--- Test sur images aléatoires du dataset ---\n")

import random
all_images = list(Path(DATA_DIR).rglob("*.jpg"))
test_images = random.sample(all_images, 6)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for i, img_path in enumerate(test_images):
    plant, status, confidence = predict_image(img_path)

    # Vrai label depuis le dossier
    true_label = img_path.parent.name.split("___")
    true_plant  = true_label[0].replace("_", " ")
    true_status = true_label[1].replace("_", " ") if len(true_label) > 1 else ""

    # Affichage
    img = keras.utils.load_img(img_path, target_size=(96, 96))
    axes[i].imshow(img)

    correct = (plant == true_plant)
    color   = "green" if correct else "red"

    axes[i].set_title(
        f"Prédit : {plant}\n{status} ({confidence:.1f}%)\nVrai : {true_plant} - {true_status}",
        color=color, fontsize=8
    )
    axes[i].axis("off")

plt.suptitle("Prédictions du modèle PlantVillage", fontsize=14)
plt.tight_layout()
plt.savefig("data/predictions.png")
plt.show()
print("Résultats sauvegardés dans data/predictions.png")

# ── 5. TESTER SUR TA PROPRE IMAGE ────────────────────────────
print("\n--- Teste ta propre image ---")
print("Place une image de feuille dans le dossier 'data/'")
print("Puis entre le nom du fichier (ex: feuille.jpg) :")

user_input = input("Nom du fichier (ou ENTER pour passer) : ").strip()

if user_input:
    img_path = f"data/{user_input}"
    if os.path.exists(img_path):
        plant, status, confidence = predict_image(img_path)
        print(f"\n🌿 Plante  : {plant}")
        print(f"🔬 Statut  : {status}")
        print(f"📊 Confiance : {confidence:.1f}%")
    else:
        print(f"Fichier '{img_path}' introuvable.")
else:
    print("Pas de fichier fourni, test terminé.")