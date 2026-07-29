import os
import sys

# Ajout automatique de la racine du projet au chemin Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from src.dataset import get_dataloaders
from main import AudioCNN

PROCESSED_DIR = os.path.join("data", "processed")
MODEL_PATH = os.path.join("models", "best_audio_cnn.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_model():
    print("Chargement des données de validation et du modèle...")
    _, val_loader = get_dataloaders(batch_size=32)
    
    model = AudioCNN(num_classes=50).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Poids du meilleur modèle chargés avec succès.")
    else:
        print("Erreur : Aucun modèle sauvegardé trouvé dans models/.")
        return

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 1. Rapport de classification ciblé sur les classes minoritaires (0 et 1)
    print("\n--- RAPPORT DE CLASSIFICATION (CLASSES 0 ET 1) ---")
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    
    for cls in [0, 1]:
        cls_str = str(cls)
        if cls_str in report:
            p = report[cls_str]['precision']
            r = report[cls_str]['recall']
            f1 = report[cls_str]['f1-score']
            print(f"Classe {cls} -> Précision: {p:.2f} | Rappel: {r:.2f} | F1-Score: {f1:.2f}")

    # 2. Génération de la Matrice de Confusion
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar()
    plt.title("Matrice de Confusion (50 Classes ESC-50)")
    plt.xlabel("Classe Prédite")
    plt.ylabel("Classe Réelle")
    plt.tight_layout()
    
    os.makedirs("results", exist_ok=True)
    plot_path = os.path.join("results", "confusion_matrix.png")
    plt.savefig(plot_path)
    print(f"\nMatrice de confusion enregistrée dans : {plot_path}")

if __name__ == "__main__":
    evaluate_model()