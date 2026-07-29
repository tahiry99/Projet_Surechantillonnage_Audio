# generate_visualizations.py
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src.dataset import get_dataloaders
from src.models import AudioPANNsModel


def plot_bar_chart():
    """Génère un diagramme en barres comparant Accuracy et Macro F1 pour toutes les méthodes."""
    csv_path = os.path.join("results", "tableau_comparatif_methodes.csv")
    if not os.path.exists(csv_path):
        print(f"⚠️ Fichier CSV introuvable : {csv_path}")
        return

    df = pd.read_csv(csv_path)

    # Convertir 'Accuracy (%)' de string "94.82%" vers float 94.82
    df["Accuracy_float"] = df["Accuracy (%)"].str.rstrip("%").astype(float)
    df["Macro_F1_float"] = df["Macro F1"].astype(float) * 100  # Conversion en % pour échelle commune

    # Configuration de la figure
    x = np.arange(len(df["Expérience"]))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    rects1 = plt.bar(x - width / 2, df["Accuracy_float"], width, label="Accuracy (%)", color="#2b5c8f")
    rects2 = plt.bar(x + width / 2, df["Macro_F1_float"], width, label="Macro F1 (x100)", color="#d95f02")

    plt.ylabel("Score (%)", fontsize=12, fontweight="bold")
    plt.title("Comparaison des performances : Augmentation vs Suréchantillonnage", fontsize=14, fontweight="bold", pad=15)
    plt.xticks(x, df["Expérience"], rotation=15, ha="right", fontsize=10, fontweight="bold")
    plt.ylim(50, 100)
    plt.legend(fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Ajout des valeurs numériques au-dessus des barres
    for rect in rects1:
        height = rect.get_height()
        plt.annotate(
            f"{height:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    for rect in rects2:
        height = rect.get_height()
        plt.annotate(
            f"{height:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    output_chart = os.path.join("results", "comparaison_methodes_barchart.png")
    plt.savefig(output_chart, dpi=300)
    plt.close()
    print(f"✅ Diagramme en barres sauvegardé : {output_chart}")


def plot_confusion_matrix_best():
    """Évalue le meilleur modèle (SpecAugment) et génère sa matrice de confusion."""
    best_model_path = os.path.join("models", "best_resnet18_aug.pth")
    if not os.path.exists(best_model_path):
        print(f"⚠️ Checkpoint introuvable : {best_model_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("⏳ Chargement du jeu de validation pour le meilleur modèle (SpecAugment)...")
    _, val_loader = get_dataloaders(batch_size=32, oversample_method=None)

    # Chargement de l'architecture
    model = AudioPANNsModel(model_name="resnet18", num_classes=50, pretrained=False).to(device)
    state_dict = torch.load(best_model_path, map_location=device)

    # Adaptation dynamique des clés du state_dict
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("resnet."):
            new_key = key.replace("resnet.", "backbone.")
            if new_key == "backbone.fc.1.weight":
                new_key = "backbone.fc.weight"
            elif new_key == "backbone.fc.1.bias":
                new_key = "backbone.fc.bias"
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value

    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(targets.numpy())

    # Calcul de la matrice de confusion
    cm = confusion_matrix(y_true, y_pred)

    # Affichage graphique
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        cbar=True,
        xticklabels=True,
        yticklabels=True,
    )

    plt.title("Matrice de Confusion — ResNet18 + SpecAugment (Meilleur Modèle)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Classes Prédites", fontsize=12, fontweight="bold")
    plt.ylabel("Classes Réelles", fontsize=12, fontweight="bold")
    plt.tight_layout()

    output_cm = os.path.join("results", "matrice_confusion_specaugment.png")
    plt.savefig(output_cm, dpi=300)
    plt.close()
    print(f"✅ Matrice de confusion sauvegardée : {output_cm}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    print("🚀 Génération des visualisations en cours...")
    plot_bar_chart()
    plot_confusion_matrix_best()
    print("\n🎉 Toutes les visualisations ont été générées dans le dossier 'results/'.")