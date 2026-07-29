# compare_models.py
import os
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from src.dataset import get_dataloaders
from src.models import AudioPANNsModel


def evaluate_checkpoint(model_path, val_loader, model_name="resnet18", num_classes=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialisation de l'architecture AudioPANNsModel
    model = AudioPANNsModel(model_name=model_name, num_classes=num_classes, pretrained=False).to(device)

    if not os.path.exists(model_path):
        print(f"⚠️ Fichier introuvable : {model_path}")
        return None

    # Chargement des poids
    state_dict = torch.load(model_path, map_location=device)

    # Correction du préfixe des clés si le checkpoint utilise 'resnet.' au lieu de 'backbone.'
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("resnet."):
            new_key = key.replace("resnet.", "backbone.")
            # Adaptation spécifique pour la couche fully connected finale
            if new_key == "backbone.fc.1.weight":
                new_key = "backbone.fc.weight"
            elif new_key == "backbone.fc.1.bias":
                new_key = "backbone.fc.bias"
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value

    # Chargements des poids adaptés (strict=False pour ignorer les tampons secondaires)
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    y_true, y_pred = [], []

    # Évaluation sans calcul de gradients
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(targets.numpy())

    # Calcul des métriques globales
    acc = accuracy_score(y_true, y_pred) * 100
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    return acc, macro_f1, weighted_f1


def main():
    print("⏳ Chargement du jeu de validation (données réelles non suréchantillonnées)...")
    _, val_loader = get_dataloaders(batch_size=32, oversample_method=None)

    # Noms exacts de vos fichiers de modèle trouvés dans models/
    experiments = {
        "ResNet18 (Baseline / No Aug)": "models/best_resnet18_noaug.pth",
        "ResNet18 + SpecAugment": "models/best_resnet18_aug.pth",
        "ResNet18 + Weighted Loss": "models/best_resnet18_weighted_loss.pth", # <-- NOUVELLE LIGNE
        "ResNet18 + Borderline-SMOTE": "models/best_resnet18_borderline_aug.pth",
        "ResNet18 + ADASYN": "models/best_resnet18_adasyn_aug.pth",
        "ResNet18 + SMOTE-Tomek": "models/best_resnet18_smotetomek_aug.pth",
    }

    results = []

    print("\n🔍 Évaluation comparative des checkpoints en cours...")
    for exp_name, model_path in experiments.items():
        res = evaluate_checkpoint(model_path, val_loader, model_name="resnet18")
        if res:
            acc, macro_f1, weighted_f1 = res
            results.append(
                {
                    "Expérience": exp_name,
                    "Accuracy (%)": f"{acc:.2f}%",
                    "Macro F1": f"{macro_f1:.4f}",
                    "Weighted F1": f"{weighted_f1:.4f}",
                }
            )

    if not results:
        print("❌ Aucun modèle n'a pu être évalué.")
        return

    # Structuration du tableau sous forme de DataFrame
    df = pd.DataFrame(results)

    print("\n==========================================================")
    print("           TABLEAU COMPARATIF FINAL DES MÉTHODES          ")
    print("==========================================================")
    print(df.to_string(index=False))
    print("==========================================================")

    # Sauvegarde du fichier CSV dans le dossier results/
    os.makedirs("results", exist_ok=True)
    csv_path = os.path.join("results", "tableau_comparatif_methodes.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Tableau comparatif exporté avec succès dans : {csv_path}")


if __name__ == "__main__":
    main()