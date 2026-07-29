# train.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.utils.class_weight import compute_class_weight
from src.dataset import get_dataloaders
from src.models import AudioPANNsModel


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    val_loss = running_loss / total
    val_acc = (correct / total) * 100
    return val_loss, val_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Entraînement sur l'appareil : {device}")

    # 1. Chargement des données sans suréchantillonnage
    print("⏳ Chargement des jeux de données (Train/Val)...")
    train_loader, val_loader = get_dataloaders(batch_size=32, oversample_method=None)

    # 2. Récupération des étiquettes pour calculer les poids de classe
    train_targets = [target for _, target in train_loader.dataset]
    classes_uniques = np.unique(train_targets)

    # Calcul des poids inversement proportionnels aux fréquences des classes
    class_weights = compute_class_weight(
        class_weight="balanced", classes=classes_uniques, y=train_targets
    )
    weights_tensor = torch.FloatTensor(class_weights).to(device)
    print("✅ Poids des classes calculés pour la Weighted Cross-Entropy.")

    # 3. Initialisation du modèle et de la perte pondérée
    model = AudioPANNsModel(model_name="resnet18", num_classes=50, pretrained=True).to(device)
    
    # --- WEIGHTED CROSS-ENTROPY LOSS ---
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 4. Boucle d'entraînement
    epochs = 15
    best_val_acc = 0.0
    os.makedirs("models", exist_ok=True)
    save_path = os.path.join("models", "best_resnet18_weighted_loss.pth")

    print("\n🏋️ Début de l'entraînement avec Weighted Cross-Entropy Loss...")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(
            f"Époque [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%"
        )

        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  💾 Meilleur modèle sauvegardé ({val_acc:.2f}%) dans : {save_path}")

    print(f"\n🎉 Entraînement terminé ! Meilleure Accuracy Val : {best_val_acc:.2f}%")


if __name__ == "__main__":
    main()