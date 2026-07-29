import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import random
from torchvision.models import resnet18, ResNet18_Weights

from src.dataset import get_dataloaders
from src.plot_history import plot_training_history

# Détection du matériel
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Module d'Augmentation SpecAugment ---
class SpecAugment(nn.Module):
    def __init__(self, freq_mask_param=15, time_mask_param=35, noise_factor=0.005):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.noise_factor = noise_factor

    def forward(self, spec):
        if not self.training:
            return spec

        # Ajout du bruit blanc
        spec = spec + torch.randn_like(spec) * self.noise_factor

        # Frequency & Time masking
        B, C, F, T = spec.shape
        for i in range(B):
            if random.random() > 0.5:
                f = random.randint(0, self.freq_mask_param)
                f0 = random.randint(0, max(0, F - f))
                spec[i, :, f0:f0 + f, :] = 0.0
            if random.random() > 0.5:
                t = random.randint(0, self.time_mask_param)
                t0 = random.randint(0, max(0, T - t))
                spec[i, :, :, t0:t0 + t] = 0.0
        return spec


# --- 2. Architecture CNN Personnalisée ---
class AudioCNN(nn.Module):
    def __init__(self, num_classes=50):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# --- 3. Architecture ResNet-18 Adaptée ---
class AudioResNet18(nn.Module):
    def __init__(self, num_classes=50, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = resnet18(weights=weights)
        
        # Adaptation pour 1 canal d'entrée (Mel-spectrogramme)
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remplacement de la couche finale
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)


# --- 4. Fonction Principale d'Entraînement ---
def run_experiment(model_type="resnet18", oversample_method="smote", k_neighbors=3, use_augment=False, epochs=20, batch_size=32, lr=0.001):
    print(f"\n==================================================")
    print(f" Modèle : {model_type.upper()} | Méthode : {oversample_method.upper()} (k={k_neighbors})")
    print(f" SpecAugment : {use_augment} | Matériel : {device}")
    print(f"==================================================")

    # Chargement des données avec l'argument oversample_method si supporté
    train_loader, val_loader = get_dataloaders(
        batch_size=batch_size, 
        oversample_method=oversample_method, 
        k_neighbors=k_neighbors
    )

    # Choix du modèle
    if model_type.lower() == "resnet18":
        model = AudioResNet18(num_classes=50, pretrained=True).to(device)
    else:
        model = AudioCNN(num_classes=50).to(device)

    augmentor = SpecAugment().to(device) if use_augment else None
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            if augmentor:
                images = augmentor(images)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_acc = (correct_train / total_train) * 100
        train_loss = running_loss / total_train

        # Validation
        model.eval()
        val_running_loss, correct_val, total_val = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = (correct_val / total_val) * 100
        val_loss = val_running_loss / total_val

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"Époque [{epoch+1:02d}/{epochs:02d}] - Loss Train: {train_loss:.4f} | Acc Train: {train_acc:.2f}% | Loss Val: {val_loss:.4f} | Acc Val: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs("models", exist_ok=True)
            model_name = f"best_{model_type}_{oversample_method}_{'aug' if use_augment else 'noaug'}.pth"
            torch.save(model.state_dict(), os.path.join("models", model_name))

    print(f"\nTerminé ! Meilleure précision validation : {best_val_acc:.2f}%")
    
    # Graphique
    os.makedirs("results", exist_ok=True)
    chart_name = f"history_{model_type}_{oversample_method}_{'aug' if use_augment else 'noaug'}.png"
    plot_training_history(history, save_path=os.path.join("results", chart_name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Audio SMOTE & Transfer Learning")
    parser.add_argument("--model", type=str, default="resnet18", choices=["cnn", "resnet18"], help="Modèle à utiliser")
    parser.add_argument("--oversample_method", type=str, default="smote", 
                        choices=["smote", "borderline", "adasyn", "smotetomek", "smoteenn"], 
                        help="Méthode de gestion du déséquilibre")
    parser.add_argument("--k_neighbors", type=int, default=3, help="Nombre de voisins pour le suréchantillonnage")
    parser.add_argument("--augment", action="store_true", help="Activer SpecAugment")
    parser.add_argument("--epochs", type=int, default=20, help="Nombre d'époques")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille des lots")
    
    args = parser.parse_args()
    run_experiment(
        model_type=args.model, 
        oversample_method=args.oversample_method,
        k_neighbors=args.k_neighbors,
        use_augment=args.augment, 
        epochs=args.epochs, 
        batch_size=args.batch_size
    )