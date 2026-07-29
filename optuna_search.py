import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from src.dataset import get_dataloaders
from src.resnet_model import AudioResNet18

def objective(trial):
    # Hyperparamètres à optimiser
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    dropout = trial.suggest_float("dropout", 0.2, 0.5)

    train_loader, val_loader = get_dataloaders(batch_size=batch_size)
    
    model = AudioResNet18(num_classes=50, pretrained=True)
    model.resnet.fc[0] = nn.Dropout(dropout)
    model = model.to('cuda' if torch.cuda.is_available() else 'cpu')
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Entraînement rapide sur 5 époques pour évaluer la configuration
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # Évaluation sur la validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = correct / total
    return val_acc

if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=15)

    print("Meilleurs hyperparamètres trouvés :")
    print(study.best_params)