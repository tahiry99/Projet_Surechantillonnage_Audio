import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from src.oversampling import balance_dataset

def get_dataloaders(batch_size=32, oversample_method='smote', k_neighbors=3, test_size=0.2, random_state=42):
    """
    Charge les données déséquilibrées depuis data/processed, sépare en train/val,
    applique le suréchantillonnage sur le train set, et retourne les DataLoaders PyTorch.
    """
    data_dir = os.path.join("data", "processed")
    
    # 1. Chargement des données déséquilibrées
    X_path = os.path.join(data_dir, "X_imbalanced.npy")
    y_path = os.path.join(data_dir, "y_imbalanced.npy")
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"Impossible de trouver {X_path} ou {y_path}.")
        
    X = np.load(X_path)
    y = np.load(y_path)

    # 2. Séparation Stratifiée Train / Validation (pour conserver le déséquilibre dans la val)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 3. Suréchantillonnage dynamique uniquement sur les données d'entraînement
    X_train_res, y_train_res = balance_dataset(
        X_train, 
        y_train, 
        method=oversample_method, 
        k_neighbors=k_neighbors
    )

    # 4. Conversion en Tensors PyTorch [Batch, Channel, Freq, Time]
    X_train_tensor = torch.tensor(X_train_res, dtype=torch.float32)
    if X_train_tensor.ndim == 3:
        X_train_tensor = X_train_tensor.unsqueeze(1)
    y_train_tensor = torch.tensor(y_train_res, dtype=torch.long)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    if X_val_tensor.ndim == 3:
        X_val_tensor = X_val_tensor.unsqueeze(1)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    # 5. Création des DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader