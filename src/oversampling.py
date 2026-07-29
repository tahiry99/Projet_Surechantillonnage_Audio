# src/oversampling.py
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek

def balance_dataset(X, y, method=None, k_neighbors=3):
    """
    Applique la méthode de suréchantillonnage spécifiée sur les données.
    Si method est None ou 'none', renvoie les données inchangées.
    """
    # Gestion des cas où aucun oversampling n'est demandé
    if method is None or str(method).lower() == 'none':
        return X, y

    method_str = str(method).lower()

    if method_str == 'smote':
        sampler = SMOTE(k_neighbors=k_neighbors, random_state=42)
    elif method_str == 'adasyn':
        sampler = ADASYN(n_neighbors=k_neighbors, random_state=42)
    elif method_str == 'borderline':
        sampler = BorderlineSMOTE(k_neighbors=k_neighbors, random_state=42)
    elif method_str == 'smotetomek':
        sampler = SMOTETomek(smote=SMOTE(k_neighbors=k_neighbors), random_state=42)
    else:
        raise ValueError(f"Méthode {method} inconnue.")

    # Aplatir les entrées si elles sont en 2D/3D pour imblearn
    original_shape = X.shape
    if len(original_shape) > 2:
        X_flat = X.reshape(original_shape[0], -1)
    else:
        X_flat = X

    X_res, y_res = sampler.fit_resample(X_flat, y)

    # Redimensionner vers la forme d'origine si nécessaire
    if len(original_shape) > 2:
        new_shape = (X_res.shape[0],) + original_shape[1:]
        X_res = X_res.reshape(new_shape)

    return X_res, y_res