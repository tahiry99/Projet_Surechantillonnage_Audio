import os
import matplotlib.pyplot as plt

def plot_training_history(history, save_path=None):
    """
    Trace et sauvegarde les courbes de perte (Loss) et de précision (Accuracy).

    Args:
        history (dict): Dictionnaire contenant 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        save_path (str, optional): Chemin où enregistrer l'image générée.
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Graphique 1 : Courbes de Perte (Loss) ---
    ax1.plot(epochs, history['train_loss'], label='Perte Entraînement', color='#1f77b4', linewidth=2)
    ax1.plot(epochs, history['val_loss'], label='Perte Validation', color='#ff7f0e', linewidth=2, linestyle='--')
    ax1.set_title('Évolution de la Perte (Loss)', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Époque', fontsize=12)
    ax1.set_ylabel('Perte', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # --- Graphique 2 : Courbes de Précision (Accuracy) ---
    ax2.plot(epochs, history['train_acc'], label='Précision Entraînement', color='#2ca02c', linewidth=2)
    ax2.plot(epochs, history['val_acc'], label='Précision Validation', color='#d62728', linewidth=2, linestyle='--')
    ax2.set_title('Évolution de la Précision (Accuracy %)', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Époque', fontsize=12)
    ax2.set_ylabel('Précision (%)', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Graphique des courbes d'apprentissage sauvegardé dans : {save_path}")

    plt.show()

if __name__ == "__main__":
    # Exemple de données d'apprentissage pour tester le script indépendamment
    dummy_history = {
        'train_loss': [3.9, 3.5, 2.9, 2.2, 1.6, 1.2, 0.9, 0.7, 0.5, 0.4],
        'val_loss': [3.8, 3.4, 2.8, 2.3, 1.8, 1.5, 1.3, 1.2, 1.1, 1.1],
        'train_acc': [7.0, 15.0, 28.0, 42.0, 58.0, 68.0, 77.0, 84.0, 89.0, 92.0],
        'val_acc': [7.0, 14.0, 26.0, 39.0, 48.0, 55.0, 60.0, 62.0, 63.5, 64.0]
    }
    
    output_image = os.path.join("results", "training_history.png")
    plot_training_history(dummy_history, save_path=output_image)