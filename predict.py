import os
import sys
import torch
import librosa
import numpy as np
import pandas as pd

from main import AudioCNN

# Configuration des chemins
MODEL_PATH = os.path.join("models", "best_audio_cnn.pth")
CSV_PATH = os.path.join("data", "raw", "ESC-50-master", "meta", "esc50.csv")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paramètres audio identiques au preprocessing
SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
TARGET_LENGTH = 216  # Nombre de frames attendu par le CNN

def get_class_names():
    """Récupère la correspondance entre les indices (0-49) et les noms de classes."""
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        mapping = df[['target', 'category']].drop_duplicates().set_index('target')['category'].to_dict()
        return mapping
    return None

def preprocess_audio(file_path):
    """Charge un fichier audio externe et extrait le Mel-spectrogramme normalisé."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Le fichier audio '{file_path}' n'a pas été trouvé.")

    # 1. Chargement de l'audio (5 secondes environ pour ESC-50)
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    # 2. Extraction du Mel-spectrogramme
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 3. Normalisation Min-Max (0 à 1)
    min_val = mel_spec_db.min()
    max_val = mel_spec_db.max()
    if max_val - min_val != 0:
        mel_spec_db = (mel_spec_db - min_val) / (max_val - min_val)

    # 4. Ajustement de la longueur temporelle à 216 frames (Padding / Troncature)
    if mel_spec_db.shape[1] < TARGET_LENGTH:
        pad_width = TARGET_LENGTH - mel_spec_db.shape[1]
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
    elif mel_spec_db.shape[1] > TARGET_LENGTH:
        mel_spec_db = mel_spec_db[:, :TARGET_LENGTH]

    # 5. Conversion en Tensor PyTorch (Format: [Batch=1, Channel=1, Height=128, Width=216])
    tensor_input = torch.tensor(mel_spec_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor_input

def predict(audio_path):
    print(f"Analyse du fichier audio : {audio_path}")
    
    # 1. Chargement du modèle
    model = AudioCNN(num_classes=50).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    else:
        print(f"Erreur : Impossible de trouver le modèle sous '{MODEL_PATH}'.")
        return

    # 2. Prétraitement de l'audio
    try:
        input_tensor = preprocess_audio(audio_path).to(device)
    except Exception as e:
        print(f"Erreur lors du traitement de l'audio : {e}")
        return

    # 3. Prédiction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        top_prob, top_class = torch.topk(probabilities, 3)

    # Correspondance des noms de classes
    class_map = get_class_names()

    print("\n--- RÉSULTATS DE LA PRÉDICTION ---")
    for i in range(3):
        cls_id = top_class[i].item()
        prob = top_prob[i].item() * 100
        cls_name = class_map.get(cls_id, f"Classe {cls_id}") if class_map else f"Classe {cls_id}"
        print(f"{i+1}. {cls_name} (ID: {cls_id}) - Confiance : {prob:.2f}%")

if __name__ == "__main__":
    # Si un chemin de fichier est passé en argument de ligne de commande
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        # Par défaut, test sur un fichier de la banque ESC-50
        audio_file = os.path.join("data", "raw", "ESC-50-master", "audio", "1-100032-A-0.wav")

    predict(audio_file)