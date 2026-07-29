import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = os.path.join("data", "raw", "ESC-50-master")
AUDIO_DIR = os.path.join(RAW_DIR, "audio")
CSV_PATH = os.path.join(RAW_DIR, "meta", "esc50.csv")
PROCESSED_DIR = os.path.join("data", "processed")

# Paramètres audio / Mel-spectrogramme
SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

def extract_mel_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalisation Min-Max (0 à 1)
    min_val = mel_spec_db.min()
    max_val = mel_spec_db.max()
    if max_val - min_val != 0:
        mel_spec_db = (mel_spec_db - min_val) / (max_val - min_val)
        
    return mel_spec_db

def create_imbalanced_dataset(df, minority_classes=[0, 1], reduction_factor=0.1, seed=42):
    np.random.seed(seed)
    df_balanced_list = []
    
    for target_cls, group in df.groupby("target"):
        if target_cls in minority_classes:
            n_samples = max(1, int(len(group) * reduction_factor))
            sampled_group = group.sample(n=n_samples, random_state=seed)
            df_balanced_list.append(sampled_group)
        else:
            df_balanced_list.append(group)
            
    return pd.concat(df_balanced_list).reset_index(drop=True)

def process_and_save():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    
    print("Création du déséquilibre de classes...")
    df_imbalanced = create_imbalanced_dataset(df, minority_classes=[0, 1], reduction_factor=0.1)
    
    X = []
    y = []
    
    print("Extraction des Mel-spectrogrammes...")
    for idx, row in tqdm(df_imbalanced.iterrows(), total=len(df_imbalanced)):
        audio_path = os.path.join(AUDIO_DIR, row["filename"])
        mel_spec = extract_mel_spectrogram(audio_path)
        
        X.append(mel_spec)
        y.append(row["target"])
        
    X = np.array(X)
    y = np.array(y)
    
    np.save(os.path.join(PROCESSED_DIR, "X_imbalanced.npy"), X)
    np.save(os.path.join(PROCESSED_DIR, "y_imbalanced.npy"), y)
    
    print(f"Extraction terminée ! Forme de X : {X.shape}, Forme de y : {y.shape}")
    print(f"Données sauvegardées dans : {PROCESSED_DIR}")

if __name__ == "__main__":
    process_and_save()