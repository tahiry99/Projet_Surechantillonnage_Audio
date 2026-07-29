import os
import zipfile
import urllib.request
from tqdm import tqdm

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
OUTPUT_DIR = os.path.join("data", "raw")

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_and_extract_esc50():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    zip_path = os.path.join(OUTPUT_DIR, "esc50.zip")
    
    if not os.path.exists(zip_path):
        print("Téléchargement du dataset ESC-50...")
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="ESC-50.zip") as t:
            urllib.request.urlretrieve(ESC50_URL, zip_path, reporthook=t.update_to)
        print("Téléchargement terminé !")
    else:
        print("L'archive ZIP existe déjà.")

    print("Extraction des fichiers audio...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(OUTPUT_DIR)
    print(f"Extraction terminée dans : {OUTPUT_DIR}")

if __name__ == "__main__":
    download_and_extract_esc50()