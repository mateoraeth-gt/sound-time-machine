"""
Charger les extraits MP3 depuis le bucket ("BUCKET" dans .env).
Dans le bucket, les morceaux sont sous cette forme : mp3/<deezer_id>.mp3

Utilisation :
    from sound_time_machine.load_bucket import load_mp3s_from_bucket

    ids, signals = load_mp3s_from_bucket(size=10)               # 10 premiers morceaux
    ids, signals = load_mp3s_from_bucket(size=10, start=10)     # les 10 suivants
    ids, signals = load_mp3s_from_bucket(ids=["3088649"])       # un morceau précis
"""

import os
import io
import tempfile
import librosa
import numpy as np
from google.cloud import storage

DEFAULT_SAMPLING_RATE = 22050

DEFAULT_SIZE = 10
DEFAULT_START = 0

MP3_FOLDER = "mp3"


# Recupération du bucket
def get_bucket() -> storage.Bucket:
    """On va sur Google Cloud et on récupère le bucket du projet."""
    bucket_name = os.environ.get("BUCKET")
    if not bucket_name:
        raise ValueError("La variable BUCKET est vide : vérifie le fichier .env")

    client = storage.Client()
    return client.bucket(bucket_name)


# Trouver les morceaux dans le bucket
def list_mp3_ids(
    bucket: storage.Bucket,
    size: int = DEFAULT_SIZE,
    start: int = DEFAULT_START,
    on_5s: bool = False,
) -> list[str]:
    """Renvoie 'size' deezer_id présents dans le bucket, à partir de la position 'start'."""
    # match_glob : on ne garde que les fichiers .mp3 du dossier mp3/
    blobs = bucket.list_blobs(match_glob=f"{MP3_FOLDER}/*.mp3", max_results=start + size)

    ids = []
    for blob in blobs:
        deezer_id = blob.name.removeprefix(f"{MP3_FOLDER}/").removesuffix(".mp3")
        ids.append(deezer_id)

    return ids[start:start + size]


# Telecharger et lire un morceau
def load_mp3(
    bucket: storage.Bucket,
    deezer_id: str,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    on_5s: bool = False
) -> np.ndarray:
    """Lit un MP3 du bucket (blob.open), le copie dans un fichier temporaire et renvoie le signal audio."""
    blob = bucket.blob(f"{MP3_FOLDER}/{deezer_id}.mp3")

    # librosa les lit depuis un chemin de fichier, pas depuis objet fichier (Bytes not recognised)
    # on ouvre le blob comme un fichier, copie dans fichier tmp et librosa lit ce fichier
    with blob.open("rb") as mp3_file, tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
        tmp.write(mp3_file.read())   # bucket -> fichier temporaire
        tmp.flush()                  # on force l'écriture sur le disque avant que librosa lise
        signal, _ = librosa.load(tmp.name, sr=sampling_rate)

    # à la sortie du "with" le blob est fermé et le fichier tmp est supprimé
    return signal


# Fonction principale : charger plusieurs morceaux
def load_mp3s_from_bucket(
    *,
    size: int = DEFAULT_SIZE,
    start: int = DEFAULT_START,
    ids: list[str] | None = None,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    on_5s: bool = False
) -> tuple[list[str], list[np.ndarray]]:
    """
    Renvoie deux listes dans le même ordre : les deezer_id et les signaux audio.
    Si "ids" est donné, on charge exactement ces morceaux.
    Sinon, on prend "size" morceaux à partir de la position "start".
    """
    bucket = get_bucket()

    if ids is None:
        ids = list_mp3_ids(bucket, size=size, start=start)

    signals = [load_mp3(bucket, deezer_id, sampling_rate, on_5s=on_5s) for deezer_id in ids]
    return ids, signals

# Fonction principale : Télécharger des blob depuis le bucket

def download_blob(
    bucket_name: str,
    source_blob_name: str,
    destination_file_name: str
):
    """Downloads a blob from the bucket.

    Params:
    - bucket_name: str, name of the GCS bucket
    - source_blob_name: str, name of the blob in the bucket
    - destination_file_name: str, local path to save the downloaded file
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)


def upload_blob_from_memory(
    bucket_name: str,
    file_obj: io.BytesIO,
    destination_blob_name: str
):
    """Uploads a file-like object from memory to the bucket.

    Params:
    - bucket_name: str, name of the GCS bucket
    - file_obj: io.BytesIO, in-memory binary stream to upload
    - destination_blob_name: str, name of the blob in the bucket
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)

    # Remet le curseur au début du flux mémoire avant l'envoi
    file_obj.seek(0)
    blob.upload_from_file(file_obj)


def upload_blob(
    bucket_name: str,
    source_file_name: str,
    destination_blob_name: str
):
    """Uploads a file to the bucket.

    Params:
    - bucket_name: str, name of the GCS bucket
    - source_file_name: str, local path of the file to upload
    - destination_blob_name: str, name of the blob in the bucket
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file_name)


def list_blobs(bucket_name: str = None, prefix: str = "mp3/") -> list:
    """Lists all the blobs in the bucket.
    Args:
        bucket_name: "your-bucket-name"
        prefix: select only blob prefixed by prefix.
        This is the way we simulate a subfolder in you bucket
    """
    if not bucket_name:
        bucket_name = os.environ.get("BUCKET")

    storage_client = storage.Client()
    blobs = storage_client.list_blobs(bucket_name, prefix=prefix)

    # Note: The call returns a response only when the iterator is consumed.
    return [blob.name for blob in blobs]


# Spectogrammes

def name_to_spec(name, bucket):
    blob = bucket.blob(name)
    data = blob.download_as_bytes()
    return np.load(io.BytesIO(data))

def load_specs(ids=[], *, on_5s: bool = True):
    bucket = get_bucket()
    specs = []
    for id in ids:
        if on_5s:
            for i in range(6):
                specs.append(name_to_spec(f"melspec_5s/{id}_6_{i}.npy", bucket))
        else:
            specs.append(name_to_spec(f"melspec/{id}_.npy", bucket))
    return specs


# Test (si on exécute ce fichier, sinon import)
if __name__ == "__main__":
    ids, signals = load_mp3s_from_bucket(size=3)

    for deezer_id, signal in zip(ids, signals):
        duration = len(signal) / DEFAULT_SAMPLING_RATE
        print(f"{deezer_id} : {duration:.1f} s")

    print(f"{len(signals)} morceaux chargés")
