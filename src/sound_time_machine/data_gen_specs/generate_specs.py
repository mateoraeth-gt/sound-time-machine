"""
Lancer generate_specs.py pour tester
"""
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

from sound_time_machine.data_load.cloud import get_bucket, list_mp3_ids, load_mp3
from sound_time_machine.params import BATCH_SIZE, DEFAULT_SAMPLING_RATE, HOP_LENGTH, N_FFT

N_BATCHES = 3           # 3*8 = 24 morceaux

MAX_SECONDS = 30
MIN_SECONDS = 25
FILL_SIGNAL_VALUE = 0          # mettre du silence pour aller jusqu'à 30s

MELSPEC_DIR = Path("../data/melspec")


def prepare_signal(signal):

    max_size = MAX_SECONDS * DEFAULT_SAMPLING_RATE

    if len(signal) < MIN_SECONDS * DEFAULT_SAMPLING_RATE:
        return None

    signal = signal[:max_size]
    silence = np.full(max_size - len(signal), FILL_SIGNAL_VALUE)

    return np.concatenate([signal, silence])


def signal_to_melspec(signal):

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=DEFAULT_SAMPLING_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    return librosa.power_to_db(mel, ref=np.max)


def generate_specs():

    MELSPEC_DIR.mkdir(parents=True, exist_ok=True)

    bucket = get_bucket()
    ids = list_mp3_ids(bucket, size=N_BATCHES * BATCH_SIZE)

    for i in range(N_BATCHES):
        batch = ids[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]

        for deezer_id in batch:
            path = MELSPEC_DIR / f"{deezer_id}.npy"
            if path.exists():          # déjà fait, on passe au suivant
                continue
            try:
                signal = prepare_signal(load_mp3(bucket, deezer_id))
                if signal is not None:
                    np.save(path, signal_to_melspec(signal).astype(np.float16))
            except Exception:
                pass                   # si le .npy ne se fait pas, on passe au suivant

        print(f"batch {i + 1}/{N_BATCHES} terminé")

    return ids


if __name__ == "__main__":
    ids = generate_specs()

    files = [MELSPEC_DIR / f"{deezer_id}.npy" for deezer_id in ids]
    files = [f for f in files if f.exists()]
    print(f"{len(files)}/{len(ids)} melspecs dans {MELSPEC_DIR}")

    # on affiche le premier melspec pour vérifier
    melspec = np.load(files[0]).astype(np.float32)
    plt.imshow(melspec, aspect="auto", origin="lower")
    plt.title("Mel-spectrogramme")
    plt.colorbar()
    plt.show()
