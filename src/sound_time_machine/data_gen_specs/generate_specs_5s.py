from pathlib import Path

import librosa
import numpy as np

from sound_time_machine.data_preprocessing.preprocessing import signal_to_mel_spectrogram
from sound_time_machine.params import DEFAULT_SAMPLING_RATE, DATA_PATH

MP3_DIR = Path(f"{DATA_PATH}/mp3_split6_all")
MELSPEC_5S_DIR = Path(f"{DATA_PATH}/melspec_5s")

LIMIT = None              # 60 mp3 = 10 morceaux pour tester et après None  tout

MAX_SECONDS = 5
FILL_SIGNAL_VALUE = 0   # mettre du silence pour aller jusqu'à 5 s


def prepare_signal(signal):
    max_size = MAX_SECONDS * DEFAULT_SAMPLING_RATE
    signal = signal[:max_size]
    silence = np.full(max_size - len(signal), FILL_SIGNAL_VALUE)
    return np.concatenate([signal, silence])


def generate_specs_5s():
    MELSPEC_5S_DIR.mkdir(parents=True, exist_ok=True)
    mp3_files = sorted(MP3_DIR.glob("*.mp3"))[:LIMIT]

    for i, mp3_path in enumerate(mp3_files):
        path = MELSPEC_5S_DIR / f"{mp3_path.stem}.npy"
        if path.exists():          # déjà fait, on passe au suivant
            continue
        try:
            signal, _ = librosa.load(mp3_path, sr=DEFAULT_SAMPLING_RATE)
            spec = signal_to_mel_spectrogram(prepare_signal(signal))
            np.save(path, spec.astype(np.float16))
        except Exception:
            pass                   # si le .npy ne se fait pas, on passe au suivant




if __name__ == "__main__":
    generate_specs_5s()
    print(f"{len(list(MELSPEC_5S_DIR.glob('*.npy')))} spectrogrammes dans {MELSPEC_5S_DIR}")
