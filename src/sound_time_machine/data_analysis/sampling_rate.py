import librosa
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sound_time_machine.data_load.cloud import load_mp3s_from_bucket
from sound_time_machine.data_load.local import load_mp3s
from sound_time_machine.data_preprocessing.preprocessing import signal_to_spectrogram


EXPERIMENT_SR = 44100
EXPERIMENT_FILES_NB = 603
START = 0
MAX_SECS = 30


def analyze_frequency(from_local_data: bool = True, on_5s: bool=False):
    # 1. Récupération des fréquences pour tous tes fichiers
    if from_local_data:
        X = load_mp3s(
            size=EXPERIMENT_FILES_NB,
            start=START,
            sampling_rate=EXPERIMENT_SR,
            max_seconds=MAX_SECS,
            on_5s=on_5s
        )
    else:
        X = load_mp3s_from_bucket(
            size=EXPERIMENT_FILES_NB,
            start=START,
            sampling_rate=EXPERIMENT_SR,
            on_5s=on_5s
        )

    max_freqs = [get_cutoff_frequency(x, sampling_rate=EXPERIMENT_SR) for x in X]

    # 2. Affichage de la distribution
    plot_frequency_distribution(max_freqs)


def plot_frequency_distribution(cutoff_freqs: list[float]):
    plt.figure(figsize=(10, 5))

    sns.histplot(data=cutoff_freqs, binwidth=200)

    plt.title("Distribution des fréquences maximales (tranches de 200 Hz)")
    plt.xlabel("Fréquence maximale (Hz)")
    plt.ylabel("Nombre de fichiers")
    plt.show()


def get_cutoff_frequency(
    signal: np.ndarray,
    sampling_rate: int = 44100,
    threshold_db: float = -80.0,
) -> float:
    # 1. Spectrogramme de décibels
    stft_db = signal_to_spectrogram(signal)

    # 2. Pour chaque fréquence, on garde son pic maximum sur toute la durée du morceau
    max_db_per_freq = np.max(stft_db, axis=1)

    # 3. Liste des fréquences en Hz
    freqs = librosa.fft_frequencies(sr=sampling_rate)

    # 4. On garde toutes les fréquences qui dépassent le seuil de bruit
    active_freqs = freqs[max_db_per_freq > threshold_db]

    if len(active_freqs) == 0:
        return 0.0

    # On retourne la plus haute fréquence active
    return float(np.max(active_freqs))
