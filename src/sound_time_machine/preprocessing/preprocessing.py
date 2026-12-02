import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from keras.ops import expand_dims
from keras.utils import to_categorical
from typing import Tuple


from sound_time_machine.load import DEFAULT_SAMPLING_RATE

HOP_LENGTH = 512
N_FFT = 2048

MAX_SECONDS = 30
MIN_SECONDS = 25
FILL_SIGNAL_VALUE = -1.0
DEEZER_ID = 'deezer_id'


def signal_to_fft(data_signal: np.ndarray) -> np.ndarray:
    """Get the Fast Fourier Transform from an MP3 signal """
    fft = np.abs(librosa.stft(data_signal, hop_length=HOP_LENGTH))
    return fft


def signal_to_spectrogram(data_signal: np.ndarray) -> np.ndarray:
    """Function to compute a spectrogram from a MP3 data
    Args:
        data_signal: np.array of the audio signal
        sr: Sample Rate of the mp3 audio
    Returns:
        A spectogram
    """
    spec = signal_to_fft(data_signal)
    spec = np.array(librosa.amplitude_to_db(spec, ref=np.max))
    return spec


def signal_to_mel_spectrogram(data_signal: np.ndarray, sr: int) -> np.ndarray:
    mel_spect = librosa.feature.melspectrogram(
        y=data_signal,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    mel_spect = librosa.power_to_db(mel_spect, ref=np.max)
    return mel_spect


def plot_spectrum(fft: np.ndarray):
    """Plot a Fast Fournier Transform spectrum"""
    plt.plot(fft);
    plt.title('Spectrum');
    plt.xlabel('Frequency Bin');
    plt.ylabel('Amplitude');


def plot_spectogram(spec: np.ndarray, sr: int):
    """Plot a spectrogram"""
    librosa.display.specshow(spec, sr=sr, x_axis='time', y_axis='log');
    plt.colorbar(format='%+2.0f dB');
    plt.title('Spectrogram');


def plot_mel_spectrogram(mel_spect: np.ndarray, sr: int):
    librosa.display.specshow(mel_spect, y_axis='mel', fmax=8000, x_axis='time');
    plt.title('Mel Spectrogram');
    plt.colorbar(format='%+2.0f dB');


def manage_signals_file_sizes(
    X: list[np.ndarray],
    y: pd.DataFrame = None,
    force_max_size: bool = True,
    max_seconds: int = MAX_SECONDS,
    min_seconds: int = MIN_SECONDS,
    fill_signal: bool = True,
    fill_value: int = FILL_SIGNAL_VALUE,
    ) -> Tuple[np.ndarray, pd.DataFrame]:
    """This function uniformize the signals sizes.
    NB: this function assumes the files has been loaded with a fixed
    sampling rate of load.DEFAULT_SAMPLING_RATE value

    Returns:
        A np.ndarray of the selected and resized signals."""

    new_X = []

    min_signal_size = DEFAULT_SAMPLING_RATE * min_seconds


    if y is not None:
        y_bis = y.reset_index(drop=False)

    for idx, signal in enumerate(X):

        if force_max_size:
            signal = cut_signal_to(signal=signal)

        if fill_signal:
            signal = fill_signal_with(
                signal=signal,
                sample_rate=DEFAULT_SAMPLING_RATE,
                fill_value=fill_value,
                max_seconds=max_seconds,
                min_seconds=min_seconds,
            )

        # case the signal lenght is upper than min_second_size,
        #  --> we append the signal to final list
        #  --> otherwise we do not take it into consideration
        if len(signal) > min_signal_size:
            new_X.append(signal.tolist())
        else:
            if y_bis is not None:
                print(f"Delete deezer_id: {y_bis.iloc[idx][DEEZER_ID]}, at idx: {idx}: ")
                y_bis = y_bis.drop([idx])

    if y is not None:
        y_bis = y_bis.set_index(DEEZER_ID)

    return np.array(new_X), y_bis


def cut_signal_to(
    signal,
    sample_rate: int = DEFAULT_SAMPLING_RATE,
    max_seconds: int = MAX_SECONDS
) -> np.ndarray:
    """In case signal length is upper than max_bit_size, we cut the signal"""
    max_signal_size = sample_rate * max_seconds

    if len(signal) > max_signal_size:
        signal = signal[:max_signal_size]

    return signal


def fill_signal_with(
    signal: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLING_RATE,
    max_seconds: int = MAX_SECONDS,
    min_seconds: int = MIN_SECONDS,
    fill_value: int = FILL_SIGNAL_VALUE,
) -> np.ndarray:
    """In case the signal is in between MAX_SECONDS and MIN_SECONDS values, we fill it with fill value"""
    max_signal_size = sample_rate * max_seconds
    min_signal_size = sample_rate * min_seconds

    if len(signal) > min_signal_size and len(signal) < max_signal_size:
        fill_numbers = max_signal_size - len(signal)
        signal = np.concatenate(
            (signal, np.ones(fill_numbers) * fill_value),
            axis=0
        )
    return signal


# Encoding Features & Targets

def features_encoding(X:list):
    '''
    Allow to encode the samples numpy array into a normalized and ready-to-use numpy array
    '''
    X_fourier = (np.array([signal_to_spectrogram(x) for x in X]))/255
    X_scaled = expand_dims(X_fourier, 3)
    return X_scaled

def target_encoding(y=pd.DataFrame):
    '''
    Categorical encoding for targets
    '''
    encoder = LabelEncoder()
    return encoder.fit_transform(y)
