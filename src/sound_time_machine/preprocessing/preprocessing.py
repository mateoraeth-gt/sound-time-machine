import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from keras.ops import expand_dims
from keras.utils import to_categorical



HOP_LENGTH = 512
N_FFT = 2048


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

# Encoding Features & Targets

def features_encoding(X=list):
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
