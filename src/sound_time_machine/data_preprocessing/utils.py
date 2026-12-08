import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt


def plot_spectrum(fft: np.ndarray):
    """Plot a Fast Fournier Transform spectrum"""
    plt.plot(fft);
    plt.title('Spectrum');
    plt.xlabel('Frequency Bin');
    plt.ylabel('Amplitude');


def plot_spectrogram(spec: np.ndarray, sr: int):
    """Plot a spectrogram"""
    librosa.display.specshow(spec, sr=sr, x_axis='time', y_axis='log');
    plt.colorbar(format='%+2.0f dB');
    plt.title('Spectrogram');


def plot_mel_spectrogram(mel_spect: np.ndarray, sampling_rate: int):
    """Plot a MEL spectrogram"""
    librosa.display.specshow(
        mel_spect,
        y_axis='mel',
        fmax=8000,
        x_axis='time',
        sr=sampling_rate
    );
    plt.title('Mel Spectrogram');
    plt.colorbar(format='%+2.0f dB');

