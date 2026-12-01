import numpy as np
import librosa
import matplotlib.pyplot as plt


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


def
