import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from keras.ops import expand_dims
from keras.utils import to_categorical
from typing import Tuple

import sound_time_machine.data_load.cloud as lb
import sound_time_machine.data_load.local as lc
from sound_time_machine.params import *

MAX_SECONDS = 30
MIN_SECONDS = 25
FILL_SIGNAL_VALUE = 0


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
    # 1. Spectrogramme d'amplitude
    spec = signal_to_fft(data_signal)
    # 2. Conversion en décibels (0 dB = le son le plus fort du fichier)
    spec = np.array(librosa.amplitude_to_db(spec, ref=np.max))
    return spec


def signal_to_mel_spectrogram(
    data_signal: np.ndarray,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    n_fft: int = N_FFT,
    hop_lenght: int = HOP_LENGTH
) -> np.ndarray:
    """Transform a mp3 signal into a MEL spectrogram"""
    mel_spect = librosa.feature.melspectrogram(
        y=data_signal,
        sr=sampling_rate,
        n_fft=n_fft,
        hop_length=hop_lenght,
    )
    mel_spect = librosa.power_to_db(mel_spect, ref=np.max)
    return mel_spect


def mp3_to_spec(
    signal, *,
    force_max_size: bool = True,
    max_seconds: int = MAX_SECONDS,
    min_seconds: int = MIN_SECONDS,
    fill_signal: bool = True,
    fill_value: int = FILL_SIGNAL_VALUE,
    min_signal_size = DEFAULT_SAMPLING_RATE * MIN_SECONDS
    ):
        min_signal_size = DEFAULT_SAMPLING_RATE * min_seconds
        if force_max_size:
            signal = cut_signal_to(signal=signal)
        if fill_signal:
            signal = fill_signal_with(
                signal=signal,
                sample_rate=DEFAULT_SAMPLING_RATE,
                fill_value=fill_value,
                 max_seconds=max_seconds,
                min_seconds=min_seconds
                )

                 # case the signal lenght is upper than min_second_size,
                 #  --> we append the signal to final list
                 #  --> otherwise we do not take it into consideration
        if len(signal) > min_signal_size:
            return signal.tolist()

def manage_signals_file_sizes(
    X: list[np.ndarray],
    y: pd.DataFrame = None,
    ) -> Tuple[np.ndarray, pd.DataFrame]:
    """This function uniformize the signals sizes.
    NB: this function assumes the files has been loaded with a fixed
    sampling rate of load.DEFAULT_SAMPLING_RATE value

    Returns:
        A np.ndarray of the selected and resized signals."""

    new_X = []

    if y is not None:
        y_bis = y.reset_index(drop=False)

    for idx, signal in enumerate(X):
        signal = mp3_to_spec(signal)

        if signal:
            new_X.append(signal)
        else:
            if y_bis is not None:
                deezer_id_dropped = y_bis.loc[idx, DEEZER_ID]
                print(f"Delete deezer_id: {deezer_id_dropped}, at idx: {idx}.")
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

def features_encoding(X: list, input: str = SPECTROGRAM):
    '''
    Allow to encode the samples numpy array into a normalized and ready-to-use numpy array
    '''
    if len(X) == 0:
        return X

    if input == MP3:
        # First we build the spectograms
        X_fourier = (np.array([signal_to_mel_spectrogram(x) for x in X]))
    else:
        X_fourier = np.array(X)

    X_min = X_fourier.min()
    X_max = X_fourier.max()
    X_fourier_scaled = (X_fourier - X_min) / (X_max - X_min + 1e-8)

    return X_fourier_scaled

def get_categories(target: str, filter_safe: bool = False):
    if filter_safe:
        return SAFE_GENRES if target == TARGET_GENRE else SAFE_DECADES
    else:
        return TARGET_GENRES if target == TARGET_GENRE else TARGET_DECADES


def target_encoding(y=pd.DataFrame, *, target=TARGET_GENRE, filter_safe : bool = False):
    '''
    Categorical encoding for targets
    '''
    target_column = "genre_deezer" if target == TARGET_GENRE else target
    target_categories = get_categories(target=target_column, filter_safe=filter_safe)
    target_categories = [str(t) for t in target_categories]

    print(f"Target Encoding is done with : {target_categories}, {type(target_categories[0])}")

    y[target_column] = y[target_column].astype(str)
    print(f"Our target values in y are: {y[target].unique().tolist()}")

    encoder = LabelEncoder()
    encoder.fit(target_categories)
    y_encoded = to_categorical(encoder.transform(y[target_column]), num_classes=len(target_categories))


    return y_encoded


def expanding_dims_for_model(X_train, X_test):
    X_train_scaled = expand_dims(X_train, 3)
    X_test_scaled = expand_dims(X_test, 3)
    return X_train_scaled, X_test_scaled

def sample_target(ids, target: str = TARGET):
    metadata_df = pd.read_csv(METADATA)
    mask = metadata_df[DEEZER_ID].isin(ids)
    return metadata_df[mask][[DEEZER_ID, target]]

def feature_target_from(ids, from_local=False, target: str = TARGET, input: str = SPECTROGRAM, on_5s: bool = False, filter_safe: bool = False):
    if from_local:
        X, y = lc.load_data_from_ids(ids, target=target, input=input, on_5s=on_5s)
    else:
        ids, X = lb.load_mp3s_from_bucket(ids=ids)
        y = sample_target(ids=ids, target=target)

    if on_5s:
        y = y.iloc[np.repeat(np.arange(len(y)), 6)].reset_index(drop=True)

    if input == MP3:
        X, y = manage_signals_file_sizes(X, y=y)

    X2 = features_encoding(X, input=input)

    X2 = expand_dims(X2, 3)

    y = target_encoding(y=y, target=target, filter_safe=filter_safe)
    return X2, y
