import pandas as pd
import numpy as np
import librosa
from typing import Tuple
from collections import Counter

from sound_time_machine.params import *
from sound_time_machine.data_load.filter import filter_safe_genres
from sound_time_machine.data_preprocessing.preprocessing import (sample_target, target_encoding)

GENRE = 'genre_deezer'

DEFAULT_SIZE = 10
DEFAULT_START = 0
MP3 = 'mp3'
SPECTROGRAM = 'spectrogram'
MAX_DURATION = 30

LOCAL_IDS = pd.read_csv(f"{DATA_PATH}/mini_ids.csv")[DEEZER_ID].to_list()


# Main function

def load_data(
    *,
    size=DEFAULT_SIZE, start=DEFAULT_START,
    input=MP3,
    target: str = GENRE,
    from_local=True,
    max_seconds: int = MAX_DURATION,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    on_5s: bool = False,
) -> Tuple[list[np.array], pd.DataFrame]:
    f'''load {size} X, y elements from the data, with y the specified {target}
    {input} : either 'mp3' or 'spectrogram'
    '''
    if from_local:
        X = None
        if input == MP3:
            X = load_mp3s(size=size, start=start, sampling_rate=sampling_rate, max_seconds=max_seconds, on_5s=on_5s)
        if input == SPECTROGRAM:
            X = load_spectrograms(size, start, on_5s=on_5s)
        y = load_target(LOCAL_IDS[start:start+size], target)
        return X, y

# Target

def load_target(ids: list[str], target=GENRE) -> pd.DataFrame:
    ''' load the feature csv with relevant targets from the metadata csv'''
    df = pd.read_csv(f"{DATA_PATH}/metadata.csv")
    mask = df[DEEZER_ID].isin(ids)
    return df[mask][[DEEZER_ID, target]].set_index(DEEZER_ID).reindex(ids)

# Inputs

def load_spectrograms(size=DEFAULT_SIZE, start=DEFAULT_START, on_5s: bool = False) -> np.ndarray:
    ids = LOCAL_IDS[start:start+size]
    if on_5s:
       ids = get_ids_on_5s(ids)

    return np.array([
        np.load(f'{DATA_MEL_SPEC_PATH}/{id}.npy')
        for id in ids
    ])


def load_data_from_ids(
    ids,
    input: str = MP3,
    target: str = GENRE,
    from_local: bool = True,
    max_seconds: int = MAX_DURATION,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    on_5s: bool = False
):
    f'''load ids X, y elements from the data, with y the specified {target}
    {input} : either 'mp3' or 'spectrogram'
    '''
    found_ids = []
    if from_local:
        X = None
        if input == MP3:
            X = load_mp3_from_ids(ids, max_seconds=max_seconds, sampling_rate=sampling_rate, on_5s=on_5s)
        if input == SPECTROGRAM:
            X = load_spectrograms_from_ids(ids, found_ids, on_5s=on_5s)
        y = load_target(found_ids, target)
        return X, y


def load_mp3_from_ids(
    ids: list,
    max_seconds: int = MAX_DURATION,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    on_5s: bool = False,
):
    res = []
    max_duration = max_seconds * sampling_rate

    if on_5s:
       ids = get_ids_on_5s(ids)
    loaded_ids = []
    for id in ids:
        input_path = f'{DATA_MP3_PATH}/{id}.mp3'
        my_duration = librosa.get_duration(path=input_path) * sampling_rate

        signal = librosa.load(
                        input_path,
                            sr=sampling_rate,
                            duration=max_duration if my_duration > max_duration else None
                            )[0]
        if my_duration > 10 * sampling_rate:
            res += [signal]
            loaded_ids.append(id)
    return res, loaded_ids


def load_spectrograms_from_ids(
    ids: list,
    found_ids: list = [],
    on_5s: bool = False
):
    shapes = []
    res = []

    if on_5s:
       cut_ids = get_ids_on_5s(ids)

    for id in cut_ids:
        file_path = f'{DATA_MEL_SPEC_PATH}/{id}.npy'
        try:
            content = np.load(file_path)
            shapes.append(content.shape)
            res.append(content)

            original_id = id
            if on_5s:
                original_id = int(id.split("_")[0])

            found_ids.append(original_id)

        except Exception as exc:
            print(f"!!!! Spectrogram not loaded for id: {id}.")

    shape_counts = dict(Counter(shapes))
    print(f"Spectrogram shapes are : {shape_counts}")
    return np.array(res)


def load_mp3s(
    size: int = DEFAULT_SIZE,
    start: int = DEFAULT_START,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    max_seconds: int = MAX_DURATION,
    on_5s: bool = False,
) -> np.ndarray:

    return load_mp3_from_ids(
        LOCAL_IDS[start:start+size],
        max_seconds=max_seconds,
        sampling_rate=sampling_rate,
        on_5s=on_5s,
    )



def get_mp3s_file_path(
    size=DEFAULT_SIZE,
    start=DEFAULT_START,
    on_5s: bool = False,
) -> np.ndarray:

    res = []

    ids = LOCAL_IDS[start:start+size]

    if on_5s:
        ids = get_ids_on_5s(ids)

    for id in ids:
        input_path = f'{DATA_MP3_PATH}/{id}.mp3'
        res += [input_path]

    return res


def get_ids_on_5s(ids: list) -> list:
    return [f"{song_id}_6_{i}" for song_id in ids for i in range(6)]


def spec_target_from(ids, *, filter_safe_genre=False, on_5s=False):
    ids = ids
    if filter_safe_genre:
        ids = filter_safe_genres(ids)
    X_train, y_train = None, None
    if on_5s:
        X_train = np.array([
            np.load(f"../data/melspec_5s/{id}_6_{i}.npy") for id in ids for i in range(6)
            ])
        y_train = sample_target(ids)
        y_train = target_encoding(y_train, filter_safe=filter_safe_genre)
        y_train = np.array([y_train[i] for i in range(len(y_train)) for _ in range(6) ])
    else:
        X_train = np.array([np.load(f"../data/melspec/{id}.npy") for id in ids])
        y_train = sample_target(ids)
        y_train = target_encoding(y_train, filter_safe=filter_safe_genre)
    return X_train, y_train

def spec_on_disk(on_5s=False):
    mel_on_disk_ids = []
    repo = None
    if on_5s:
        repo =  Path("../data/melspec_5s")
    else:
        repo =  Path("../data/melspec")

    for file in repo.rglob("*.npy"):
        if file.is_file():
            if on_5s:
                mel_on_disk_ids.append(int(file.name[:-8]))
            else:
                mel_on_disk_ids.append(int(file.name[:-4]))

    return list(set(mel_on_disk_ids))
