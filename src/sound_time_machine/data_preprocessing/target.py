import pandas as pd

from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical

from sound_time_machine.params import *


def get_categories(target: str, filter_safe: bool = False):
    if filter_safe:
        return SAFE_GENRES if target == TARGET_GENRE else SAFE_DECADES
    else:
        return TARGET_GENRES if target == TARGET_GENRE else TARGET_DECADES


def sample_target(ids, target: str = TARGET):
    metadata_df = pd.read_csv(METADATA)
    mask = metadata_df[DEEZER_ID].isin(ids)
    return metadata_df[mask][[DEEZER_ID, target]]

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
