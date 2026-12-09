import pandas as pd
import numpy as np
import joblib

import tensorflow as tf
from sklearn.model_selection import train_test_split

from sound_time_machine.model_creation.first_model import initialize_first_model
from sound_time_machine.data_load.local import load_data, load_target
from sound_time_machine.data_load.cloud import get_specs
from sound_time_machine.model_training.model import model_fit
from sound_time_machine.data_preprocessing.preprocessing import (
    manage_signals_file_sizes,
    features_encoding,
    expanding_dims_for_model,
)
from sound_time_machine.data_preprocessing.target import target_encoding

from sound_time_machine.params import *

SPLIT = 'split'
ARTIST = 'artist'

def evaluate_leakage_artists(
    *,
    X: list= None, y: pd.DataFrame = None,
    column_name: str = "artist",
    epochs=1, batch_size=32, size=50,
    target=TARGET
    ):
    """Function to evaluate data leakage on a specific colum_name"""

    # Data load
    if X is None:
        X, y = load_data(size=size, start=0)

    # Get infromation which we suppose to create data leakage
    deezer_ids = y.index.unique().tolist()
    df_info = load_target(deezer_ids, column_name, target=target)

    # Preprocessing
    X, y = manage_signals_file_sizes(X, y=y)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
         X, y,
         test_size=0.3,
         random_state=42,
         shuffle=True,
     )

    X_train_encoded = features_encoding(X_train)
    X_test_encoded = features_encoding(X_test)

    y_train_encoded = target_encoding(y_train, target=target)
    y_test_encoded = target_encoding(y_test, target=target)

    # NB expanding_dims_for_model a mettre dans model/feature_encoding
    X_train_encoded, X_test_encoded = expanding_dims_for_model(X_train_encoded, X_test_encoded)

    X_test_in_train, X_test_not_in_train, y_test_in_train, y_test_not_in_train = split_by_in_or_not(
        df_info, X_test_encoded, y_test_encoded, y_train, y_test
    )

    # Evaluate for each sub set of test
    model = initialize_first_model(target)
    model_fit(
        model, X_train_encoded, y_train_encoded,
        epochs=epochs, batch_size=batch_size
    )

    eval_artist_in_train = model.evaluate(X_test_in_train, y_test_in_train)
    eval_artist_not_in_train = model.evaluate(X_test_not_in_train, y_test_not_in_train)

    return {
        f"Eval {column_name} In Train": eval_artist_in_train,
        f"Eval {column_name} not In Train": eval_artist_not_in_train,
    }


def evaluate_leakgage_from_csv(model_name, split_path):
    train_test_ids = pd.read_csv(f'../model/{split_path}')
    test_ids = train_test_ids[train_test_ids[SPLIT] == 'test']
    train_ids = train_test_ids[train_test_ids[SPLIT] == 'train']
    artists_in_train = train_ids[ARTIST].unique()
    artist_in_train_mask = test_ids[ARTIST].isin(artists_in_train)
    test_artist_in_train_ids = test_ids[artist_in_train_mask]
    test_unseen_artist_ids = test_ids[~artist_in_train_mask]

    model = joblib.load(f'../model/genre/{model_name}.joblib')

    X_unseen_artist = np.array(get_specs(test_unseen_artist_ids['deezer_id'])) / -80
    y_unseen_artist =  np.repeat(target_encoding(test_unseen_artist_ids), 6, axis=0)

    X_train_artist = np.array(get_specs(test_artist_in_train_ids['deezer_id'])) / -80
    y_train_artist = np.repeat(target_encoding(test_artist_in_train_ids), 6, axis=0)

    return {
        'unseen':model.evaluate(X_unseen_artist, y_unseen_artist),
        'train':model.evaluate(X_train_artist, y_train_artist)
    }

def split_by_in_or_not(df_info, X_test_encoded, y_test_encoded, y_train, y_test):
    """Identify artists which are in the train set"""

    # Merge sur l'index deezer_id
    y_train_artists = y_train.merge(df_info, how="left", left_index=True, right_index=True)
    y_test_artists = y_test.merge(df_info, how="left", left_index=True, right_index=True)

    y_test_artists["artist_in_train"] = y_test_artists["artist"].isin(y_train_artists["artist"].unique().tolist())

    y_test_artists2 = y_test_artists.reset_index(drop=False)
    mask = y_test_artists2["artist_in_train"]

    y_in_train = y_test_artists2[mask]
    y_not_in_train = y_test_artists2[~mask]

    # recupération de l'idx chiffré
    indexes_in_train = y_in_train.index.values.tolist()
    indexes_not_in_train = y_not_in_train.index.values.tolist()

    # Filtre sur les idx
    X_test_in_train = tf.gather(X_test_encoded, indexes_in_train)
    X_test_not_in_train = tf.gather(X_test_encoded, indexes_not_in_train)
    y_test_in_train = tf.gather(y_test_encoded, indexes_in_train)
    y_test_not_in_train = tf.gather(y_test_encoded, indexes_not_in_train)

    return X_test_in_train, X_test_not_in_train, y_test_in_train, y_test_not_in_train


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()

    # Optional arguments:
    parser.add_argument("-e", "--epochs", help="nb of epochs for evaluation", type=int)
    parser.add_argument("-b", "--batch_size", help="batch_size for evaluation", type=int)
    parser.add_argument("-s", "--size", help="Nb of mp3 for evaluation", type=int)

    # Parse arguments received
    args = parser.parse_args()

    # Delete None args received
    args_dict = {k: v for k, v in vars(args).items() if v is not None}

    # Launch execution
    print(evaluate_leakage_artists(**args_dict))
