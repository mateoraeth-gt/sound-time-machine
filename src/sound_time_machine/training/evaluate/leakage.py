import pandas as pd

import tensorflow as tf
from sklearn.model_selection import train_test_split

from sound_time_machine.load import load_target
from sound_time_machine.training.model import initialize_first_model, model_fit

from sound_time_machine.load import load_data, load_target
from sound_time_machine.preprocessing.preprocessing import (
    manage_signals_file_sizes,
    features_encoding,
    target_encoding,
)


def evaluate_leakage_artists(X: list, y: pd.DataFrame, column_name: str = "artist"):
    """Function to evaluate data leakage on a specific colum_name
    """
    # Data load
    X, y = load_data(size=50, start=0)

    # Get infromation which we suppose to create data leakage
    deezer_ids = y.index.unique().tolist()
    df_info = load_target(deezer_ids, column_name)

    # Preprocessing
    X, y = manage_signals_file_sizes(X, y=y)

    # X_encoded = features_encoding(X)
    # y_encoded = target_encoding(y)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
         X, y, #X_encoded, y_encoded,
         test_size=0.3,
         random_state=42,
         shuffle=True,
     )

    X_train = features_encoding(X_train)
    y_train = target_encoding(y_train)
    X_test = features_encoding(X_test)
    y_test = target_encoding(y_test)

    # Identify artists which are in the train set
    # merge sur l'index deezer_id
    y_train_artists = y_train.merge(df_info, how="left", left_index=True, right_index=True)
    y_test_artists = y_test.merge(df_info, how="left", left_index=True, right_index=True)

    y_test_artists["artist_in_train"] = y_test_artists["artist"].isin(y_train_artists["artist"].unique().tolist())

    y_test_artists2 = y_test_artists.reset_index(drop=False)
    mask = y_test_artists2["artist_in_train"]

    y_in_train = y_test_artists2[mask]
    y_not_in_train = y_test_artists2[~mask]

    indexes_in_train = y_in_train.index.values.tolist()
    indexes_not_in_train = y_not_in_train.index.values.tolist()

    X_test_in_train = tf.gather(X_test, indexes_in_train)
    X_test_not_in_train = tf.gather(X_test, indexes_not_in_train)

    y_test_in_train = tf.gather(y_test, indexes_in_train)
    y_test_not_in_train = tf.gather(y_test, indexes_not_in_train)


    # Evaluate for each sub set of test
    model = initialize_first_model()
    model_fit(model, X_train, y_train)

    eval_artist_in_train = model.evaluate(X_test_in_train, y_test_in_train)
    eval_artist_not_in_train = model.evaluate(X_test_not_in_train, y_test_not_in_train)

    return {
        "Eval Artists In Train": eval_artist_in_train,
        "Eval Artists Not In Train": eval_artist_not_in_train,
    }
