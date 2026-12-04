import pandas as pd
import sys
import joblib

from sound_time_machine.data_preprocessing.preprocessing import (
    feature_target_from,
)
from sound_time_machine.model_training.model import (
    model_fit,
)

from sound_time_machine.model_creation import initialize_first_model

from sound_time_machine.model_training.registery import(
    load_model,
    save_model,
    model_exists,
)
from sound_time_machine.model_training.train_test_split import TrainTestSplit

from sound_time_machine.params import *


def get_metadata():
    return pd.read_csv('../data/metadata.csv')


def train_and_save_model(*,
    batch_size: int = 4,
    epochs:  int = 1,
    size: int = None,
    force: bool = False,
    use_existing: bool = False,
    save: bool = True,
    model_path: str = None,
    target: str = TARGET
):
    """Function to train the model on test data.
    As for now we haven't tf.dataset working
    we make an hand-made saving by batch"""

    dtf_metadata = get_metadata()
    valid_ids = [id for id in dtf_metadata[DEEZER_ID] if id not in MISSING_IDS]


    if not size:
        size = len(valid_ids)


    print(f"batch_size      : {batch_size}")
    print(f"epochs          : {epochs}")
    print(f"size            : {size}")
    print(f"force           : {force}")
    print(f"use_existing    : {use_existing}")
    print(f"save            : {save}")
    print(f"model_path      : {model_path}")

    dump_frequency = 50


    # Get or initialize model
    if use_existing:
        if not model_path:
            sys.exit(f"A model path must be specified.")
        model = load_model(model_path)
    else:
        # check if a model already exist for this path
        existency = model_exists(model_path)

        # if yes, block and plot a message to tell force to overwrite
        if existency and not force:
            sys.exit(
                f"A model already exists at this path: {model_path}. \n" +
                "If you really want to overwrite it, please use force option -f, --force."
            )

        model = initialize_first_model(target)

    # Train Test Split
    split = TrainTestSplit(strategy="basic", ids=valid_ids)
    train_ids, test_ids = TrainTestSplit.split_ids()

    # Train Test Split
    split = TrainTestSplit(strategy="basic", ids=valid_ids)
    train_ids, test_ids = TrainTestSplit.split_ids()

    # Train Model
    for i in range(int(len(train_ids)/batch_size)):
        # Save model at each batch in case it crash,
        # we still have a partially train model
        if i % dump_frequency == 0:
            if save:
                save_model(model, model_path)

        # select the batch
        ids = dtf_metadata[DEEZER_ID][i*8:(i+1)*8]

        # pre-process data
        X, y = feature_target_from(ids)

        # train
        model_fit(model, X, y)

    # Save model
    if save:
        save_model(model, model_path)
        joblib.dump(test_ids, f'{model_path}_test_ids')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()

    model_path = '../model/baseline_1_full_epoch.joblib'

    # Optional arguments:
    parser.add_argument("-e", "--epochs", help="nb of epochs for evaluation", type=int)
    parser.add_argument("-b", "--batch_size", help="batch_size for evaluation", type=int)
    parser.add_argument("-s", "--size", help="Nb of mp3 for evaluation", type=int)

    parser.add_argument("-p", "--model_path", help="Path of the model", type=str)

    parser.add_argument(
        "-ue", "--use_existing",
        help="Bool to use existing model, imply to havea model path given",
        type=bool, action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "-sm", "--save",
        help="Bool to save or not the model",
        type=bool, action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "-f", "--force",
        help="Force to overwrite the model when saving it.",
        type=bool, action=argparse.BooleanOptionalAction, default=False
    )



    # Parse arguments received
    args = parser.parse_args()

    # Delete None args received
    args_dict = {k: v for k, v in vars(args).items() if v is not None}

    # Launch execution
    print(args_dict)
    print(train_and_save_model(**args_dict))
