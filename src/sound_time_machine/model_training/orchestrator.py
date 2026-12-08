import pandas as pd
import sys
import argparse
import argparse
import joblib

from sound_time_machine.data_preprocessing.preprocessing import (
    feature_target_from,
)
from sound_time_machine.model_training.model import model_fit
from sound_time_machine.model_training.model import model_fit
from sound_time_machine.model_training.registery import(
    load_model,
    save_model,
    save_ids_set,
    model_exists,
)
from sound_time_machine.model_creation.creation import (
    initialize_first_model,
    build_decade_cnn_01,
    build_cpu_decade_cnn,
)
from sound_time_machine.model_training.train_test_split import TrainTestSplit
from sound_time_machine.params import *


def get_metadata():
    return pd.read_csv(f'{DATA_PATH}/metadata.csv')


def train_and_save_model(*,
    batch_size: int = 4,
    epochs:  int = 1,
    size: int = None,
    force: bool = False,
    use_existing: bool = False,
    save: bool = True,
    model_name: str = None,
    target: str = TARGET,
):
    """Function to train the model on train data.
    As for now we haven't tf.dataset working
    we make an hand-made saving by batch
    target can be genre of decade
    """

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
    print(f"model_name      : {model_name}")
    print(f"target          : {target}")

    dump_frequency = 50


    # Get or initialize model
    if use_existing:
        if not model_name:
            sys.exit(f"A model name must be specified.")
        model = load_model(model_name, target)
    else:
        # check if a model already exist for this path
        existency = model_exists(model_name, target)

        # if yes, block and plot a message to tell force to overwrite
        if existency and not force:
            sys.exit(
                f"A model already exists at this path: {target}/{model_name}. \n" +
                "If you really want to overwrite it, please use force option -f, --force."
            )

        # model = initialize_first_model(target=target, input_shape=INPUT_SHAPE)
        model = build_decade_cnn_01(target=target, input_shape=INPUT_SHAPE)
        # model = build_cpu_decade_cnn(target=target, input_shape=INPUT_SHAPE)

    # Train Test Split
    split = TrainTestSplit(strategy="basic",)
    train_ids, test_ids = split.split_ids(ids=valid_ids)

    histories = []

    # Train Model
    for i in range(int(len(train_ids)/batch_size)):
        # Save model at each batch in case it crash,
        # we still have a partially train model
        # if i % dump_frequency == 0:
        if save:
            save_model(model, model_name + f"_batch_{i}", target)

        # select the batch
        ids = dtf_metadata[DEEZER_ID][i * batch_size: (i+1) * batch_size]

        # pre-process data
        X, y = feature_target_from(ids, from_local=True, target=target, input=SPECTROGRAM, on_5s=True)

        if len(X) != 0:
            # train
            history = model_fit(model, X, y)
            histories.append(history)

    # Save model
    if save:
        save_model(model, model_name, target)
        save_ids_set(test_ids, name=test_ids, model_name=model_name, target=target)


if __name__ == "__main__":
    # parser = argparse.ArgumentParser()

    # # Optional arguments:
    # parser.add_argument("-e", "--epochs", help="nb of epochs for evaluation", type=int)
    # parser.add_argument("-b", "--batch_size", help="batch_size for evaluation", type=int)
    # parser.add_argument("-s", "--size", help="Nb of mp3 for evaluation", type=int)

    # parser.add_argument("-mn", "--model_name", help="Name of the model", type=str)
    # parser.add_argument("-mt", "--target", help="Target type [genre/decade] also used as folder of the model", type=str)

    # parser.add_argument(
    #     "-ue", "--use_existing",
    #     help="Bool to use existing model, imply to have a model path given",
    #     type=bool, action=argparse.BooleanOptionalAction, default=False
    # )
    # parser.add_argument(
    #     "-sm", "--save",
    #     help="Bool to save or not the model",
    #     type=bool, action=argparse.BooleanOptionalAction, default=False
    # )
    # parser.add_argument(
    #     "-f", "--force",
    #     help="Force to overwrite the model when saving it.",
    #     type=bool, action=argparse.BooleanOptionalAction, default=False
    # )

    # # Parse arguments received
    # args = parser.parse_args()

    # # Delete None args received
    # args_dict = {k: v for k, v in vars(args).items() if v is not None}

    # Launch execution
    args_dict = {
        'epochs': 1,
        "size": 50,
        'batch_size': 64,
        'model_name': 'cnn_model_5s_aline',
        'target': 'decade',
        'use_existing': False,
        'save': True,
        'force': True
    }
    print(args_dict)
    print(train_and_save_model(**args_dict))
