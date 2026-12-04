import os
import joblib
from pathlib import Path

from sound_time_machine.data_load.cloud import (
    download_blob,
    list_blobs,
    )

from sound_time_machine.params import BUCKET

MODEL_LOCATION = os.environ.get("MODEL_LOCATION")


def load_model(model_name: str, model_folder: str = "genre"):
    """Load a trained model, either from the local drive or from Cloud Storage."""

    full_model_path = f"model/{model_folder}/{model_name}.joblib"

    if MODEL_LOCATION == "gcs":
        download_blob(BUCKET, model_path, full_model_path)
        model_path = full_model_path

    model = joblib.load(model_path)
    return model


def save_model(model, model_name: str, model_folder: str = "genre"):
    """Save a model to model_path."""

    full_model_path = f"model/{model_folder}/{model_name}.joblib"
    # todo: faire fonction avec sauvegarde d'un fichier de params du model
    joblib.dump(model, full_model_path)

    if MODEL_LOCATION == "gcs":
        pass



def model_exists(model_path: str, model_folder: str = "genre") -> bool:
    """Check if the given path is an existing file."""

    if model_folder:
        full_model_path = model_folder + "/"  + model_path

    all_blobs = list_blobs(BUCKET, prefix=None)

    if full_model_path in all_blobs:
        return True

    return Path(full_model_path).is_file()
