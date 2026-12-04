import os
import io
import joblib
from pathlib import Path

from sound_time_machine.data_load.cloud import (
    download_blob,
    upload_blob_from_memory,
    list_blobs,
)

from sound_time_machine.params import BUCKET

MODEL_LOCATION = os.environ.get("MODEL_LOCATION")


def get_absolute_model_path(model_name: str, model_folder: str = "genre"):
    return "../" + get_full_model_path(model_name, model_folder)


def get_full_model_path(model_name: str, model_folder: str = "genre"):
    if model_folder:
        return f"model/{model_folder}/{model_name}.joblib"
    else:
        return f"model/{model_name}.joblib"


def load_model(model_name: str, model_folder: str = "genre"):
    """Load a trained model, either from the local drive or from Cloud Storage."""

    full_model_path = get_full_model_path(model_name, model_folder)
    model_path = get_absolute_model_path(model_name, model_folder)

    if MODEL_LOCATION == "gcs":
        download_blob(
            bucket_name=BUCKET,
            source_blob_name=full_model_path,
            destination_file_name=full_model_path,
        )

    model = joblib.load(model_path)
    return model


def save_model(model, model_name: str, model_folder: str = "genre"):
    """Save a model to model_path (locally or directly to GCS from memory)"""

    full_model_path = get_full_model_path(model_name, model_folder)

    if MODEL_LOCATION == "gcs":
        buffer = io.BytesIO()
        joblib.dump(model, buffer)

        upload_blob_from_memory(
            bucket_name=BUCKET,
            file_obj=buffer,
            destination_blob_name=full_model_path
        )
    else:
        # Save the model locally
        model_path = get_absolute_model_path(model_name, model_folder)
        joblib.dump(model, model_path)


def model_exists(model_name: str, model_folder: str = "genre") -> bool:
    """Check if the given path is an existing file (locally or in GCS)."""

    if MODEL_LOCATION == "gcs":
        full_model_path = get_full_model_path(model_name, model_folder)
        all_blobs = list_blobs(BUCKET, prefix=None)
        if full_model_path in all_blobs:
            return True
        return False
    else:
        full_model_path = get_absolute_model_path(model_name, model_folder)
        return Path(full_model_path).is_file()
