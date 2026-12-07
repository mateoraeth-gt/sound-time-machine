import os
import io
import joblib
from pathlib import Path

from sound_time_machine.data_load.cloud import (
    download_blob,
    upload_blob_from_memory,
    list_blobs,
)

from sound_time_machine.params import BUCKET, MODEL_PATH, TARGET_GENRE, TARGET_DECADE

MODEL_LOCATION = os.environ.get("MODEL_LOCATION")

def get_local_model_path(model_name: str, target: str = TARGET_GENRE):
    model_folder = "genre" if target == TARGET_GENRE else TARGET_DECADE
    if model_folder:
        return f"{MODEL_PATH}/{model_folder}/{model_name}.joblib"
    else:
        return f"{MODEL_PATH}/{model_name}.joblib"


def get_gcs_model_path(model_name: str, target: str = TARGET_GENRE):
    model_folder = "genre" if target == TARGET_GENRE else TARGET_DECADE
    if model_folder:
        return f"model/{model_folder}/{model_name}.joblib"
    else:
        return f"model/{model_name}.joblib"


def load_model(model_name: str, target: str = TARGET_GENRE):
    """Load a trained model, either from the local drive or from Cloud Storage."""

    gcs_model_path = get_gcs_model_path(model_name, target)
    local_model_path = get_local_model_path(model_name, target)

    if MODEL_LOCATION == "gcs":
        download_blob(
            bucket_name=BUCKET,
            source_blob_name=gcs_model_path,
            destination_file_name=local_model_path,
        )

    model = joblib.load(local_model_path)
    return model


def save_model(model, model_name: str, target: str = TARGET_GENRE):
    """Save a model to model_path (locally or directly to GCS from memory)"""

    gcs_model_path = get_gcs_model_path(model_name, target)

    if MODEL_LOCATION == "gcs":
        buffer = io.BytesIO()
        joblib.dump(model, buffer)

        upload_blob_from_memory(
            bucket_name=BUCKET,
            file_obj=buffer,
            destination_blob_name=gcs_model_path
        )
    else:
        # Save the model locally
        model_path = get_local_model_path(model_name, target)
        joblib.dump(model, model_path)


def save_ids_set(ids: list, model_name: str, name: str = "test_ids", target: str = TARGET_GENRE):
    if MODEL_LOCATION == "gcs":
        buffer = io.BytesIO()
        joblib.dump(ids, buffer)

        gcs_model_path = get_gcs_model_path(model_name, target)
        gcs_model_path = gcs_model_path.replace(".joblib", f"_{name}.joblib")

        upload_blob_from_memory(
            bucket_name=BUCKET,
            file_obj=buffer,
            destination_blob_name=gcs_model_path
        )
    else:
        # Save the model locally
        model_path = get_local_model_path(model_name, target)
        model_path = model_path.replace(".joblib", f"_{name}.joblib")
        joblib.dump(ids, model_path)

def model_exists(model_name: str, target: str = "genre") -> bool:
    """Check if the given path is an existing file (locally or in GCS)."""

    if MODEL_LOCATION == "gcs":
        gcs_model_path = get_gcs_model_path(model_name, target)
        all_blobs = list_blobs(BUCKET, prefix=None)
        if gcs_model_path in all_blobs:
            return True
        return False
    else:
        local_model_path = get_local_model_path(model_name, target)
        return Path(local_model_path).is_file()
