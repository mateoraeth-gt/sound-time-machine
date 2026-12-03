# Import necessary libraries
import os
import joblib
import pandas as pd
from data_load.cloud import download_blob


def load_model():
    """Load a trained model, either from the local drive or from Cloud Storage."""
    model_path = os.environ.get("MODEL_PATH")
    model_source = os.environ.get("MODEL_LOCATION")
    bucket_name = os.environ.get("BUCKET")

    if model_source == "gcs":
        local_model_path = "model/model_from_gcs.joblib"
        download_blob(bucket_name, model_path, local_model_path)
        model_path = local_model_path

    model = joblib.load(model_path)
    return model
