# Import necessary libraries
import os
import joblib
import pandas as pd
from sound_time_machine.data_load.cloud import download_blob
from sound_time_machine.params import TARGET_GENRES
from sound_time_machine.data_load.local import load_data
from sound_time_machine.data_preprocessing.preprocessing import features_encoding, expand_dims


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

def predict(model, data):
    """Make predictions using the loaded model and input scaled data."""
    predictions = model.predict(data)
    return predictions

def predict_dataFrame(model, data):
    """Make clean DataFrame with probabilities per classes using the loaded model and input scaled data."""
    predictions = predict(model, data)
    res = pd.DataFrame(predictions, columns=TARGET_GENRES)
    res = res.sort_values(by= 0,axis=1, ascending=False)
    return res


if __name__ == "__main__":
    # Example usage
    model = load_model()

    # Sample input data
    sample_data = load_data(size=1, start=0)[0]
    scaled_sample = features_encoding(sample_data)
    scaled_sample = expand_dims(scaled_sample, axis=3)

    # Run predictions
    predictions = predict(model, scaled_sample)
    print("Predictions:", predictions)
