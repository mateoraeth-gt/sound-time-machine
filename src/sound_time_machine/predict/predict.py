import numpy as np
import pandas as pd
import argparse

from sound_time_machine.params import *
from sound_time_machine.data_load.local import load_data
from sound_time_machine.data_preprocessing.preprocessing import (
    features_encoding,
    expand_dims,
)
from sound_time_machine.model_training.registery import load_model


def aggregate_predictions(predictions: list[float], strategy=MEAN):
    if strategy == MEAN:
        # aggregate_predictions([[0.2, 0.8], [0.1, 0.9]], VOTE) == [0.15, 0.85]
        return np.array(predictions).mean(axis=0)
    if strategy == VOTE:
        # aggregate_predictions([[0.2, 0.8], [0.1, 0.9], [0.9, 0.1]], VOTE) == [0.15, 0.85]
        bests = np.array(predictions).argmax(axis=1)
        most_frequent_best = np.bincount(bests).argmax()
        predictions_with_best = [
            prediction
            for (i, prediction) in enumerate(predictions)
            if bests[i] == most_frequent_best
            ]
        return aggregate_predictions(predictions_with_best, MEAN)


def predict(model, data):
    """Make predictions using the loaded model and input scaled data."""
    predictions = model.predict(data)
    return predictions

def predict_dataFrame(model, data, target_categories: list = TARGET_GENRES):
    """Make clean DataFrame with probabilities per classes using the loaded model and input scaled data."""
    predictions = predict(model, data)
    res = pd.DataFrame(predictions, columns=target_categories)
    res = res.sort_values(by= 0,axis=1, ascending=False)
    return res

def get_top_category(df: pd.DataFrame, target: str = TARGET_GENRE) -> pd.Series:
  """Retourne une Série contenant le nom de la colonne avec
  la valeur maximale pour chaque ligne."""
  return pd.DataFrame(data={target: df.idxmax(axis=1)})


if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser()

    parser.add_argument("-mn", "--model_name", help="Name of the model", type=str)
    parser.add_argument("-mf", "--target", help="Folder of the model", type=str)

    # Parse arguments received
    args = parser.parse_args()

    # Delete None args received
    args_dict = {k: v for k, v in vars(args).items() if v is not None}

    # Launch execution
    print(args_dict)
    model = load_model(args_dict["model_name"], args_dict["target"])

    # Sample input data
    sample_data = load_data(size=1, start=0)[0]
    scaled_sample = features_encoding(sample_data)
    scaled_sample = expand_dims(scaled_sample, axis=3)

    # Run predictions
    predictions = predict(model, scaled_sample)
    print("Predictions:", predictions)
