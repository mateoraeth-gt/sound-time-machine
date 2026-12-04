import joblib
from pathlib import Path


def load_model(model_path):
    """Load a model from a given path."""
    return joblib.load(model_path)


def save_model(model, model_path: str):
    """Save a model to model_path."""
    # todo: faire fonction avec sauvegarde d'un fichier de params du model
    joblib.dump(model, model_path)


def model_exists(path: str) -> bool:
    """Check if the given path is an existing file."""
    return Path(path).is_file()
