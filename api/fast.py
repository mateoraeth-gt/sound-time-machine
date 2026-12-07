"""
FastAPI application for serving our sound machine model.
"""

import os
import json
from fastapi import FastAPI
import librosa


from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.predict.predict import load_data, load_model, predict, predict_dataFrame
from keras.ops import expand_dims
from sound_time_machine.model_training.registery import get_absolute_model_path, get_full_model_path

# Params

MODEL_PATH = 'model/baseline_model.joblib'

TARGET_GENRES = [
    'Autre',
    'Chanson/Variété',
    'Folk/Country',
    'Jazz/Blues',
    'Latin',
    'Monde',
    'Pop',
    'R&B/Soul',
    'Rap',
    'Reggae',
    'Rock',
    'Électro/Dance'
    ]


# FastAPI instance
app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint returning a greeting."""
    return {"greeting": "hello"}

# Dummy endpoint
@app.get("/dummy")
def dummy(number: int):
    """Dummy endpoint that returns the square of the input number."""
    return {"result": number ** 2}

# Predict endpoint from local data & model

@app.get("/predict_local")
def predict_api_local(path: str):
    """Fonction de prediction à partir d'un test local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples)
    scaled_spec = expand_dims(music_mel_spec, 3)

    model = load_model('baseline_model')

    pred = predict(model=model, data=scaled_spec)
    dict_res = dict(zip(TARGET_GENRES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res


# Predict endpoint
#app.get("/predict_cloud")
#def predict_api_cloud(test: str):
    """Fonction de prediction à partir d'un test"""

    new_data_X, new_data_y = load_data(size=1, start=502)
    music_mel_spec = features_encoding(new_data_X)
    scaled_spec = expand_dims(music_mel_spec, 3)

    model = load_model()
    pred = predict(model=model, data=scaled_spec)
    return json.dumps(pred.tolist())
