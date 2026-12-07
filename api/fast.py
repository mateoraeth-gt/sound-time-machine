"""
FastAPI application for serving our sound machine model.
"""

import os
import json
from fastapi import FastAPI
import librosa
import joblib
import numpy as np

from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.predict.predict import load_data, load_model, predict, predict_dataFrame
from keras.ops import expand_dims
from sound_time_machine.model_training.registery import get_absolute_model_path, get_full_model_path, download_blob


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

BLOB_NAME = "model/genre/CNN-model.joblib.joblib"
BUCKET = os.environ.get("BUCKET")


# FastAPI instance
app = FastAPI()

# Load Model from Bucket

local_path = "./model/genre/CNN-model-gcs.joblib"

download_blob(
    bucket_name=BUCKET,
    source_blob_name=BLOB_NAME,
    destination_file_name=str(local_path),
)

app.state.model = joblib.load(local_path)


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

@app.get("/predict_from_mp3")
def predict_api_mp3(path: str):
    """Fonction de prediction à partir d'un test local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples)
    scaled_spec = expand_dims(music_mel_spec, 3)

    pred = predict(model=app.state.model, data=scaled_spec)
    dict_res = dict(zip(TARGET_GENRES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res
