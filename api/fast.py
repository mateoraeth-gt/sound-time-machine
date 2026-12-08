"""
FastAPI application for serving our sound machine model.
"""

import os
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
import librosa
import joblib
import numpy as np

from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.predict.predict import load_data, load_model, predict, predict_dataFrame
from keras.ops import expand_dims
from sound_time_machine.model_training.registery import download_blob
from sound_time_machine.params import TARGET_GENRES, MODEL_PATH, BUCKET

BLOB_NAME = "model/genre/CNN-model.joblib.joblib"
SAVE_DIR = Path("/tmp/uploads")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# FastAPI instance
app = FastAPI()

# Load Model from Bucket

genre_model_path = "./model/genre/CNN-model-gcs.joblib"
decade_model_path = "./model/decade/cnn_model_5s_aline_two_cat_batch_14.joblib"

download_blob(
    bucket_name=BUCKET,
    source_blob_name=BLOB_NAME,
    destination_file_name=str(genre_model_path),
)

download_blob(
    bucket_name=BUCKET,
    source_blob_name=BLOB_NAME,
    destination_file_name=str(decade_model_path),
)


app.state.model_genre = joblib.load(genre_model_path)
app.state.model_decade = joblib.load(decade_model_path)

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

@app.get("/predict_genre")
def predict_api_mp3(path: str):
    """Fonction de prediction à partir d'un test local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples)
    scaled_spec = expand_dims(music_mel_spec, 3)

    pred = predict(model=app.state.model_genre, data=scaled_spec)
    dict_res = dict(zip(TARGET_GENRES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res

@app.get("/predict_decade")
def predict_api_mp3(path: str):
    """Fonction de prediction à partir d'un test local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples)
    scaled_spec = expand_dims(music_mel_spec, 3)

    pred = predict(model=app.state.model_decade, data=scaled_spec)
    dict_res = dict(zip(TARGET_GENRES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res


# Predict endpoint getting mp3 files
@app.post("/predict_from_mp3_files")
async def get_mp3(mp3: UploadFile = File(...)):
    file_path = SAVE_DIR / mp3.filename
    with open(file_path, "wb") as f:
        f.write(await mp3.read())
    return predict_api_mp3(str(file_path))
