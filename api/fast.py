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
from sound_time_machine.params import TARGET_GENRES, MODEL_PATH, BUCKET, MP3, TARGET_DECADES

BLOB_NAME = "model/genre/CNN-model.joblib.joblib"
SAVE_DIR = Path("/tmp/uploads")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# FastAPI instance
app = FastAPI()

# Load Model from Bucket

local_path_genre = "./model/genre/cnn_5s_v2_mateo.joblib"
local_path_decade = "./model/decade/cnn_model_5s_aline_two_cat_batch_14.joblib"

download_blob(
    bucket_name=BUCKET,
    source_blob_name=BLOB_NAME,
    destination_file_name=str(local_path_genre),
)

app.state.model_genre = joblib.load(local_path_genre)
app.state.model_decade = joblib.load(local_path_decade)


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

@app.get("/predict")
def predict_genre(path: str):
    """Fonction de prediction à partir d'un mp3 local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples, input="mp3")
    scaled_spec = expand_dims(music_mel_spec, 3)

    pred = predict(model=app.state.model_genre, data=scaled_spec)
    dict_res = dict(zip(TARGET_GENRES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res


# Predict endpoint getting mp3 files
@app.post("/predict_from_mp3_files")
async def get_mp3(mp3: UploadFile = File(...)):
    file_path = SAVE_DIR / mp3.filename
    with open(file_path, "wb") as f:
        f.write(await mp3.read())
    return predict_genre(str(file_path))

# Predict decade from mp3 files

@app.get("/predict_decade")
def predict_decade(path: str):
    """Fonction de prediction à partir d'un test local"""
    samples = [librosa.load(path)[0]]

    music_mel_spec = features_encoding(samples, input="mp3")
    scaled_spec = expand_dims(music_mel_spec, 3)

    pred = predict(model=app.state.model_decade, data=scaled_spec)
    dict_res = dict(zip(TARGET_DECADES, pred.flatten().tolist()))
    dict_res = dict((sorted(dict_res.items(), key=lambda item: item[1], reverse=True)))
    return dict_res

@app.post("/predict_decade_from_mp3_files")
async def get_mp3(mp3: UploadFile = File(...)):
    file_path = SAVE_DIR / mp3.filename
    with open(file_path, "wb") as f:
        f.write(await mp3.read())
    return predict_decade(str(file_path))
