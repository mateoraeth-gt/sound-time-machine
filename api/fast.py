"""
FastAPI application for serving our sound machine model.
"""

import os
import pandas as pd
import librosa
import json
from fastapi import FastAPI


from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.predict.predict import load_model, predict, predict_dataFrame
from keras.ops import expand_dims

MODEL_PATH = 'model/baseline_model.joblib'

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

# Predict endpoint
@app.get("/predict")
def predict_api(mp3_path: str):
    """Fonction de prediction à partir d'un mp3"""
    signal = [librosa.load(mp3_path)[0]]
    music_mel_spec = features_encoding(signal)
    scaled_spec = expand_dims(music_mel_spec, 3)

    model = load_model()
    pred = predict(model=model, data=scaled_spec)
    return json.dumps(pred.tolist())
