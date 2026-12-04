"""
FastAPI application for serving our sound machine model.
"""

import os
import json
from fastapi import FastAPI


from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.predict.predict import load_data, load_model, predict, predict_dataFrame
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
#@app.get("/predict")
#def predict_api(test: str):
    """Fonction de prediction à partir d'un test"""
    new_data_X, new_data_y = load_data(size=1, start=502)
    music_mel_spec = features_encoding(new_data_X)
    scaled_spec = expand_dims(music_mel_spec, 3)

    model = load_model()
    pred = predict(model=model, data=scaled_spec)
    return json.dumps(pred.tolist())
