"""
FastAPI application for serving our sound machine model.
"""

import tempfile
from typing import Literal

import joblib
import librosa
from fastapi import FastAPI, File, UploadFile
from keras.ops import expand_dims

from sound_time_machine.data_load.cloud import download_blob
from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.params import BUCKET, MP3, SAFE_DECADES, TARGET_GENRES
from sound_time_machine.predict.predict import aggregate_predictions, predict


# Modèles disponibles : fichier dans le bucket et étiquettes associées
MODELS = {
    "genre": {"blob": "model/genre/cnn_5s_v2_mateo.joblib", "labels": TARGET_GENRES},
    "decade": {"blob": "model/decade/cnn_5s_safe_cat_decades_final.joblib", "labels": SAFE_DECADES},
}

# Téléchargement et chargement de chaque modèle au démarrage
for name, config in MODELS.items():
    local_path = f"/tmp/{name}.joblib"
    download_blob(bucket_name=BUCKET, source_blob_name=config["blob"], destination_file_name=local_path)
    config["model"] = joblib.load(local_path)

app = FastAPI()


@app.get("/")
def root():
    """Root endpoint returning a greeting."""
    return {"greeting": "hello", "models": list(MODELS)}


@app.post("/predict/{target}")
async def predict_from_samples(target: Literal["genre", "decade"], samples: list[UploadFile] = File(...)):
    """Prédit le genre ou la décennie à partir d'un ou plusieurs extraits de 5 s."""
    signals = []
    for sample in samples:
        with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
            tmp.write(await sample.read())
            tmp.flush()
            signal = librosa.load(tmp.name)[0]
        signals.append(signal)

    # Encoding
    spectrograms = features_encoding(signals, input=MP3)
    spectrograms = expand_dims(spectrograms, 3)

    # Prédictions du modèle
    preds = predict(model=MODELS[target]["model"], data=spectrograms)
    final_pred = aggregate_predictions(preds, strategy="vote")

    # Format Json pour API
    scores = dict(zip(MODELS[target]["labels"], final_pred.tolist()))
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
