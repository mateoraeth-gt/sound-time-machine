"""
FastAPI application for serving our sound machine model.
"""

import tempfile
from typing import Literal

import joblib
import librosa
from fastapi import FastAPI, File, UploadFile
from keras.ops import expand_dims
import numpy as np

from sound_time_machine.data_load.cloud import download_blob
from sound_time_machine.data_preprocessing.preprocessing import features_encoding
from sound_time_machine.params import BUCKET, MP3, SAFE_DECADES, TARGET_GENRES
from sound_time_machine.predict.predict import aggregate_predictions, predict
from sound_time_machine.data_preprocessing.preprocessing import signal_to_mel_spectrogram


# Dictionnaire avec le choix des modèles
MODELS = {
    "genre": {"blob": "model/genre/cnn_5s_v3_mateo.joblib", "labels": TARGET_GENRES},
    "decade": {"blob": "model/decade/cnn_5s_safe_cat_decades_2200_20ep_32bs_final.joblib", "labels": SAFE_DECADES},
}

def prepare_spectrograms_std(signals_5s: list) -> np.ndarray:
        specs = np.array([signal_to_mel_spectrogram(x) for x in signals_5s], dtype=np.float32)

    # Normalisation par échantillon (mean=0, std=1)
        mean = np.mean(specs, axis=(1, 2), keepdims=True)
        std = np.std(specs, axis=(1, 2), keepdims=True) + 1e-8
        specs_scaled = (specs - mean) / std

        return np.expand_dims(specs_scaled, axis=-1)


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


#End point pour genre et decade
@app.post("/predict/{target}")
async def predict_from_samples(target: Literal["genre", "decade"], samples: list[UploadFile] = File(...)):
    """Prédit le genre ou la décennie à partir d'un ou plusieurs extraits de 5 s."""
    signals = []
    sample_len = 5 * 22050 # 5 secondes

    # Stocker les fichiers et les load avec librosa

    for sample in samples:
        with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
            tmp.write(await sample.read())
            tmp.flush()
            signal = librosa.load(tmp.name, sr=22050)[0]

        # Si extrait de moins de 5sec -> alors on pad avec des 0
        if len(signal) < sample_len:
            signal = librosa.util.fix_length(signal, size=sample_len)

        # Découpage en cut consécutifs de 5 s
        for start in range(0, len(signal) - sample_len + 1, sample_len):
            signals.append(signal[start:start + sample_len])

    # Encoding des cut

    if target == "genre":
        spectrograms = features_encoding(signals, input=MP3)
        spectrograms = expand_dims(spectrograms, 3)

    else:
        spectrograms = prepare_spectrograms_std(signals)

    # Prédictions du modèle
    preds = predict(model=MODELS[target]["model"], data=spectrograms)
    final_pred = aggregate_predictions(preds, strategy="mean")

    # Format Json pour API
    scores = dict(zip(MODELS[target]["labels"], final_pred.tolist()))
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
