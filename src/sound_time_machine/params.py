import os
from tensorflow.data import AUTOTUNE

DEEZER_ID = 'deezer_id'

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

SAFE_GENRES = [genre for genre in TARGET_GENRES if genre not in ['Autre', 'Monde']]

TARGET_GENRE = "genre_deezer"
TARGET_DECADE = "decade"
TARGET_YEAR = "year"

TARGET = TARGET_GENRE



BUCKET = os.environ.get("BUCKET")

# Targets

METADATA = "../data/metadata.csv"
MISSING_IDS = [
    '4298192',
    '61405980',
    '61405988',
    '127737977',
    '143462350',
    '143462352',
    '143462360',
    '143462362',
    '143462366',
    '143534972',
    '461904232'
    ]

# Inputs
## MP3
SPECTROGRAM = 'spectrogram'

DEFAULT_SAMPLING_RATE = 22050

#"" Spectogramm

HOP_LENGTH = 512
N_FFT = 2048

# Training
AUTOTUNE = AUTOTUNE
BATCH_SIZE = 8

# Strategy
BASIC = "basic"
