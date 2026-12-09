import os
from tensorflow.data import AUTOTUNE
from pathlib import Path

DEEZER_ID = 'deezer_id'

# Path to src folder
PROJECT_PATH = Path(__file__).resolve().parent.parent

# Paths to project upper folders
MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "model"
DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data"

# Paths to data sub-folders
DATA_MP3_PATH = DATA_PATH / "mp3"
# DATA_MEL_SPEC_PATH = DATA_PATH / "melspec"
DATA_MEL_SPEC_PATH = DATA_PATH / "melspec_5s"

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

TARGET_DECADES = [1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
# TARGET_DECADES = [1970, 2020]

SAFE_GENRES = [genre for genre in TARGET_GENRES if genre not in ['Autre', 'Monde']]
SAFE_DECADES = [decade for decade in TARGET_DECADES if decade not in [1930, 1940, 1950]]

TARGET_GENRE = "genre_deezer"
TARGET_DECADE = "decade"
TARGET_YEAR = "year"

TARGET = TARGET_GENRE



BUCKET = os.environ.get("BUCKET")

# Targets

METADATA = f"{DATA_PATH}/metadata.csv"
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
MP3 = "mp3"
SPECTROGRAM = 'spectrogram'

DEFAULT_SAMPLING_RATE = 22050

#"" Spectogramm

HOP_LENGTH = 512
N_FFT = 2048

## Forme des spectrogrammes en entrée du modèle
INPUT_SHAPE_30S = (128, 1292, 1)    # morceau entier, 30 s (data/melspec)
INPUT_SHAPE_5S = (128, 216, 1)      # extrait de 5 s (data/melspec_5s)

INPUT_SHAPE = INPUT_SHAPE_5S       # celle utilisée par défaut

# Training
AUTOTUNE = AUTOTUNE
BATCH_SIZE = 8

# Split Strategy
BASIC = "basic"

# Aggregation in predict strategy
MEAN = "mean"
VOTE = "vote"
