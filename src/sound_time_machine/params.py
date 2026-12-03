import os

DEEZER_ID = 'deezer_id'

TARGET_GENRES = [
    'Jazz/Blues',
    'Rap',
    'R&B/Soul',
    'Rock',
    'Pop',
    'Électro/Dance',
    'Reggae',
    'Folk/Country',
    'Latin',
    'Chanson/Variété',
    'Monde',
    'Autre',
]

TARGET = "genre_deezer"


BUCKET = os.environ.get("BUCKET")

METADATA = "../data/metadata.csv"
