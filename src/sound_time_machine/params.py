import os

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

TARGET = "genre_deezer"


BUCKET = os.environ.get("BUCKET")

METADATA = "../data/metadata.csv"
