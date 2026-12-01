import os
import io
from google.cloud import storage
from mutagen.mp3 import MP3

BUCKET_NAME = os.environ.get("BUCKET")


def get_file(deezer_id="3088649"):

    storage_filename = f"mp3/{deezer_id}.mp3"

    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(storage_filename)

    mp3_bytes = blob.download_as_bytes()
    audio = MP3(io.BytesIO(mp3_bytes))

    return audio

print (get_file().info)
