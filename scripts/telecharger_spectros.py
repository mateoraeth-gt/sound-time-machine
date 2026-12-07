import pandas as pd
import joblib

from sound_time_machine.data_load.cloud import download_blob, list_blobs
from sound_time_machine.params import *

metadata_df = pd.read_csv(f'{DATA_PATH}/metadata.csv')
valid_ids = [id for id in metadata_df[DEEZER_ID] if id not in MISSING_IDS]
# joblib.dump(valid_ids, f'{MODEL_PATH}/genre/model_baseline_model_test_ids.joblib')

for id in valid_ids:
    download_blob(
        bucket_name=BUCKET,
        source_blob_name=f'melspec/{id}.npy',
        destination_file_name=f'{DATA_PATH}/melspec_all/{id}.npy'
    )
