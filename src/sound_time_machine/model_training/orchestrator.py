from sound_time_machine.data_preprocessing.preprocessing import feature_target_from
from sound_time_machine.model_training.model import model_fit, initialize_first_model
from sound_time_machine.params import *

import joblib
import pandas as pd

metadata_df = pd.read_csv('../data/metadata.csv')

batch_size = 4
length = len(metadata_df)
max = int(length * 0.7)
dump_frequency = 50

model_path = '../model/baseline_1_full_epoch.joblib'

model = initialize_first_model()
for i in range(int(max/batch_size)):
    if i % dump_frequency == 0:
        joblib.dump(model, model_path)
    ids = metadata_df[DEEZER_ID][i*8:(i+1)*8]
    X, y = feature_target_from(ids)
    model_fit(model, X, y)

joblib.dump(model, model_path)
