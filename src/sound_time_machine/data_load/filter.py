import pandas as pd
from sound_time_machine.params import *

def filter_safe_genres(ids: list[str], genre=TARGET_GENRE):
    df = pd.read_csv(METADATA)
    safe_mask = df[TARGET_GENRE].isin(SAFE_GENRES)
    safe_df = df[safe_mask]
    mask_id = safe_df[DEEZER_ID].isin(ids)
    return list(safe_df[mask_id][DEEZER_ID])

def generate_balanced_train_test(ids=[], *, nb_test=1, targets=SAFE_GENRES, train_test_radio = 3):
    metadata_df = pd.read_csv(METADATA)[[TARGET_GENRE, DEEZER_ID]].sample(frac=0.8)
    if len(ids):
        metadata_df = metadata_df[metadata_df[DEEZER_ID].isin(ids)]
    trains, tests = [], []
    for target in targets:
        mask = metadata_df[TARGET_GENRE] == target
        last_train_id=train_test_radio*nb_test
        last_test_id=train_test_radio*nb_test + nb_test
        trains.append(metadata_df[mask][:last_train_id][DEEZER_ID].to_list())
        tests.append(metadata_df[mask][last_train_id:last_test_id][DEEZER_ID].to_list())
    return [x for train in trains for x in train], [x for test in tests for x in test]
