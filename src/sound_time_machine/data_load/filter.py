import pandas as pd
from sound_time_machine.params import *

def filter_safe_genres(ids: list[str], genre=TARGET_GENRE):
    df = pd.read_csv(METADATA)
    safe_mask = df[TARGET_GENRE].isin(SAFE_GENRES)
    safe_df = df[safe_mask]
    mask_id = safe_df[DEEZER_ID].isin(ids)
    return list(safe_df[mask_id][DEEZER_ID])
