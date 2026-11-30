import pandas as pd
import numpy as np


d_id = 'deezer_id'

data_prefix = "../data"

local_ids = pd.read_csv(f"{data_prefix}/mini_ids.csv")[d_id].to_list()

def load_target(ids, target ='genre_deezer'):
    ''' load the feature csv with relevant targets from the metadata csv'''
    df = pd.read_csv(f"{data_prefix}/metadata.csv")
    mask = df[d_id].isin(ids)
    return df[mask][[target]]



def load_spectrograms(size=10, start=0):
    return np.array([
        np.load(f'{data_prefix}/melspec/{id}.npy')
        for id in local_ids[start:start+size]
    ])

def load_data(size=10, start=0, target ='genre_deezer', from_local=True):
    f'''load {size} X, y elements from the data, with y the specified {target}'''
    if from_local:
        specs = load_spectrograms(size, start)
        df = load_target(local_ids[start:start+size], target)

        return specs, df
