import pandas as pd
from sound_time_machine.params import *


def consolidate_line(line):
    for genre in ['genre_deezer', 'genre_label', 'genre_family']:
        if line[genre] in TARGET_GENRES:
            return line[genre]
    return line['genre_deezer']

def consolidate_genre(data='metadata.csv'):
    df = pd.read_csv(f'{DATA_PATH}/{data}')
    df['genre_consolidated'] = df.apply(consolidate_line, axis=1)
    return df
