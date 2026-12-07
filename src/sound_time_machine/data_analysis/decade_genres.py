import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sound_time_machine.params import DATA_PATH

metadata_df = pd.read_csv(f"{DATA_PATH}/metadata.csv")

GENRE = 'genre_deezer'
DECADE = 'decade'
ARTIST = 'artist'


# Graphiques

BINS={
    GENRE:12,
    DECADE:10
}

def target_histogram(target=GENRE):
    plt.subplots(figsize=(16, 8))
    sns.histplot(data=metadata_df, x=target, hue=target,
                 bins=BINS[target], palette='rainbow')

def genres_decades_heatmap():
    table = genres_decades_table()
    plt.subplots(figsize=(12, 8))
    sns.heatmap(table, cmap='plasma')

VMAX={
    GENRE:0.2,
    DECADE:1
}

def target_correlation(target=GENRE):
    multi_target_artists = multitargets_artists(target)
    sns.heatmap(
        multi_target_artists.drop(columns=[f'nb_{target}']).corr(),
        cmap='plasma', vmax=VMAX[target]
        )

# Data

def decade_genre():
    decade_df = metadata_df[[DECADE, GENRE]].groupby([GENRE, DECADE]).size()
    decade_df = decade_df.reset_index()
    return decade_df.rename(columns={0:"count"})

def multitargets_artists(target=GENRE):
    artists_target_df= pd.crosstab(metadata_df[ARTIST], metadata_df[target])
    artists_target_df[f'nb_{target}'] = artists_target_df.replace(0, np.nan).count(axis=1)
    mask = artists_target_df[f'nb_{target}'] > 1
    return artists_target_df[mask]


# Markdown

def genres_decades_table():
    return pd.crosstab(metadata_df[DECADE], metadata_df[GENRE])

def multi_target_artists(target=GENRE):
    df = multitargets_artists(target)
    return df[f'nb_{target}'].value_counts()
