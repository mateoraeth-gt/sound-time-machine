import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data_prefix = '../../data'

metadata_df = pd.read_csv(f"{data_prefix}/metadata.csv")

GENRE = 'genre_deezer'
DECADE = 'decade'
NB_GENRES = 'nb_genres'
ARTIST = 'artist'

# Graphiques

def genres_histogram():
    plt.subplots(figsize=(16, 8))
    sns.histplot(data=metadata_df, x=GENRE, hue=GENRE)

def genres_decades_heatmap():
    table = genres_decades_table()
    plt.subplots(figsize=(12, 8))
    sns.heatmap(table, cmap='plasma')

def genres_correlation():
    multi_genre_artists = multigenres_artists()
    sns.heatmap(multi_genre_artists.drop(columns=['NB_GENRES']).corr(), cmap='plasma', vmax=0.2)

# Data

def decade():
    decade_df = metadata_df[[DECADE, GENRE]].groupby([GENRE, DECADE]).size()
    decade_df = decade_df.reset_index()
    return decade_df.rename(columns={0:"count"})

def multigenres_artists():
    artists_genre_df= pd.crosstab(metadata_df['ARTIST'], metadata_df['genre_deezer'])
    artists_genre_df['NB_GENRES'] = artists_genre_df.replace(0, np.nan).count(axis=1)
    mask = artists_genre_df['NB_GENRES'] > 1
    return artists_genre_df[mask]

# Markdown

def genres_decades_table():
    return pd.crosstab(metadata_df[DECADE], metadata_df[GENRE])

def multi_genres_artists():
    multi_genre_artists = multigenres_artists()
    return multi_genre_artists['NB_GENRES'].value_counts()
