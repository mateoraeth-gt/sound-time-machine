import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data_prefix = '../data'

metadata_df = pd.read_csv(f"{data_prefix}/metadata.csv")

GENRE = 'genre_deezer'
DECADE = 'decade'
ARTIST = 'artist'


# Graphiques

BINS={
    GENRE:12,
    DECADE:10
}

def feature_histogram(feature=GENRE):
    plt.subplots(figsize=(16, 8))
    sns.histplot(data=metadata_df, x=feature, hue=feature,
                 bins=BINS[feature], palette='rainbow')

def genres_decades_heatmap():
    table = genres_decades_table()
    plt.subplots(figsize=(12, 8))
    sns.heatmap(table, cmap='plasma')

VMAX={
    GENRE:0.2,
    DECADE:1
}

def feature_correlation(feature=GENRE):
    multi_feature_artists = multifeatures_artists(feature)
    sns.heatmap(
        multi_feature_artists.drop(columns=[f'nb_{feature}']).corr(),
        cmap='plasma', vmax=VMAX[feature]
        )

# Data

def decade_genre():
    decade_df = metadata_df[[DECADE, GENRE]].groupby([GENRE, DECADE]).size()
    decade_df = decade_df.reset_index()
    return decade_df.rename(columns={0:"count"})

def multifeatures_artists(feature=GENRE):
    artists_feature_df= pd.crosstab(metadata_df[ARTIST], metadata_df[feature])
    artists_feature_df[f'nb_{feature}'] = artists_feature_df.replace(0, np.nan).count(axis=1)
    mask = artists_feature_df[f'nb_{feature}'] > 1
    return artists_feature_df[mask]


# Markdown

def genres_decades_table():
    return pd.crosstab(metadata_df[DECADE], metadata_df[GENRE])

def multi_feature_artists(feature=GENRE):
    df = multifeatures_artists(feature)
    return df[f'nb_{feature}'].value_counts()
