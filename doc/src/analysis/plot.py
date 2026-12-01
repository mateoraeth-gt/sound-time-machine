import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data_prefix = '../../data'

metadata_df = pd.read_csv(f"{data_prefix}/metadata.csv")

GENRE = 'genre_deezer'
DECADE = 'decade'

# Graphiques

def genres_histogram():
    plt.subplots(figsize=(16, 8))
    sns.histplot(data=metadata_df, x=GENRE, hue=GENRE)

def genres_decades_violin():
    sns.catplot(
        data=metadata_df,
        x="decade", y="genre_deezer", hue="genre_deezer",
        kind="violin", inner=None,
        )

def genres_decades_heatmap():
    table = genres_decades_table()
    plt.subplots(figsize=(12, 8))
    sns.heatmap(table, cmap='plasma')

# Data

def decade():
    decade_df = metadata_df[[DECADE, GENRE]].groupby([GENRE, DECADE]).size()
    decade_df = decade_df.reset_index()
    return decade_df.rename(columns={0:"count"})

# Markdown

def genres_decades_table():
    return pd.crosstab(metadata_df[DECADE], metadata_df[GENRE])
