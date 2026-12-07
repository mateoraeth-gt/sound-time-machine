import re
import pandas as pd
from sound_time_machine.params import DATA_PATH

df = pd.read_csv(f"{DATA_PATH}/metadata.csv")

# Motifs (la casse est ignorée avec flags=re.I)
REMASTER  = r"re-?master"                                   # remaster, remastered, re-master...
REEDITION = r"deluxe|anniversary|expanded|reissue"
COMPIL    = r"best of|greatest hits|very best|anthology|essential|collection|\bhits\b|\bgold\b|the singles|ultimate"
# année collée à "remaster" : "2011 Remaster" ou "Remastered 2004"
ANNEE     = r"((?:19|20)\d{2})(?:\s+\w+){0,2}?\s*re-?master|re-?master\w*(?:\s+\w+){0,2}?\s+((?:19|20)\d{2})"

# titre + album dans un seul texte : une seule passe au lieu de deux
texte = df["title"].fillna("") + " | " + df["album_title"].fillna("")

def contient(pattern):
    return texte.str.contains(pattern, flags=re.I, regex=True)

df["is_remaster"]   = contient(REMASTER)
df["is_reedition"]  = contient(REEDITION)
df["is_compilation"] = contient(COMPIL)

# année du remaster : le groupe 0 = année avant "remaster", le groupe 1 = année après
m = texte.str.extract(ANNEE, flags=re.I)
df["annee_remaster"] = pd.to_numeric(m[0].fillna(m[1])).astype("Int64")

print(df[["is_remaster", "is_reedition", "is_compilation"]].sum())
print("Remasters avec année :", df["annee_remaster"].notna().sum())
