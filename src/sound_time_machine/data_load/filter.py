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


def get_available_ids(mp3_folder: str) -> list[str]:
    folder = Path(mp3_folder)
    # Récupère le nom de chaque fichier .mp3 sans son extension
    res = [int(file.stem) for file in folder.glob("*.mp3")]
    return res


def generate_balanced_train_test2(nb_ids=200, *, nb_test=1, targets=SAFE_GENRES, train_test_radio = 3):
    """pour un ratio 3 vs 1 de trin test mettre:
    train_test_radio = 3
    nb_test=1
    """
    dtf_metadata = pd.read_csv(METADATA)

    # ids available in local
    available_ids = get_available_ids(DATA_MP3_PATH)

    dtf_filtered = dtf_metadata[dtf_metadata[DEEZER_ID].isin(available_ids)]
    print("!!!!!!!!!!!!!!!!!!!!!!")
    print(dtf_filtered["decade"].unique().tolist())
    print(dtf_filtered["decade"].value_counts())

    NB_EACH_CAT_HEAD = int(nb_ids * (train_test_radio - nb_test) / train_test_radio)
    NB_EACH_CAT_TAIL = int(nb_ids * (nb_test) / train_test_radio)

    two_cat = targets# [2000, 1960]
    target = "decade"

    dtf_cat_1 = dtf_filtered[dtf_filtered[target] == two_cat[0]].head(NB_EACH_CAT_HEAD)
    dtf_cat_2 = dtf_filtered[dtf_filtered[target] == two_cat[1]].head(NB_EACH_CAT_HEAD)

    dtf_2_cat = pd.concat([dtf_cat_1, dtf_cat_2]).reset_index(drop=True)
    x_train_ids = dtf_2_cat[DEEZER_ID].unique().tolist()

    dtf_cat_1 = dtf_filtered[dtf_filtered[target] == two_cat[0]].tail(NB_EACH_CAT_TAIL)
    dtf_cat_2 = dtf_filtered[dtf_filtered[target] == two_cat[1]].tail(NB_EACH_CAT_TAIL)
    dtf_2_cat = pd.concat([dtf_cat_1, dtf_cat_2]).reset_index(drop=True)
    x_test_ids = dtf_2_cat[DEEZER_ID].unique().tolist()
    return x_train_ids, x_test_ids


def get_train_ids_from_local(count : int = 500, *, categories=SAFE_GENRES, target=TARGET_DECADE):
    """Get a list of ids from the metadata csv, filtered by the categories and the available ids in local"""
    dtf_metadata = pd.read_csv(METADATA)

    # ids available in local
    available_ids = get_available_ids(DATA_MP3_PATH)

    # Filter the metadata dataframe to only include rows with available ids and the specified categories
    mask = dtf_metadata[DEEZER_ID].isin(available_ids)
    dtf_filtered = dtf_metadata[mask]

    # Filter the dataframe to only include rows with the specified categories
    mask = dtf_filtered[target].isin(categories)
    dtf_filtered = dtf_filtered[mask]

    print(f"Found {len(dtf_filtered)} ids for categories {categories} in local data")

    ids = dtf_filtered[DEEZER_ID].sample(n=count, random_state=42).tolist()

    # Note:
    # Que fait sample si on a moins de count ids disponibles ? il renvoie tous les ids disponibles, donc c'est ok
    # Est ce il renvoie moins d'ids du coup ? Oui, il renvoie les ids disponibles

    print(f"Found {len(ids)} ids for categories {categories} in local data")
    return ids
