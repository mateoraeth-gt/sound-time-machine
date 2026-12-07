import pandas as pd
from sound_time_machine.params import DATA_PATH

IDS_TO_REMOVE = {
    "4298192", "61405980", "61405988", "127737977", "143462350",
    "143462352", "143462360", "143462362", "143462366",
    "143534972", "461904232",
}


def remove_ids(path, ids, id_col="deezer_id"):
    meta = pd.read_csv(path, dtype={id_col: str})
    meta[~meta[id_col].isin(ids)].to_csv(f'{path}_clean_csv', index=False)

remove_ids(f"{DATA_PATH}/metadata", IDS_TO_REMOVE)
