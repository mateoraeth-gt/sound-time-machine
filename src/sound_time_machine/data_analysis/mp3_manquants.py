import shutil
from pathlib import Path
import pandas as pd

IDS_TO_REMOVE = {
    "4298192", "61405980", "61405988", "127737977", "143462350",
    "143462352", "143462360", "143462362", "143462366",
    "143534972", "461904232",
}
ID_COL = "deezer_id"
PATH = Path("../data/metadata.csv")


def remove_ids(path: Path, ids: set, id_col: str = ID_COL, backup: bool = True) -> None:
    """Retire de `path` les lignes dont l'id est dans `ids` et réécrit le même fichier."""
    if not path.exists():
        print(f"{path.resolve()} introuvable")
        return

    meta = pd.read_csv(path, dtype={id_col: str})
    if id_col not in meta.columns:
        print(f"Colonne '{id_col}' absente. Colonnes : {meta.columns.tolist()}")
        return

    mask = meta[id_col].str.strip().isin(ids)
    print(f"{path.name}: {mask.sum()} lignes retirées sur {len(meta)}")
    if mask.sum() == 0:
        return

    if backup:
        shutil.copy(path, Path("/tmp") / f"{path.stem}_avant_nettoyage.csv")

    meta[~mask].to_csv(path, index=False)
    print(f"  -> {len(meta) - mask.sum()} lignes conservées")


remove_ids(PATH, IDS_TO_REMOVE)
