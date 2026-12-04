from pathlib import Path
import subprocess
import librosa
import numpy as np
import soundfile as sf

# À lancer depuis la racine du projet : python split.py
SRC = Path("data/mp3")
DST = Path("data/mp3_split6_all")
DST.mkdir(parents=True, exist_ok=True)

SR = 22050
N_PARTS = 6
BITRATE = "192k"

# libsndfile >= 1.1 sait écrire du mp3 ; sinon on passe par ffmpeg
USE_SF = "MP3" in sf.available_formats()
print("Encodage via", "soundfile" if USE_SF else "ffmpeg")


def write_mp3(path, y, sr):
    tmp = path.with_name(path.stem + ".tmp.mp3")
    if USE_SF:
        sf.write(tmp, y, sr, format="MP3")
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
             "-b:a", BITRATE, str(tmp)],
            input=y.astype(np.float32).tobytes(), check=True,
        )
    tmp.replace(path)   # renommage atomique : un .mp3 final est toujours complet


def main():
    # nettoie d'éventuels fichiers temporaires restés après une interruption
    for f in DST.glob("*.tmp.mp3"):
        f.unlink()

    paths = sorted(p for p in SRC.iterdir() if p.suffix.lower() == ".mp3")
    total = len(paths)
    print(f"{total} fichiers trouvés dans {SRC.resolve()}")
    if total == 0:
        return

    errors = []
    skipped = 0

    for n, p in enumerate(paths, start=1):
        # reprise : saute les fichiers dont les 6 parties existent déjà
        if all((DST / f"{p.stem}_{N_PARTS}_{k}.mp3").exists() for k in range(N_PARTS)):
            skipped += 1
            continue

        try:
            y, sr = librosa.load(p, sr=SR, mono=True)
        except Exception as e:
            print(f"Erreur sur {p.name}: {e}")
            errors.append(p.name)
            continue

        part_len = len(y) // N_PARTS
        for k in range(N_PARTS):
            part = y[k * part_len:(k + 1) * part_len]
            write_mp3(DST / f"{p.stem}_{N_PARTS}_{k}.mp3", part, sr)

        if n % 100 == 0:
            print(f"{n}/{total} traités ({skipped} déjà faits)", flush=True)

    print("Terminé")
    print(f"{skipped} déjà faits, {len(errors)} en erreur")
    if errors:
        print("Fichiers en erreur :", errors[:20])

    created = [f for f in DST.glob("*.mp3") if ".tmp" not in f.name]
    print(f"{len(created)} fichiers dans {DST.resolve()}")


if __name__ == "__main__":
    main()
