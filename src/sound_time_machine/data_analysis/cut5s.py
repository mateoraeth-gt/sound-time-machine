import argparse
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SRC = Path("data/mp3")
DEFAULT_DST = Path("data/mp3_split_5s")

FILES = []

SR = 22050
SEG_SEC = 5
BITRATE = "192k"

USE_SF = "MP3" in sf.available_formats()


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
    tmp.replace(path)


def resolve(arg):
    p = Path(arg)
    if p.is_file():
        return p
    candidate = SRC / (arg if arg.lower().endswith(".mp3") else f"{arg}.mp3")
    return candidate if candidate.is_file() else None


def cut_file(p, dst, seg_sec=SEG_SEC, overwrite=False):
    seg_len = SR * seg_sec

    # nombre d'extraits complets (le reste est jeté)
    n = int(librosa.get_duration(path=p) // seg_sec)
    if n == 0:
        print(f"{p.name} : plus court que {seg_sec}s, ignoré")
        return []

    out_paths = [dst / f"{p.stem}_{seg_sec}s_{k}.mp3" for k in range(n)]
    if not overwrite and all(o.exists() for o in out_paths):
        print(f"{p.name} : déjà découpé (--force pour refaire)")
        return out_paths

    y, _ = librosa.load(p, sr=SR, mono=True)
    n = min(n, len(y) // seg_len)   # sécurité si la durée estimée est un peu trop longue
    out_paths = out_paths[:n]

    for k, out in enumerate(out_paths):
        write_mp3(out, y[k * seg_len:(k + 1) * seg_len], SR)

    reste = len(y) / SR - n * seg_sec
    print(f"{p.name} -> {n} extraits de {seg_sec}s dans {dst} (reste jeté : {reste:.1f}s)")
    return out_paths


def main():
    parser = argparse.ArgumentParser(description="Découpe des mp3 en extraits de durée fixe.")
    parser.add_argument("files", nargs="*", help="chemin(s) de mp3 ou id(s) de morceau")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--sec", type=int, default=SEG_SEC, help="durée d'un extrait en secondes")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    files = args.files or FILES
    if not files:
        parser.error("aucun fichier : passe-en en argument ou remplis FILES dans le code")

    args.dst.mkdir(parents=True, exist_ok=True)

    errors = []
    for arg in files:
        p = resolve(arg)
        if p is None:
            print(f"Introuvable : {arg}")
            errors.append(arg)
            continue
        try:
            cut_file(p, args.dst, seg_sec=args.sec, overwrite=args.force)
        except Exception as e:
            print(f"Erreur sur {p.name}: {e}")
            errors.append(arg)

    if errors:
        print("En erreur :", errors)
        sys.exit(1)


if __name__ == "__main__":
    main()
