# Sound Time Machine

## dataset

- 21,903 morceaux (1932–2026), 9,020 artistes.<br>
- Audio analysé (descripteurs + mel-spectrogramme) : 21,891 morceaux.<br>
- MP3 30s : 21,892.<br>
- Poids total : 16.59 Go.

## Fichiers
- `metadata.csv` : une ligne par morceau (clé `deezer_id`).<br>
  Targets : `year` / `decade` (régression / classification), `genre_label` (12 familles), `discogs_styles` (sous-genres, séparés par `|`).<br>
  Colonnes `has_audio_features`, `has_melspec`, `has_mp3` pour filtrer.

- `features.csv` : 133 descripteurs audio calculés sur 30s (MFCC, chroma, contraste spectral, brillance, énergie RMS,
  tempo…), clé `deezer_id`.

- `melspec/<deezer_id>.npy` : mel-spectrogramme log (dB) 128 bandes x ~1 300 trames, float16, sr 22 050 Hz, 30s.
  `np.load(path).astype("float32")`.

- `mp3/<deezer_id>.mp3` : extrait officiel Deezer de 30s (pour les modèles pré-entraînés qui veulent le son brut).

- `sample_links.csv` : 444 liens de samples (`src_deezer_id` = morceau samplé, `dst_deezer_id` = morceau qui sample), source MusicBrainz et/ou WhoSampled.

## Data Analysis
- sur [genre](doc/genre.md)
- sur [décennie](doc/decade.md)
