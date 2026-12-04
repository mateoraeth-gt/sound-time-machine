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
- sur [sampling rate](doc/sampling_rate.md)


## Thoughts and Key Decisions

### RAM choices
Constat: on our subset of 603 mp3 files loaded with a sampling rate of 44100 we saw they have maximum frequence of ... . For RAM/CPU usage saving we could fix the sampling rate to 2x this max frequence. because of the Niquist Theorem this will ensure to get all the sound information.
In order to decrease images size and so model training time RAM/CPU usage, for now, we decide to fix the sampling rate to 22050.

### Data augmentation
If we spllit each 5 seconds of a mp3 file. we consider to not take th 5 fist seconds which can be a intro of a music no representative of the global sound (we thought of RAP music for example which often start with classical instrumental)
