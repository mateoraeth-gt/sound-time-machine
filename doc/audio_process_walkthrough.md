# Audio Processing Walkthrough

Note d'intention : ce document a pour objectif d'expliquer, étape par étape, les principes fondamentaux et les connaissances de base en matière d'audio processing. Nous avons utilisé la bibliothèque Python « librosia » et nous nous sommes basés sur ses fonctions intégrées pour "process" nos fichiers mp3.

### Intro

#### 1/ Definitions

- <b><span style="color:red"> Un signal</span></b> est une variation d'une certaine grandeur au fil du temps.

- <b><span style="color:red"> Un son</span></b> est une vibration qui provoque une variation de la pression atmosphérique, laquelle atteint nos tympans et est perçue comme un « son ».

- <b><span style="color:red"> Un signal analogique </span></b> est un signal <b>continu</b> dans le temps, pouvant prendre une infinité de valeurs. Tous les sons « naturels » sont des signaux analogiques.

- <b><span style="color:red"> Un signal numérique </span></b> est un <b>signal discret</b> dans le temps, le plus souvent sous forme binaire (0 et 1).

![Signal analogique vs numérique](img/audio_process_signals.png)


#### 2/ Comment convertir des signaux analogiques en signaux numériques ?

Grâce à un <b>CAN, un Convertisseur Analogique Numerique</span></b>. Il procède en trois étapes:

- <b>L'échantillonage</b> (sampling), le signal analogique est prélevé à intervalles régulier définis par la fréquence d'échantillonage (ex: 44,1kHz pour un CD Audio). La fréquen ce d'échantillonage correspond au nombre de mesures prises par seconde.
- <b>La quantification</b>, on associe chaque mesure à une valeur approchée sur une échelle finie (résolution en bits)
- <b>Le codage</b>, les valeurs quantifiées sont converties en code binaire utilisable par un système numérique.

Un signal audio numérique permet la lecture du son sur toute sorte d'appareils (casques, enceinte, plateformes, etc...)

#### 3/ Le format mp3

- Le <b>format mp3</b> est un format de fichier audio numérique compréssé avec perte: il transforme un signal numérique brut (suite de nombres binaires issue d'un son numérisé) en un fichier beaucoup plus léger, tout en retirant des fréquences peu audibles pour l'oreille humaine. (+20kHz).


### Du format mp3 au spectrogramme - Fonctions Librosia

#### 1/ Du mp3 au signal

- La fonction <b>librosa.load</b> permet de retranscire un fichier audio en un numpy array représentant forme de série de points (floats) de mesure d'amplitude selon un sampling rate donné. Plus le sampling rate est élevé plus le nombre de points (samples) sera important.


```python
data, sr = librosa.load('/Users/nicolaspaulin/code/mateoraeth-gt/sound-time-machine/data/mp3/599530.mp3', sr=44100)
```

#### 2/ Du signal au spectogramme

Note: <b>La transformation de Fourier</b> est une formule mathématique qui permet de décomposer un signal en ses différentes fréquences et en l'amplitude de chacune d'entre elles.

- La fonction <b>librosa.stft</b> permet d'utiliser 'la transformation de Fourier rapide', un algorithme qui calcule efficacement la transformation de Fourier.
Le paramètre 'hop_length' correspond au nombre d'échantillons entre deux fenêtre consécutive (win_lenght).

```python
spec = np.abs(librosa.stft(y, hop_length=512))
```

![Transformation de Fourier rapide](img/FFT.png)




- La fonction <b>librosa.stft</b>
