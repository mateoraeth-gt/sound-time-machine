# Audio Processing Walkthrough

Note d'intention : ce document a pour objectif d'expliquer, étape par étape, les principes fondamentaux et les connaissances de base en matière d'audio processing. Nous avons utilisé la bibliothèque Python « librosia » et nous nous sommes basés sur ses fonctions intégrées pour "process" nos fichiers mp3.

### Du format MP3 aux signaux sous forme d'ondes

#### 1/ Definitions

- <b><span style="color:red"> Un signal</span></b> est une variation d'une certaine grandeur au fil du temps.

- <b><span style="color:red"> Un son</span></b> est une vibration qui provoque une variation de la pression atmosphérique, laquelle atteint nos tympans et est perçue comme un « son ».

- <b><span style="color:red"> Un signal analogique </span></b> est un signal <b>continu</b> dans le temps, pouvant prendre une infinité de valeurs. Tous les sons « naturels » sont des signaux analogiques.

- <b><span style="color:red"> Un signal numérique </span></b> est un <b>signal discret</b> dans le temps, le plus souvent sous forme binaire (0 et 1).

![Signal analogique vs numérique](img/audio_process_signals.png)


#### 2/ Comment convertir des signaux analogiques en signaux numériques ?

- Grâce à un <b>CAN, un Convertisseur Analogique Numerique</span></b>. Il procède en trois
