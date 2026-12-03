# Sampling Rate Study

We were wondering if we could decrease the sampling rate when loading mp3 files without loosing capital information for our model.

Study is made on a subset of 603 mp3 files out of our 22.8xx files.

Sampling rate of these files is 44.100.

Constat:
  - We detect the upper part of our spectrogram is black (upper ~= 16KHz)

  ![Spectrograme Example](img/spectrogram.png)
  - Meaning there is more or less No data information above 16Khz frequencies.

Questions:
  - Can we detect the Cut Off frequency of each sound file ?
  - Can we see the distribution of Cut Off frequencies of all this files ?
  - So we could deduce if we can use a lower sampling rate to improve training time without lousing data and potentially decreasing model performances ?


  ## Distribution of Cut Off fequencies for all the 603 files

  ![Cut Off Freqauncies Distribution](img/cut_off_freq_distrib.png)

  Conclusion:

  - We have data upper than 16Khz.
  - ~200 files have a max frequency < 17KHz
  - But 400 files have a max frequencies ~22 KHz
      - Those need to be more studied because:
      - Maybe the cut of frequency is not enought to deduce this. It could be interesting to have a view on quantity of frequencies * dB info ?
