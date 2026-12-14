# Music genre classifier

A web app that listens to a song and tells which of ten genres it belongs to: blues, classical, country,
disco, hip-hop, jazz, metal, pop, reggae or rock. It also shows how sure it is and how the genre changes
along the song.

Final project for COMP6826001 Deep Learning, BINUS University.

The model is a convolutional neural network (CNN) of our own design, trained from scratch on the GTZAN
dataset. We built it from the raw `.wav` files only, with our own preprocessing and feature extraction.
The app uses an ensemble of five copies of this CNN, one trained on each cross-validation fold.

| | Macro-F1 | Accuracy |
|---|---|---|
| 5-fold cross-validation (829 songs), one model | 0.883 ± 0.016 | |
| Locked test set (138 songs, used once), one model | 0.864 ± 0.038 | |
| Locked test set, 5-model ensemble | **0.915** (95% CI 0.860–0.955) | **91.3%** (126 of 138) |

Pretrained networks (AST, PANNs, EfficientAT, MERT) and an MLP on hand-crafted features were trained on the
same splits as a comparison only. See [Comparison](#comparison).

## Contents

1. [What the app does](#what-the-app-does)
2. [Setup](#setup)
3. [Running it](#running-it)
4. [How it works](#how-it-works)
5. [The network](#the-network)
6. [How the model was built](#how-the-model-was-built)
7. [Comparison](#comparison)
8. [Limitations](#limitations)
9. [Repository layout](#repository-layout)
10. [Credits and licences](#credits-and-licences)

## What the app does

**Classify a song**
- Upload a WAV, MP3, FLAC or OGG file, pick one of the demo songs, or record with the microphone.
- The app shows:
  - the predicted genre and its confidence, with all ten probabilities as channel meters;
  - how many of the five models agree;
  - a warning when the call is unclear, or when the style changes during the song;
  - a timeline: the spectrogram, with the genre probabilities for every five-second window underneath;
  - each of the five models' answers.
- You can download the result as JSON.

**How it works:** the processing pipeline, the network's layers, how it was trained, and what it cannot do.

**Results:** the final model's scores, the comparison with all thirteen models we tried, the test F1 per
genre, and the confusion matrix.

**Demo songs:** all from the locked test set, so no model trained on them.
- One typical, correctly classified song per genre: the one with the median confidence.
- Three songs the model gets wrong: its most confident mistake in each of three genres.
- A two-minute medley of four genres.

## Setup

You need Windows, macOS or Linux, and Python 3.11. An NVIDIA GPU is optional: on a GPU a 30-second clip
takes about 0.3 s; on a CPU about 2 s. The model weights are in the repository (five files, 2.3 MB each).

```powershell
git clone <this-repository-url>
cd <repository-folder>
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate

# PyTorch first. With an NVIDIA GPU (CUDA 12.8):
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# or CPU only:
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

`requirements-lock.txt` pins every package version of the tested environment, if you need an exact copy:
`pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128`.

## Running it

**Web app**

```powershell
streamlit run app.py
```

Then open http://localhost:8501. The five models load in a few seconds.

**Well-known songs to try (optional).** Under *Use a sample* the app can also offer five famous songs
(Stayin' Alive, Three Little Birds, Take Me Home Country Roads, Lose Yourself, ...Baby One More Time). They
are copyrighted, so they are not in the repository; download their official 30-second Deezer previews once
(about 2.4 MB in total) with:

```powershell
python tools/fetch_popular.py
```

They are not part of GTZAN, so they show how the model does on music it was never trained or tested on.

**Command line**

```powershell
python predict.py samples/jazz.00038.wav
python predict.py song.mp3 --max-seconds 60 --offset 30    # analyse 0:30-1:30 only
python predict.py song.mp3 --json                           # probabilities and per-window genres
```

**Python**

```python
from genre import GenrePredictor

p = GenrePredictor()                 # GPU if available
r = p.predict("song.mp3")
print(r.genre, r.confidence)         # e.g. "jazz" 0.88
r.probs                              # all ten genre probabilities
r.window_probs, r.window_times       # one row per five-second window
r.member_probs                       # each of the five models
```

**Checking the export**

`tools/verify_test_set.py` runs the 138 locked test songs through this package. It reproduces the score we
measured during the experiments (macro-F1 0.915, accuracy 91.3%), with the same predicted genre for all 138
songs, on GPU and on CPU. It needs the experiment folder (`../Model Testing`) for the dataset and the saved
reference predictions.

## How it works

1. **Read the audio.** Any format libsndfile reads. Stereo is mixed to mono, and the audio is resampled to
   22,050 Hz.
2. **Even out the volume.** Each song is scaled to -20 dB RMS, so loudness cannot decide the genre.
3. **Make a spectrogram.** A 128-band log-mel spectrogram (librosa, FFT size 2048, hop 512, so about 43
   frames per second), in decibels. Each mel band is standardised with the mean and standard deviation of
   the training songs of that ensemble member.
4. **Cut five-second windows.** Each window is 215 frames (5.0 s). A new one starts every 64 frames
   (1.5 s). A 30-second clip gives 17 windows, exactly as in evaluation.
5. **Five models.** Each window goes through the five CNNs. Each gives a probability for every genre.
6. **Average.** Window probabilities are averaged per model, then the five models are averaged. The
   highest average is the answer.

## The network

| Layer | What it does | Output (channels x mel x time) |
|---|---|---|
| Input | log-mel window, standardised per band | 1 x 128 x 215 |
| Block 1 | 2 x (3x3 conv, 32 filters, BatchNorm, ReLU), 2x2 max-pool, dropout 0.05 | 32 x 64 x 107 |
| Block 2 | same with 64 filters, dropout 0.05 | 64 x 32 x 53 |
| Block 3 | same with 128 filters, dropout 0.1 | 128 x 16 x 26 |
| Block 4 | 3x3 conv, 256 filters, BatchNorm, ReLU, 2x2 max-pool, dropout 0.1 | 256 x 8 x 13 |
| Pooling | global average and global max over mel and time, concatenated | 512 |
| Output | dropout 0.59, linear layer, softmax | 10 |

587,434 trainable parameters. The code is in `genre/model.py` (`GenreCNN`).

## How the model was built

The experiments live in a separate folder (`Model Testing`). In short:

- **Data:**
  - GTZAN `genres_original`, 1,000 clips of 30 s.
  - We removed 30 exact duplicates, 2 clips with conflicting labels and 1 unreadable file. That left 967.
  - Near-duplicates of the same song were kept in the same split.
  - Split: 690 train / 139 validation / 138 test, stratified by genre. Train and validation (829) also form
    five cross-validation folds of about 663 training and 166 validation songs.
- **Training:**
  - From scratch, with random initial weights.
  - Every epoch, 8 random five-second crops of each training song.
  - Against overfitting: random gain (±3 dB), SpecAugment (one frequency mask and one time mask, up to 10
    bins each), dropout in every block and before the output layer, weight decay 0.023, label smoothing
    0.03, early stopping on validation macro-F1 (patience 15 epochs, at most 100).
  - AdamW, one-cycle learning-rate schedule (peak 7.1e-4), batch size 32.
- **Tuning and selection:**
  - Learning rate, weight decay, dropout, crop length, label smoothing and augmentation were chosen with
    Optuna on a fixed train/validation split.
  - The best settings were confirmed with 5-fold cross-validation. The five fold models are the five
    ensemble members.
  - Among our own CNN versions, the final one was chosen by cross-validation score only. The test set was
    used once, at the end.

`models/model_info.json` lists the exact settings and every member's scores. `models/report.json` holds the
comparison of all thirteen models.

## Comparison

All models used the same data, splits and test set. The final model is the only one used by the app; the
others are reported for comparison.

| Model | Type | Trained parameters | CV macro-F1 | Test macro-F1, ensemble |
|---|---|---|---|---|
| **CNN, Optuna-tuned (final)** | **own, from scratch** | **587,434** | **0.883** | **0.915** |
| CNN, hand-tuned | own, from scratch | 587,434 | 0.878 | 0.915 |
| CNN + augmentation, hand-tuned | own, from scratch | 587,434 | 0.870 | 0.879 |
| MLP on hand-crafted features | from scratch | 68,234 | 0.856 | 0.873 |
| AST fine-tuned, Optuna-tuned | pretrained | 86,196,490 | 0.907 | 0.906 |
| EfficientAT, frozen + linear head | pretrained | 12,810 | 0.897 | 0.936 |
| AST, frozen + linear head | pretrained | 9,226 | 0.893 | 0.872 |
| PANNs CNN14 fine-tuned, Optuna-tuned | pretrained | 79,434,762 | 0.893 | 0.905 |
| EfficientAT fine-tuned, Optuna-tuned | pretrained | 4,174,714 | 0.892 | 0.929 |
| AST fine-tuned, first settings | pretrained | 86,196,490 | 0.849 | 0.854 |
| MERT fine-tuned, Optuna-tuned | pretrained | 94,379,415 | 0.845 | 0.907 |
| PANNs CNN14, frozen + linear head | pretrained | 20,490 | 0.833 | 0.868 |
| MERT, frozen + linear head | pretrained | 7,703 | 0.802 | 0.782 |

Networks pretrained on millions of other audio clips reach up to 0.907 in cross-validation, against 0.883
for our CNN, which learned from 829 songs only. On the test set, the 95% confidence intervals of the top
models overlap, so 138 songs cannot separate them.

## Limitations

- **Only ten genres.** A song from any other genre is still forced into the closest of the ten. A low
  confidence or a split vote is the hint.
- **GTZAN is small and dated.** It has 100 songs per genre, recorded around 2000–2001 from CDs and radio.
  Recent production styles are less familiar to the model.
- **The test set is small.** One test song is about 0.7% of the score, so the test result has a 95%
  confidence interval of roughly ±5%.
- **Some genres are harder.** Hip-hop (test F1 0.82), disco (0.84) and country (0.86) are the most often
  confused, mostly with each other (country with disco, disco with hip-hop) and with reggae.
- **One model alone is less stable.** Single fold models score between 0.82 and 0.90 on the test set; the
  ensemble of five is more reliable than any one of them.
- **Microphone recordings are less reliable.** They add room noise and lose bass, which lowers confidence.

## Repository layout

```
app.py                  Streamlit web app
predict.py              command-line predictions
genre/
  audio.py              audio loading and preprocessing (identical to training)
  model.py              the CNN (GenreCNN) and the five-model ensemble
  predictor.py          GenrePredictor: file in, Prediction out
models/
  cnn_fold{0-4}.safetensors   weights and per-band normalisation of the five members
  model_info.json             settings, data, per-member and final scores
  report.json                 all thirteen models, per-genre F1, confusion matrix
samples/                demo songs from the locked test set
  popular.json          the five well-known songs (previews go to samples/popular/, not committed)
tools/
  export_models.py      export the weights from the experiment folder
  export_report.py      export the results shown in the app
  make_samples.py       pick the demo songs
  fetch_popular.py      download the well-known songs' 30-second previews
  verify_test_set.py    check the package reproduces the test result
.streamlit/config.toml  app theme
```

## Credits and licences

- **GTZAN:** G. Tzanetakis, P. Cook, "Musical genre classification of audio signals", IEEE TSAP 2002. The
  dataset's songs are copyrighted recordings distributed for research. The demo clips in `samples/` are
  included for educational, non-commercial use only.
- **Well-known songs:** official 30-second previews from Deezer, downloaded by each user with
  `tools/fetch_popular.py` and not redistributed in this repository. All rights stay with their owners.
- **Comparison models** (not used by the app): AST (Gong et al., Interspeech 2021), PANNs (Kong et al.,
  IEEE/ACM TASLP 2020), EfficientAT (Schmid et al., ICASSP 2023), MERT (Li et al., ICLR 2024).

## Team

| Name | Student ID | Contribution |
|---|---|---|
| [Name] | [Student ID] | |
| [Name] | [Student ID] | |
