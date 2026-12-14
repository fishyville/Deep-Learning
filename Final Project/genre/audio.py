"""Audio file -> CNN model input.

Copied from Model Testing/src/features.py and dataset.py, the code the models were trained with.
Every number here must stay the same as in training, otherwise the predictions stop matching
the trained models (tools/verify_test_set.py checks this).

Pipeline for one song:
  read file (wav/mp3/flac/ogg) -> mono -> resample to 22,050 Hz -> loudness-normalise to -20 dB RMS
  -> 128-band log-mel spectrogram (2048-sample FFT, 512-sample hop: about 43 frames per second)
  -> cut into 5-second windows (215 frames), a new one every 64 frames (1.5 s)
Each of the five models then normalises the windows with the mel-band statistics of its own training songs.
"""
from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 22050                                   # GTZAN's native sample rate
N_FFT, HOP, N_MELS = 2048, 512, 128
FRAME_RATE = SR / HOP                        # 43.07 spectrogram frames per second
TARGET_RMS_DB = -20.0                        # loudness normalisation used in training
WINDOW_FRAMES = 215                          # one model input: 215 frames = 4.99 s
WINDOW_HOP = 64                              # a new window every 64 frames = 1.49 s (17 windows per 29.9-s clip)
TRAIN_CLIP_SECONDS = 29.9                    # length of every training clip
MIN_SECONDS = 3.0                            # shorter input is refused


class AudioError(ValueError):
    """The input cannot be used (unreadable, empty, silent or too short). Message is shown to the user."""


def strip_id3v2(data: bytes) -> bytes:
    """Drop leading ID3v2 tags from MP3 bytes. libsndfile cannot recognise an MP3 read from memory when it
    starts with some ID3 headers (e.g. an empty tag, as in Deezer previews); the audio itself is unchanged."""
    while len(data) >= 10 and data[:3] == b"ID3":
        size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
        data = data[10 + size + (10 if data[5] & 0x10 else 0):]          # header + tag (+ footer)
    return data


def load_audio(source) -> tuple[np.ndarray, float]:
    """source: file path, bytes or file-like object -> (mono float32 waveform at 22,050 Hz, duration in s)."""
    if hasattr(source, "read"):
        source = source.read()
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(strip_id3v2(bytes(source)))
    elif not hasattr(source, "read") and not Path(source).is_file():
        raise AudioError(f"File not found: {source}")
    try:
        y, file_sr = sf.read(source if hasattr(source, "read") else str(source), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - libsndfile raises several types for bad files
        raise AudioError("Could not read this file as audio. Supported formats: WAV, MP3, FLAC, OGG.") from e
    if y.size == 0:
        raise AudioError("The audio file is empty.")
    y = y.mean(axis=1)                                         # stereo -> mono
    if not np.isfinite(y).all():
        raise AudioError("The audio file contains invalid samples.")
    if file_sr != SR:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=SR)
    y = y.astype(np.float32)
    return y, len(y) / SR


def normalize_loudness(y: np.ndarray, target_db: float = TARGET_RMS_DB) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms < 1e-8:
        raise AudioError("The audio is silent.")
    return (y * (10 ** (target_db / 20) / rms)).astype(np.float32)


def log_mel(y: np.ndarray) -> np.ndarray:
    """Waveform -> log-mel spectrogram (128 bands x frames) in dB, float32."""
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
                                       fmin=0.0, fmax=SR / 2, power=2.0)
    mel = librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None)
    # training read the spectrograms from an fp16 cache: round the same way so results match exactly
    return mel.astype(np.float16).astype(np.float32)


def prepare(y: np.ndarray, max_seconds: float | None = None, offset: float = 0.0):
    """Waveform -> (windows (W, 128, 215) in dB, window start/end times in s, log-mel (frames, 128) for display,
    analysed seconds).

    max_seconds: analyse at most this many seconds starting at `offset` (None = whole song).
    max_seconds == 29.9 with a >= 29.9-s file reproduces the training/test setup exactly.
    """
    start = int(round(offset * SR))
    if start >= len(y):
        raise AudioError("The start time is after the end of the song.")
    y = y[start:]
    if max_seconds is not None:
        y = y[: int(max_seconds * SR)]
    if len(y) < MIN_SECONDS * SR:
        raise AudioError(f"The audio is too short: at least {MIN_SECONDS:.0f} seconds are needed.")
    analysed = len(y) / SR
    y = normalize_loudness(y)
    need = (WINDOW_FRAMES - 1) * HOP                       # samples for one full 5-s window
    if len(y) < need:                                      # short clip: loop it (the models never saw silence padding)
        y = np.tile(y, int(np.ceil(need / len(y))))[:need]
    mel = log_mel(y)                                       # (128, T)
    T = mel.shape[1]
    starts = list(range(0, T - WINDOW_FRAMES + 1, WINDOW_HOP))   # same windows as in evaluation
    windows = np.stack([mel[:, s:s + WINDOW_FRAMES] for s in starts])
    times = [(offset + s / FRAME_RATE, offset + min((s + WINDOW_FRAMES) / FRAME_RATE, analysed)) for s in starts]
    return windows, times, mel.T, analysed
