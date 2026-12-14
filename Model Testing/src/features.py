"""Shared audio preprocessing.

Every place that turns audio into model input (data prep, training, evaluation and later the
app in Final Project/) must call these functions so the features are always identical.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
import librosa

# ---- fixed preprocessing parameters (also written to configs/preprocess.json) ----
SR = 22050                    # GTZAN native rate
CLIP_SECONDS = 29.9           # shortest clip is 29.93 s -> every clip is cut to this length
CLIP_SAMPLES = int(CLIP_SECONDS * SR)
N_FFT = 2048
HOP = 512
N_MELS = 128
FMIN, FMAX = 0.0, SR / 2
TARGET_RMS_DB = -20.0         # loudness normalisation target (removes the "quiet = classical" shortcut)
SEGMENT_SECONDS = 3.0
SEGMENT_FRAMES = int(round(SEGMENT_SECONDS * SR / HOP))  # 129 frames for 3 s

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]


def preprocess_config() -> dict:
    return dict(sr=SR, clip_seconds=CLIP_SECONDS, n_fft=N_FFT, hop=HOP, n_mels=N_MELS,
                fmin=FMIN, fmax=FMAX, target_rms_db=TARGET_RMS_DB,
                segment_seconds=SEGMENT_SECONDS, segment_frames=SEGMENT_FRAMES,
                mel_scale="slaney", log="power_to_db(ref=1.0, amin=1e-10)", genres=GENRES)


def load_audio(path, sr: int = SR) -> np.ndarray:
    """Read any soundfile-supported file -> mono float32 at `sr`."""
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def normalize_loudness(y: np.ndarray, target_db: float = TARGET_RMS_DB) -> np.ndarray:
    """Scale to a fixed RMS level. Works in float, so no clipping issue."""
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms < 1e-8:          # silent input: leave as is
        return y
    return (y * (10 ** (target_db / 20) / rms)).astype(np.float32)


def log_mel(y: np.ndarray) -> np.ndarray:
    """Waveform -> log-mel spectrogram (N_MELS x frames), dB, float32."""
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
                                       fmin=FMIN, fmax=FMAX, power=2.0)
    return librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def clip_to_logmel(path) -> np.ndarray:
    """Full pipeline for one training clip: load -> fixed length -> loudness norm -> log-mel."""
    y = load_audio(path)[:CLIP_SAMPLES]
    if len(y) < CLIP_SAMPLES:
        y = np.pad(y, (0, CLIP_SAMPLES - len(y)))
    return log_mel(normalize_loudness(y))


# ---- hand-crafted features for the MLP baseline (computed by us, not Kaggle's CSV) ----
def handcrafted_features(y: np.ndarray) -> np.ndarray:
    """Mean + std of frame-level descriptors for one (already loudness-normalised) segment, plus tempo."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    mel = librosa.feature.melspectrogram(S=S**2, sr=SR, n_mels=N_MELS)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)
    frames = [
        mfcc,                                                        # 20
        librosa.feature.delta(mfcc),                                 # 20
        librosa.feature.chroma_stft(S=S**2, sr=SR),                  # 12
        librosa.feature.spectral_centroid(S=S, sr=SR),               # 1
        librosa.feature.spectral_bandwidth(S=S, sr=SR),              # 1
        librosa.feature.spectral_rolloff(S=S, sr=SR),                # 1
        librosa.feature.spectral_contrast(S=S, sr=SR),               # 7
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP),  # 1
        librosa.feature.rms(S=S, frame_length=N_FFT),                # 1
    ]
    F = np.concatenate(frames, axis=0)
    tempo = librosa.feature.tempo(y=y, sr=SR, hop_length=HOP)
    return np.concatenate([F.mean(1), F.std(1), np.atleast_1d(tempo)[:1]]).astype(np.float32)


def handcrafted_feature_names() -> list[str]:
    base = ([f"mfcc{i}" for i in range(20)] + [f"dmfcc{i}" for i in range(20)]
            + [f"chroma{i}" for i in range(12)] + ["centroid", "bandwidth", "rolloff"]
            + [f"contrast{i}" for i in range(7)] + ["zcr", "rms"])
    return [f"{n}_mean" for n in base] + [f"{n}_std" for n in base] + ["tempo"]


# ---- coarse fingerprint used only for duplicate detection ----
def fingerprint(y: np.ndarray, n_bands: int = 32, n_tsteps: int = 64) -> np.ndarray:
    """Time-aligned log-band energy map, z-normalised and flattened (loudness-invariant)."""
    y = y[: SR * 29]
    n_frames = 1 + (len(y) - N_FFT) // (N_FFT // 2)
    idx = np.arange(N_FFT)[None, :] + (N_FFT // 2) * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(y[idx] * np.hanning(N_FFT), axis=1)) ** 2
    edges = np.unique(np.geomspace(1, spec.shape[1] - 1, n_bands + 1).astype(int))
    bands = np.log1p(np.stack([spec[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1))
    t_edges = np.linspace(0, len(bands), n_tsteps + 1).astype(int)
    fp = np.stack([bands[a:b].mean(0) for a, b in zip(t_edges[:-1], t_edges[1:])]).ravel()
    return ((fp - fp.mean()) / (fp.std() + 1e-9)).astype(np.float32)


# ---- AST input (M2): 16 kHz Kaldi-style fbank, same as AST's AudioSet pretraining ----
AST_SR = 16000
AST_CLIP_SAMPLES = int(CLIP_SECONDS * AST_SR)   # 478,400 samples -> 2,988 frames (25 ms window, 10 ms hop)
AST_FRAMES = 1024                               # AST's input length (10.24 s)
AST_MEAN, AST_STD = -4.2677393, 4.5689974       # AudioSet statistics used by the pretrained model
AST_WEIGHTS = "pretrained/ast-audioset"         # MIT/ast-finetuned-audioset-10-10-0.4593

_ast_fe = None


def ast_fbank(y16: np.ndarray) -> np.ndarray:
    """16 kHz waveform (already loudness-normalised) -> raw log fbank (128 x frames), float32, NOT normalised.
    Uses the Hugging Face ASTFeatureExtractor so the features match AST's pretraining exactly."""
    global _ast_fe
    if _ast_fe is None:
        from transformers import ASTFeatureExtractor
        _ast_fe = ASTFeatureExtractor(sampling_rate=AST_SR, num_mel_bins=128, do_normalize=False)
    n_frames = 1 + (len(y16) - 400) // 160
    fb = _ast_fe._extract_fbank_features(y16.astype(np.float32), max_length=n_frames)
    return fb.T.astype(np.float32)


def clip_to_ast_fbank(path) -> np.ndarray:
    y = load_audio(path, AST_SR)[:AST_CLIP_SAMPLES]
    if len(y) < AST_CLIP_SAMPLES:
        y = np.pad(y, (0, AST_CLIP_SAMPLES - len(y)))
    return ast_fbank(normalize_loudness(y))


# ---- PANNs CNN14 input: 32 kHz log-mel with exactly the settings of its AudioSet pretraining ----
# (Kong et al. 2020: hann window 1024, hop 320 = 10 ms, 64 mel bands 50-14000 Hz, power -> dB, no top_db).
# We compute it ourselves with librosa; the mel filterbank is identical to the one stored in the checkpoint.
PANNS_SR = 32000
PANNS_CLIP_SAMPLES = int(CLIP_SECONDS * PANNS_SR)   # 956,800 samples -> 2,991 frames
PANNS_N_FFT, PANNS_HOP, PANNS_MELS, PANNS_FMIN, PANNS_FMAX = 1024, 320, 64, 50, 14000
PANNS_WEIGHTS = "pretrained/panns/Cnn14_mAP=0.431.pth"


def panns_logmel(y32: np.ndarray) -> np.ndarray:
    """32 kHz waveform -> log-mel (64 x frames), dB, float32 (raw: CNN14's own bn0 layer normalises it)."""
    S = np.abs(librosa.stft(y32, n_fft=PANNS_N_FFT, hop_length=PANNS_HOP, window="hann", center=True,
                            pad_mode="reflect")) ** 2
    mel = librosa.filters.mel(sr=PANNS_SR, n_fft=PANNS_N_FFT, n_mels=PANNS_MELS, fmin=PANNS_FMIN, fmax=PANNS_FMAX)
    return librosa.power_to_db(mel @ S, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def clip_to_panns_logmel(path) -> np.ndarray:
    y = load_audio(path, PANNS_SR)[:PANNS_CLIP_SAMPLES]
    if len(y) < PANNS_CLIP_SAMPLES:
        y = np.pad(y, (0, PANNS_CLIP_SAMPLES - len(y)))
    return panns_logmel(normalize_loudness(y))
# The data pipeline standardises every input as (x - mean) / std and SpecAugment fills masks with 0 (= mean).
# CNN14 expects raw dB, so the model multiplies this back; these two values only set the mask fill level
# (~ the average log-mel level of our loudness-normalised clips), they do not change what the model sees.
PANNS_IN_MEAN, PANNS_IN_STD = -25.0, 24.0


# ---- EfficientAT (mn10_as) input: 32 kHz, pre-emphasis, 128 Kaldi-mel bands, log, (x + 4.5) / 5 ----
# Same settings as its AudioSet training (Schmid et al. 2023, models/preprocess.py), computed by us in numpy:
# pre-emphasis 0.97, STFT n_fft 1024 / hann(800, symmetric) / hop 320 / centre + reflect, power, Kaldi mel
# filterbank 0-15000 Hz, log(x + 1e-5), then their fixed normalisation (x + 4.5) / 5.
EAT_SR = 32000
EAT_CLIP_SAMPLES = int(CLIP_SECONDS * EAT_SR)
EAT_N_FFT, EAT_WIN, EAT_HOP, EAT_MELS, EAT_FMIN, EAT_FMAX = 1024, 800, 320, 128, 0.0, 15000.0
EAT_WEIGHTS = "pretrained/efficientat/mn10_as_mAP_471.pt"


def kaldi_mel_banks(n_mels: int, n_fft: int, sr: int, fmin: float, fmax: float) -> np.ndarray:
    """Kaldi-style triangular mel filters (same formula as torchaudio.compliance.kaldi.get_mel_banks,
    no VTLN), padded with a zero column for the Nyquist bin -> (n_mels, n_fft // 2 + 1)."""
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)  # noqa: E731
    lo, hi = mel(fmin), mel(fmax)
    delta = (hi - lo) / (n_mels + 1)
    b = np.arange(n_mels)[:, None]
    left, centre, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
    m = mel(sr / n_fft * np.arange(n_fft // 2))[None]
    banks = np.maximum(0.0, np.minimum((m - left) / (centre - left), (right - m) / (right - centre)))
    return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)


def eat_logmel(y32: np.ndarray) -> np.ndarray:
    """32 kHz waveform -> normalised log-mel (128 x frames) for EfficientAT, float32."""
    import scipy.signal
    y = y32[1:] - 0.97 * y32[:-1]                                   # pre-emphasis
    win = scipy.signal.windows.hann(EAT_WIN, sym=True)
    S = np.abs(librosa.stft(y, n_fft=EAT_N_FFT, hop_length=EAT_HOP, win_length=EAT_WIN, window=win,
                            center=True, pad_mode="reflect")) ** 2
    mel = kaldi_mel_banks(EAT_MELS, EAT_N_FFT, EAT_SR, EAT_FMIN, EAT_FMAX) @ S
    return ((np.log(mel + 1e-5) + 4.5) / 5.0).astype(np.float32)


def clip_to_eat_logmel(path) -> np.ndarray:
    y = load_audio(path, EAT_SR)[:EAT_CLIP_SAMPLES]
    if len(y) < EAT_CLIP_SAMPLES:
        y = np.pad(y, (0, EAT_CLIP_SAMPLES - len(y)))
    return eat_logmel(normalize_loudness(y))


# ---- MERT-v1-95M input: 24 kHz waveform (MERT learns its own features with a CNN encoder) ----
# Our processing: resample to 24 kHz -> cut/pad to 29.9 s -> loudness-normalise. The per-window
# zero-mean / unit-variance normalisation of MERT's feature extractor is done inside the model.
MERT_SR = 24000
MERT_CLIP_SAMPLES = int(CLIP_SECONDS * MERT_SR)       # 717,600 samples


def clip_to_mert_wav(path) -> np.ndarray:
    y = load_audio(path, MERT_SR)[:MERT_CLIP_SAMPLES]
    if len(y) < MERT_CLIP_SAMPLES:
        y = np.pad(y, (0, MERT_CLIP_SAMPLES - len(y)))
    return normalize_loudness(y)[None].astype(np.float32)   # (1, samples): same layout as a 1-band "spectrogram"
