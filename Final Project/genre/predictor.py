"""High-level API used by predict.py and the web app.

    from genre import GenrePredictor
    p = GenrePredictor()                 # loads the 5 CNN models once (GPU if available)
    r = p.predict("song.mp3")
    r.genre, r.confidence, r.probs       # ensemble answer for the whole song
    r.window_probs, r.window_times       # genre probabilities for every 5-s window
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .audio import FRAME_RATE, AudioError, load_audio, prepare
from .model import MODEL_DIR, CNNEnsemble


@dataclass
class Prediction:
    genre: str                                  # predicted genre
    confidence: float                           # its ensemble probability
    probs: dict[str, float]                     # ensemble probability of every genre (sums to 1)
    window_probs: np.ndarray                    # (W, n_genres): ensemble probabilities per 5-s window
    window_times: list[tuple[float, float]]     # start/end second of each window
    member_probs: np.ndarray                    # (5, n_genres): each model's answer for the whole song
    duration: float                             # length of the input file (s)
    analysed_seconds: float                     # part of it that was analysed (s)
    mel: np.ndarray = field(repr=False)         # (frames, 128) log-mel spectrogram in dB, for display
    frame_rate: float = FRAME_RATE              # spectrogram frames per second
    compute_seconds: float = 0.0

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.probs.items(), key=lambda kv: -kv[1])[:k]


class GenrePredictor:
    def __init__(self, model_dir=MODEL_DIR, device: str | None = None):
        self.ensemble = CNNEnsemble(model_dir, device)
        self.genres = self.ensemble.genres
        self.info = self.ensemble.info

    @property
    def device(self) -> str:
        return self.ensemble.device.type

    def predict(self, source, max_seconds: float | None = None, offset: float = 0.0,
                progress=None) -> Prediction:
        """source: path, bytes or file-like (e.g. a Streamlit upload). Raises AudioError for unusable input."""
        t0 = time.perf_counter()
        y, duration = load_audio(source)
        windows, times, mel, analysed = prepare(y, max_seconds, offset)
        wp = self.ensemble.window_probs(windows, progress=progress)          # (members, W, genres)
        member = wp.mean(1)                     # each model: average over its windows (as in evaluation)
        ens = member.mean(0)                    # ensemble: average over the 5 models
        i = int(ens.argmax())
        return Prediction(genre=self.genres[i], confidence=float(ens[i]),
                          probs={g: float(p) for g, p in zip(self.genres, ens)},
                          window_probs=wp.mean(0), window_times=times, member_probs=member,
                          duration=duration, analysed_seconds=analysed, mel=mel,
                          compute_seconds=time.perf_counter() - t0)


__all__ = ["AudioError", "GenrePredictor", "Prediction"]
