"""The final model: our own CNN, trained five times (one model per cross-validation fold).

Architecture (same layer names as Model Testing/src/models.py, class CNN, so the trained weights load unchanged):
  input (1 x 128 mel bands x 215 frames, normalised per mel band)
  block 1-3: [Conv 3x3 -> BatchNorm -> ReLU] x 2 -> MaxPool 2x2 -> Dropout     32, 64, 128 channels
  block 4:    Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2 -> Dropout          256 channels
  global average pooling + global max pooling (512 values) -> Dropout -> Linear (10 genres)
Each member also stores the mel-band mean and std of its own training songs (used to normalise its input).
The ensemble averages the members' genre probabilities.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def conv_block(ci: int, co: int, double: bool = True, p: float = 0.1) -> nn.Sequential:
    layers = [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    layers += [nn.MaxPool2d(2), nn.Dropout2d(p)]
    return nn.Sequential(*layers)


class GenreCNN(nn.Module):
    def __init__(self, base: int = 32, conv_dropout=(0.05, 0.05, 0.1, 0.1), head_dropout: float = 0.59,
                 n_mels: int = 128, n_classes: int = 10):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.features = nn.Sequential(conv_block(1, c[0], True, conv_dropout[0]),
                                      conv_block(c[0], c[1], True, conv_dropout[1]),
                                      conv_block(c[1], c[2], True, conv_dropout[2]),
                                      conv_block(c[2], c[3], False, conv_dropout[3]))
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2 * c[3], n_classes))
        self.register_buffer("mel_mean", torch.zeros(n_mels, 1))   # training-set statistics of this member
        self.register_buffer("mel_std", torch.ones(n_mels, 1))

    def forward(self, x):                      # x: (B, 128 mel, 215 frames) log-mel in dB
        x = ((x - self.mel_mean) / self.mel_std).unsqueeze(1)
        x = self.features(x)
        return self.head(torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1))


class CNNEnsemble:
    def __init__(self, model_dir: str | Path = MODEL_DIR, device: str | None = None):
        from safetensors.torch import load_file
        model_dir = Path(model_dir)
        self.info = json.loads((model_dir / "model_info.json").read_text())
        self.genres = self.info["genres"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        arch = self.info["architecture"]
        self.members = []
        for m in self.info["members"]:
            path = model_dir / m["file"]
            if not path.exists():
                raise FileNotFoundError(f"Missing model weights: {path.name} in {model_dir}.")
            net = GenreCNN(arch["base_channels"], tuple(arch["conv_dropout"]), arch["head_dropout"],
                           n_classes=len(self.genres))
            net.load_state_dict(load_file(path))                  # strict: every weight must match
            net = net.to(self.device).eval()
            if self.device.type == "cuda":
                net = net.to(memory_format=torch.channels_last)    # same GPU settings as in training/evaluation
            self.members.append(net)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()

    @torch.no_grad()
    def window_probs(self, windows: np.ndarray, batch: int = 64, progress=None) -> np.ndarray:
        """windows (W, 128, 215) log-mel in dB -> softmax probabilities (n_members, W, n_genres).
        progress(done, total) is called after each batch (for a progress bar)."""
        x_all = torch.from_numpy(windows)
        out = np.zeros((len(self.members), len(windows), len(self.genres)), dtype=np.float32)
        total, done = len(self.members) * len(windows), 0
        for m, net in enumerate(self.members):
            for i in range(0, len(windows), batch):
                x = x_all[i:i + batch].to(self.device)
                with self._autocast():
                    logits = net(x).float()
                out[m, i:i + len(x)] = logits.softmax(-1).cpu().numpy()
                done += len(x)
                if progress:
                    progress(done, total)
        return out
