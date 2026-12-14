"""Data access for training/evaluation. Everything lives on the GPU.

Two data sources with the same interface:
  MelData   - cached log-mels (CNN). Training = random 3-s crops; evaluation = 19 overlapping windows/clip.
  FeatData  - hand-crafted 3-s segment features (MLP). Training = all segments; evaluation = 9 segments/clip.

Interface used by train.py:
  data.n(split)                         number of clips in a split
  data.W                                windows per clip at evaluation time
  data.labels[split]                    clip labels (tensor on device)
  data.epoch(batch, aug)                yields (x, y) training batches for one epoch
  data.windows(split, i0, i1)           all evaluation windows of clips i0..i1-1, shape (n*W, ...)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import gpu
import features as F

ROOT = Path(__file__).resolve().parents[1]


def load_split(protocol: str = "A", fold: int = -1) -> dict[str, pd.DataFrame]:
    """fold = -1: fixed train/val split. fold = k: CV fold k is validation, other folds train."""
    df = pd.read_csv(ROOT / "splits" / f"protocol_{protocol}.csv")
    if fold < 0:
        tr, va = df[df.split == "train"], df[df.split == "val"]
    else:
        pool = df[df.split != "test"]
        tr, va = pool[pool.cv_fold != fold], pool[pool.cv_fold == fold]
    te = df[df.split == "test"]
    return {k: v.reset_index(drop=True) for k, v in (("train", tr), ("val", va), ("test", te))}


# ---------------------------------------------------------------------------------------------
def spec_augment(x: torch.Tensor, n_freq: int, max_f: int, n_time: int, max_t: int) -> torch.Tensor:
    """x: (B, mels, frames), already standardised -> masked regions set to 0 (= the band mean)."""
    B, M, T = x.shape
    dev = x.device
    for axis, n, max_w, L in ((1, n_freq, max_f, M), (2, n_time, max_t, T)):
        ar = torch.arange(L, device=dev)[None]
        for _ in range(n):
            w = torch.randint(0, max_w + 1, (B, 1), device=dev)
            s = (torch.rand(B, 1, device=dev) * (L - w + 1).float()).long()
            m = (ar >= s) & (ar < s + w)
            x = x.masked_fill(m[:, :, None] if axis == 1 else m[:, None, :], 0.0)
    return x


class MelData:
    def __init__(self, splits: dict[str, pd.DataFrame], device: torch.device,
                 crop: int = F.SEGMENT_FRAMES, eval_hop: int = 64, crops_per_clip: int = 8,
                 source: str = "mel", norm: tuple[float, float] | None = None,
                 store: str = "gpu", include_test: bool = False):
        """source "mel": librosa log-mel cache (CNN). source "ast": 16 kHz fbank cache (AST).
        source "panns": 32 kHz 64-band log-mel cache (PANNs CNN14).
        norm None: per-band mean/std from the training clips; norm (mean, std): fixed values (AST).
        store "gpu": whole cache in VRAM (fast, CNN). store "cpu": pinned RAM, batches copied to the GPU
        (AST: leaves VRAM for the 86 M-param model). The test split is only loaded if include_test."""
        self.device, self.crop, self.crops_per_clip = device, crop, crops_per_clip
        splits = {k: v for k, v in splits.items() if k != "test" or include_test}
        self.store = torch.device("cpu") if store == "cpu" else device
        if source == "mel":
            paths = lambda v: v.mel_path  # noqa: E731
        else:                                                    # "ast" -> cache/ast_fbank, "panns" -> cache/panns_mel
            folder = {"ast": "ast_fbank", "panns": "panns_mel", "eat": "eat_mel", "mert": "mert_wav"}[source]
            paths = lambda v: [f"cache/{folder}/{Path(f).stem}.npy" for f in v.file]  # noqa: E731
        self.mels = {k: gpu.load_mels(paths(v), self.store) for k, v in splits.items()}
        if self.store.type == "cpu" and torch.cuda.is_available():
            self.mels = {k: v.pin_memory() for k, v in self.mels.items()}
        self.labels = {k: torch.tensor(v.label.values, device=device) for k, v in splits.items()}
        self.T = self.mels["train"].shape[2]
        self.starts = torch.arange(0, self.T - crop + 1, eval_hop, device=device)
        if source != "mel" and self.starts[-1] < self.T - crop:  # pretrained models: also cover the clip's end
            self.starts = torch.cat([self.starts, torch.tensor([self.T - crop], device=device)])
        self.W = len(self.starts)
        if norm is None:
            tr = self.mels["train"].to(device).float()
            self.mean = tr.mean(dim=(0, 2)).view(1, -1, 1)          # per mel band, train only
            self.std = tr.std(dim=(0, 2)).view(1, -1, 1) + 1e-5
            del tr
        else:
            self.mean, self.std = norm

    def n(self, split):
        return len(self.labels[split])

    def _crop(self, mels, idx, starts):
        idx, starts = idx.to(mels.device), starts.to(mels.device)
        win = starts[:, None] + torch.arange(self.crop, device=mels.device)[None]
        x = mels[idx]
        x = torch.gather(x, 2, win[:, None, :].expand(-1, x.shape[1], -1))
        return x.to(self.device, non_blocking=True).float()

    def epoch(self, batch: int, aug: dict):
        N = self.n("train")
        order = torch.cat([torch.randperm(N, device=self.device) for _ in range(self.crops_per_clip)])
        for b in range(0, len(order) - batch + 1, batch):     # drop last incomplete batch
            idx = order[b:b + batch]
            starts = torch.randint(0, self.T - self.crop + 1, (batch,), device=self.device)
            x = self._crop(self.mels["train"], idx, starts)
            if aug.get("gain_db", 0) > 0:                       # random gain = additive offset in dB
                x = x + (torch.rand(batch, 1, 1, device=self.device) * 2 - 1) * aug["gain_db"]
            x = (x - self.mean) / self.std
            if aug.get("specaug"):
                s = aug["specaug"]
                x = spec_augment(x, s["n_freq"], s["max_f"], s["n_time"], s["max_t"])
            yield x.unsqueeze(1), self.labels["train"][idx]

    def windows(self, split, i0, i1):
        n = i1 - i0
        idx = torch.arange(i0, i1, device=self.device).repeat_interleave(self.W)
        starts = self.starts.repeat(n)
        x = (self._crop(self.mels[split], idx, starts) - self.mean) / self.std
        return x.unsqueeze(1)


class FeatData:
    def __init__(self, splits: dict[str, pd.DataFrame], device: torch.device):
        feats = pd.read_csv(ROOT / "cache" / "features_3s.csv")
        cols = F.handcrafted_feature_names()
        self.device = device
        self.X, self.labels = {}, {}
        for k, df in splits.items():
            sub = feats[feats.file.isin(df.file)].sort_values(["file", "segment"])
            arr = sub.groupby("file")[cols].apply(lambda g: g.values).reindex(df.file)
            self.X[k] = torch.tensor(np.stack(arr.values), dtype=torch.float32, device=device)  # (n, 9, 129)
            self.labels[k] = torch.tensor(df.label.values, device=device)
        flat = self.X["train"].reshape(-1, len(cols))
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6   # train only
        self.W = self.X["train"].shape[1]
        self.dim = len(cols)

    def n(self, split):
        return len(self.labels[split])

    def epoch(self, batch: int, aug: dict):
        N = self.n("train") * self.W
        order = torch.randperm(N, device=self.device)
        flat = (self.X["train"].reshape(-1, self.dim) - self.mean) / self.std
        ylab = self.labels["train"].repeat_interleave(self.W)
        for b in range(0, N - batch + 1, batch):
            idx = order[b:b + batch]
            x = flat[idx]
            if aug.get("noise_std", 0) > 0:
                x = x + torch.randn_like(x) * aug["noise_std"]
            yield x, ylab[idx]

    def windows(self, split, i0, i1):
        return (self.X[split][i0:i1].reshape(-1, self.dim) - self.mean) / self.std
