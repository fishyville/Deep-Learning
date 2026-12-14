"""Clip-level metrics and plots, shared by every model."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

import gpu  # noqa: E402
from features import GENRES  # noqa: E402


@torch.no_grad()
def predict_clips(model, data, split: str, clips_per_chunk: int = 32) -> torch.Tensor:
    """Average softmax over every evaluation window of each clip -> (n_clips, n_classes)."""
    model.eval()
    out = []
    n = data.n(split)
    for i0 in range(0, n, clips_per_chunk):
        i1 = min(n, i0 + clips_per_chunk)
        x = data.windows(split, i0, i1)
        with gpu.autocast(x.device):
            logits = model(gpu.to_input(x)).float()
        out.append(logits.softmax(-1).view(i1 - i0, data.W, -1).mean(1))
    return torch.cat(out)


def metrics(probs: torch.Tensor, labels: torch.Tensor) -> dict:
    p = probs.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    pred = p.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    per_f1 = precision_recall_fscore_support(y, pred, labels=range(len(GENRES)), zero_division=0)[2]
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean()),
        "per_class_f1": {g: float(v) for g, v in zip(GENRES, per_f1)},
        "confusion": confusion_matrix(y, pred, labels=range(len(GENRES))).tolist(),
    }


def plot_curves(history: pd.DataFrame, path: Path, title: str = ""):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, key, lab in zip(ax, ["loss", "macro_f1", "acc"], ["clip log-loss", "clip macro-F1", "clip accuracy"]):
        a.plot(history.epoch, history[f"train_{key}"], label="train (no aug)")
        a.plot(history.epoch, history[f"val_{key}"], label="val")
        a.set_xlabel("epoch")
        a.set_title(lab)
        a.grid(alpha=0.3)
        a.legend()
    if "train_batch_loss" in history:
        ax[0].plot(history.epoch, history.train_batch_loss, ls=":", c="gray", label="train batch (with aug)")
        ax[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_confusion(cm, path: Path, title: str = ""):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(GENRES)), GENRES, rotation=45, ha="right")
    ax.set_yticks(range(len(GENRES)), GENRES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
