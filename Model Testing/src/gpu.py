"""One place for GPU / CUDA settings so every experiment runs the same, fast way.

Speed-ups used (RTX 4060 Laptop, 8 GB, Ada / compute 8.9):
  * cudnn.benchmark      -> cuDNN picks the fastest conv algorithm for our fixed input size
  * TF32 matmul/conv     -> faster fp32 math on tensor cores
  * bf16 autocast (AMP)  -> conv/linear run in bfloat16 on tensor cores; no GradScaler needed
  * channels_last        -> memory layout tensor cores prefer for 2D convs
  * GPU-resident data    -> the whole mel cache (~0.3 GB fp16) lives in VRAM, so random cropping and
                            augmentation happen on the GPU with no DataLoader workers (slow on Windows)
"""
from __future__ import annotations

import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def setup(seed: int = 42, deterministic: bool = False) -> torch.device:
    """Seed everything and configure CUDA. Returns the device to use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - running on CPU (much slower)")
        return torch.device("cpu")
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device("cuda")


def autocast(device: torch.device, enabled: bool = True):
    """Mixed precision context: bf16 on GPU, no-op on CPU."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def prepare_model(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model


def to_input(x: torch.Tensor) -> torch.Tensor:
    """Match the model's memory layout (call on every batch before the forward pass)."""
    return x.contiguous(memory_format=torch.channels_last) if x.is_cuda and x.dim() == 4 else x


def load_mels(mel_paths, device: torch.device) -> torch.Tensor:
    """Stack cached log-mels into one (N, n_mels, frames) fp16 tensor on `device`."""
    arr = np.stack([np.load(ROOT / p) for p in mel_paths]).astype(np.float16)
    return torch.from_numpy(arr).to(device, non_blocking=True)


def gpu_memory() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return (f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB, "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB / "
            f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
