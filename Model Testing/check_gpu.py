"""Benchmark: is training really running fast on the GPU?

Trains a CNN the same size as the planned main model (~0.6 M params) on real cached log-mels
(random 3-s crops, batch 64) for a few steps in three modes and reports throughput:
  1. CPU fp32
  2. GPU fp32, data copied from CPU each step (naive setup)
  3. GPU optimised: data resident in VRAM, bf16 autocast, channels_last, cudnn.benchmark, TF32

Usage: .venv/Scripts/python check_gpu.py
"""
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import gpu  # noqa: E402

BATCH, CROP, STEPS = 64, 129, 60


def block(ci, co, double=True, p=0.1):
    layers = [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(2), nn.Dropout2d(p))


class BenchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(block(1, 32), block(32, 64), block(64, 128, p=0.2), block(128, 256, False, 0.2))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 10))

    def forward(self, x):
        x = self.f(x)
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


def run(mode, mels_cpu, labels_cpu):
    if mode == "cpu":
        device = torch.device("cpu")
        torch.backends.cudnn.benchmark = False
    else:
        device = gpu.setup() if mode == "gpu_opt" else torch.device("cuda")
        if mode == "gpu_naive":
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    model = BenchCNN()
    model = gpu.prepare_model(model, device) if mode == "gpu_opt" else model.to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-3)
    data = mels_cpu.to(device) if mode == "gpu_opt" else mels_cpu
    labels = labels_cpu.to(device) if mode == "gpu_opt" else labels_cpu
    steps = 8 if mode == "cpu" else STEPS
    warmup = 2 if mode == "cpu" else 10
    for step in range(steps + warmup):
        if step == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        idx = torch.randint(0, len(data), (BATCH,), device=data.device)
        start = torch.randint(0, data.shape[2] - CROP, (BATCH,), device=data.device)
        win = start[:, None] + torch.arange(CROP, device=data.device)[None]
        x = torch.gather(data[idx], 2, win[:, None, :].expand(-1, data.shape[1], -1)).float().unsqueeze(1)
        y = labels[idx]
        x, y = x.to(device), y.to(device)
        if mode == "gpu_opt":
            x = gpu.to_input(x)
        with gpu.autocast(device, enabled=(mode == "gpu_opt")):
            loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return steps * BATCH / (time.perf_counter() - t0)


def main():
    df = pd.read_csv(Path(__file__).resolve().parent / "splits" / "protocol_A.csv")
    train = df[df.split == "train"]
    print(f"Loading {len(train)} training log-mels ...")
    mels = gpu.load_mels(train.mel_path, torch.device("cpu"))
    labels = torch.tensor(train.label.values)
    n_params = sum(p.numel() for p in BenchCNN().parameters())
    print(f"Model params: {n_params / 1e6:.2f} M | batch {BATCH} | input 1x128x{CROP}")
    print(f"Mel cache size if kept in VRAM: {mels.numel() * 2 / 2**30:.2f} GB\n")

    results = {}
    for mode in ["cpu", "gpu_naive", "gpu_opt"]:
        results[mode] = run(mode, mels, labels)
        print(f"{mode:10s} {results[mode]:8.0f} samples/s")
    if torch.cuda.is_available():
        print(f"\nGPU memory (optimised run): {gpu.gpu_memory()}")
    # one epoch = every training clip sampled 8 times (8 random 3-s crops)
    epoch = len(train) * 8
    print(f"\nEstimated time for 100 epochs ({epoch} crops/epoch):")
    for m, sps in results.items():
        print(f"  {m:10s} {100 * epoch / sps / 60:7.1f} min")
    print(f"\nSpeed-up optimised GPU vs CPU: {results['gpu_opt'] / results['cpu']:.0f}x, "
          f"vs naive GPU: {results['gpu_opt'] / results['gpu_naive']:.1f}x")


if __name__ == "__main__":
    main()
