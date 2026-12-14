"""Build the AST input cache from the .wav files: cache/ast_fbank/<file>.npy, shape (128, 2988), float16.

  .venv/Scripts/python src/prepare_ast.py [--jobs 6]

Same clips/splits as protocol_A.csv. Pipeline: load -> resample 16 kHz -> cut to 29.9 s -> loudness
normalise (-20 dBFS RMS) -> Kaldi-style 128-bin log fbank (25 ms / 10 ms). Normalisation with AST's
AudioSet mean/std happens later on the GPU, so the cache stays raw.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def ast_path(file: str) -> str:
    return f"cache/ast_fbank/{Path(file).stem}.npy"


def job(src, out):
    if not out.exists():
        np.save(out, F.clip_to_ast_fbank(src).astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "splits" / "protocol_A.csv")
    (ROOT / "cache" / "ast_fbank").mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    Parallel(n_jobs=a.jobs)(delayed(job)(ROOT / p, ROOT / ast_path(f)) for p, f in zip(df.path, df.file))
    shapes = Counter(np.load(ROOT / ast_path(f), mmap_mode="r").shape for f in df.file)
    tr = np.concatenate([np.load(ROOT / ast_path(f)).astype(np.float32).ravel()
                         for f in df.file[df.split != "test"]])
    print(f"{len(df)} clips in {time.perf_counter() - t:.0f} s | shapes {dict(shapes)}")
    print(f"train+val fbank mean {tr.mean():.3f}, std {tr.std():.3f}  (AudioSet: {F.AST_MEAN:.3f}, {F.AST_STD:.3f})")


if __name__ == "__main__":
    main()
