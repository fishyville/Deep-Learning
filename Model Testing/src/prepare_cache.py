"""Build the input cache for a pretrained model from the .wav files: cache/<folder>/<file>.npy (float16).

  .venv/Scripts/python src/prepare_cache.py panns [--jobs 6]
  .venv/Scripts/python src/prepare_cache.py eat

Every kind starts the same way (our own pre-processing): load -> resample to the model's rate -> cut/pad
to 29.9 s -> loudness-normalise to -20 dBFS RMS. Then the model-specific features (see features.py):
  ast   -> cache/ast_fbank  (128, 2988)  16 kHz Kaldi fbank, raw        (same as prepare_ast.py)
  panns -> cache/panns_mel  (64, 2991)   32 kHz log-mel in dB, raw
  eat   -> cache/eat_mel    (128, 2990)  32 kHz Kaldi log-mel, EfficientAT-normalised
  mert  -> cache/mert_wav   (1, 717600)  24 kHz waveform (MERT learns its own features from it)
Same clips/splits as protocol_A.csv. Existing files are kept, so an interrupted run can be resumed.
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
KINDS = {"ast": ("ast_fbank", "clip_to_ast_fbank"), "panns": ("panns_mel", "clip_to_panns_logmel"),
         "eat": ("eat_mel", "clip_to_eat_logmel"), "mert": ("mert_wav", "clip_to_mert_wav")}


def job(fn_name, src, out):
    if not out.exists():
        np.save(out, getattr(F, fn_name)(src).astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(KINDS))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    folder, fn_name = KINDS[a.kind]
    out_dir = ROOT / "cache" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "splits" / "protocol_A.csv")
    path = lambda f: out_dir / f"{Path(f).stem}.npy"  # noqa: E731
    t = time.perf_counter()
    Parallel(n_jobs=a.jobs)(delayed(job)(fn_name, ROOT / p, path(f)) for p, f in zip(df.path, df.file))
    shapes = Counter(np.load(path(f), mmap_mode="r").shape for f in df.file)
    tr = np.concatenate([np.load(path(f)).astype(np.float32).ravel() for f in df.file[df.split != "test"]])
    print(f"{a.kind}: {len(df)} clips in {time.perf_counter() - t:.0f} s | shapes {dict(shapes)} | "
          f"train+val mean {tr.mean():.3f}, std {tr.std():.3f}")


if __name__ == "__main__":
    main()
