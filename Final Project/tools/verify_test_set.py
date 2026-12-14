"""Check that the exported package reproduces the test-set result measured in Model Testing.

  python tools/verify_test_set.py                       # all 138 locked test clips, GPU if available
  python tools/verify_test_set.py --device cpu --limit 20

Runs every test clip through GenrePredictor exactly as in evaluation (first 29.9 s of the file) and compares
with Model Testing/reports/test/probs_cnn_v1_best.npy (the ensemble probabilities saved by test_eval.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from genre import GenrePredictor  # noqa: E402
from genre.audio import TRAIN_CLIP_SECONDS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-testing", default=str(ROOT.parent / "Model Testing"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    mt = Path(args.model_testing)

    split = pd.read_csv(mt / "splits" / "protocol_A.csv")
    test = split[split.split == "test"].reset_index(drop=True)
    ref = np.load(mt / "reports" / "test" / "probs_cnn_v1_best.npy")
    n = args.limit or len(test)

    t0 = time.perf_counter()
    p = GenrePredictor(device=args.device)
    print(f"loaded 5 models on {p.device} in {time.perf_counter() - t0:.1f} s")
    res = p.info["results"]
    probs, times = [], []
    for i, row in test.head(n).iterrows():
        r = p.predict(mt / row.path, max_seconds=TRAIN_CLIP_SECONDS)
        probs.append([r.probs[g] for g in p.genres])
        times.append(r.compute_seconds)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n} clips, {np.mean(times):.2f} s per clip", flush=True)
    probs, y = np.array(probs), test.label.values[:n]
    pred = probs.argmax(1)
    diff = np.abs(probs - ref[:n])
    print(f"\n{n} test clips on {p.device}: accuracy {accuracy_score(y, pred):.3f}, "
          f"macro-F1 {f1_score(y, pred, average='macro'):.3f}  (Model Testing on all 138: accuracy "
          f"{res['test_accuracy_ensemble']:.3f}, macro-F1 {res['test_macro_f1_ensemble']:.3f})")
    print(f"vs saved Model Testing probabilities: same predicted genre for {np.mean(pred == ref[:n].argmax(1)):.1%} "
          f"of clips | max |diff| {diff.max():.4f}, mean |diff| {diff.mean():.5f}")
    print(f"time per 30-s clip: {np.mean(times):.2f} s (median {np.median(times):.2f} s)")


if __name__ == "__main__":
    main()
