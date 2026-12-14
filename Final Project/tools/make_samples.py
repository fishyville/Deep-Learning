"""Pick the demo songs in samples/ from the locked test set (no model trained on them).

  python tools/make_samples.py ["D:/Deep Learning/Model Testing"]

Rule, so the demo is not cherry-picked:
  samples/<genre>.<id>.wav   per genre, the correctly classified test song with the MEDIAN ensemble confidence
                             (a typical case, not the easiest one)
  samples/hard/*.wav         three test songs the final model gets wrong: its most confident mistake in each of
                             three different genres (the three most confident such mistakes)
  samples/medley.mp3         four of the typical songs back to back (classical, jazz, hip-hop, metal), two
                             minutes, to show the timeline following a change of style
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
EXP = "cnn_v1_best"                     # the final model
N_HARD = 3
MEDLEY = ["classical", "jazz", "hiphop", "metal"]
FADE = 0.5


def main():
    mt = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "Model Testing")
    split = pd.read_csv(mt / "splits" / "protocol_A.csv")
    test = split[split.split == "test"].reset_index(drop=True)
    probs = np.load(mt / "reports" / "test" / f"probs_{EXP}.npy")
    test["pred"] = [GENRES[i] for i in probs.argmax(1)]
    test["conf"] = probs.max(1)

    out, hard = ROOT / "samples", ROOT / "samples" / "hard"
    if out.exists():
        shutil.rmtree(out)
    hard.mkdir(parents=True)
    picks = {}
    for g in GENRES:
        ok = test[(test.genre == g) & (test.pred == g)].sort_values("conf").reset_index(drop=True)
        row = ok.iloc[(len(ok) - 1) // 2]
        picks[g] = row.file
        shutil.copy2(mt / row.path, out / row.file)
        print(f"{row.file:22s} correct, confidence {row.conf:.2f} (median of {len(ok)} correct {g} songs)")
    wrong = test[test.pred != test.genre].sort_values("conf", ascending=False)
    print(f"{len(wrong)} of {len(test)} test songs are wrong")
    for _, row in wrong.groupby("genre").head(1).head(N_HARD).iterrows():
        shutil.copy2(mt / row.path, hard / row.file)
        print(f"hard/{row.file:17s} predicted {row.pred} ({row.conf:.2f})")

    clips, sr = [], None
    for g in MEDLEY:
        y, sr_i = sf.read(out / picks[g], dtype="float32")
        sr = sr or sr_i
        y = y[: int(29.9 * sr)]
        clips.append(y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1)      # same loudness for every part
    n = int(FADE * sr)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    mix = clips[0]
    for c in clips[1:]:
        mix = np.concatenate([mix[:-n], mix[-n:] * (1 - ramp) + c[:n] * ramp, c[n:]])
    sf.write(out / "medley.mp3", np.clip(mix, -1, 1), sr, format="MP3")
    print(f"medley.mp3: {len(mix) / sr:.1f} s ({', '.join(picks[g] for g in MEDLEY)})")


if __name__ == "__main__":
    main()
