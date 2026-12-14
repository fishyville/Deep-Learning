"""Predict the genre of audio files from the command line.

  python predict.py samples/blues.00069.wav
  python predict.py song1.mp3 song2.wav --device cpu --max-seconds 60
  python predict.py song.mp3 --json
"""
from __future__ import annotations

import argparse
import json
import sys

from genre import AudioError, GenrePredictor


def main():
    ap = argparse.ArgumentParser(description="Music genre classification (own CNN, 5-model ensemble, GTZAN genres)")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: GPU if available")
    ap.add_argument("--max-seconds", type=float, default=None, help="analyse only this many seconds")
    ap.add_argument("--offset", type=float, default=0.0, help="start this many seconds into the song")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args()

    predictor = GenrePredictor(device=args.device)
    results, failed = [], False
    for path in args.files:
        try:
            r = predictor.predict(path, args.max_seconds, args.offset)
        except (AudioError, FileNotFoundError) as e:
            failed = True
            results.append({"file": path, "error": str(e)})
            if not args.json:
                print(f"{path}: ERROR - {e}", file=sys.stderr)
            continue
        results.append({"file": path, "genre": r.genre, "confidence": round(r.confidence, 4),
                        "probs": {g: round(p, 4) for g, p in r.probs.items()},
                        "windows": [{"start": round(a, 2), "end": round(b, 2),
                                     "genre": predictor.genres[int(p.argmax())]}
                                    for (a, b), p in zip(r.window_times, r.window_probs)],
                        "analysed_seconds": round(r.analysed_seconds, 2), "seconds": round(r.compute_seconds, 2)})
        if not args.json:
            top = ", ".join(f"{g} {p:.0%}" for g, p in r.top(3))
            print(f"{path}: {r.genre.upper()} ({r.confidence:.0%})  [{top}]  "
                  f"{len(r.window_times)} windows, {r.compute_seconds:.1f} s on {predictor.device}")
    if args.json:
        print(json.dumps(results, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
