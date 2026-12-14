"""Inspect the raw GTZAN .wav files before any modelling.

Uses only the standard library + numpy so it runs before torch/librosa are installed.
Checks: readability, sample rate / channels / bit depth, duration, loudness, clipping,
silence, exact duplicates and near-duplicate clips (time-aligned spectral fingerprint).

Usage:  python inspect_dataset.py [data_dir]
Writes: reports/dataset_inventory.csv and reports/dataset_summary.txt
"""
import csv
import hashlib
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Data" / "genres_original"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

N_FFT, HOP, N_BANDS, N_TSTEPS = 2048, 1024, 32, 64


def fingerprint(x, sr):
    """Coarse log-band spectrogram (N_BANDS x N_TSTEPS), z-normalised, flattened."""
    x = x[: sr * 29]  # same length for every clip
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 2
    edges = np.unique(np.geomspace(1, spec.shape[1] - 1, N_BANDS + 1).astype(int))
    bands = np.stack([spec[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    bands = np.log1p(bands)
    t_edges = np.linspace(0, len(bands), N_TSTEPS + 1).astype(int)
    fp = np.stack([bands[a:b].mean(0) for a, b in zip(t_edges[:-1], t_edges[1:])])
    fp = fp.ravel()
    return (fp - fp.mean()) / (fp.std() + 1e-9)


rows, fps, names, hashes = [], [], [], defaultdict(list)
for path in sorted(DATA.glob("*/*.wav")):
    rec = {"file": path.name, "genre": path.parent.name, "ok": True, "error": ""}
    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
        if sw != 2:
            raise ValueError(f"unexpected sample width {sw}")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if ch > 1:
            x = x.reshape(-1, ch).mean(1)
        if len(x) < sr * 29:
            raise ValueError(f"too short: {len(x) / sr:.2f}s")
        x /= 32768.0
        frame_rms = np.sqrt(np.mean(x[: len(x) // 2205 * 2205].reshape(-1, 2205) ** 2, 1))
        rec.update(
            sr=sr, channels=ch, bits=sw * 8, duration_s=round(len(x) / sr, 3),
            rms_db=round(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12), 2),
            peak=round(float(np.abs(x).max()), 4),
            clipped_pct=round(100 * float(np.mean(np.abs(x) >= 0.999)), 4),
            silent_pct=round(100 * float(np.mean(frame_rms < 1e-3)), 2),
        )
        hashes[hashlib.md5(raw).hexdigest()].append(path.name)
        fps.append(fingerprint(x, sr))
        names.append(path.name)
    except Exception as e:  # noqa: BLE001 - we want to log any failure
        rec.update(ok=False, error=f"{type(e).__name__}: {e}")
    rows.append(rec)

fields = ["file", "genre", "ok", "error", "sr", "channels", "bits", "duration_s",
          "rms_db", "peak", "clipped_pct", "silent_pct"]
with open(OUT / "dataset_inventory.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=fields)
    wr.writeheader()
    wr.writerows(rows)

# near-duplicates: correlation of time-aligned fingerprints
F = np.stack(fps)
sim = F @ F.T / F.shape[1]
iu = np.triu_indices(len(F), 1)
pairs = sorted(((sim[i, j], names[i], names[j]) for i, j in zip(*iu) if sim[i, j] > 0.95), reverse=True)

good = [r for r in rows if r["ok"]]
lines = [
    f"Data dir: {DATA}",
    f"Files found: {len(rows)}   readable: {len(good)}   failed: {len(rows) - len(good)}",
    "Per genre (readable): " + ", ".join(f"{g}={c}" for g, c in sorted(Counter(r['genre'] for r in good).items())),
    "",
    "FAILED FILES:",
    *[f"  {r['file']}: {r['error']}" for r in rows if not r["ok"]],
    "",
    f"Sample rates: {dict(Counter(r['sr'] for r in good))}",
    f"Channels:     {dict(Counter(r['channels'] for r in good))}",
    f"Bit depth:    {dict(Counter(r['bits'] for r in good))}",
]
d = np.array([r["duration_s"] for r in good])
lines += [
    f"Duration (s): min={d.min():.3f} max={d.max():.3f} mean={d.mean():.3f}",
    "",
    "Loudness by genre (mean RMS dBFS / mean % clipped samples / files with any clipping):",
]
for g in sorted({r["genre"] for r in good}):
    gr = [r for r in good if r["genre"] == g]
    lines.append(f"  {g:10s} {np.mean([r['rms_db'] for r in gr]):7.2f} dB  "
                 f"{np.mean([r['clipped_pct'] for r in gr]):.3f}%  "
                 f"{sum(r['clipped_pct'] > 0 for r in gr):3d} files")
lines += ["", "Clips with >10% near-silent 100ms frames:"]
lines += [f"  {r['file']}: {r['silent_pct']}%" for r in good if r["silent_pct"] > 10] or ["  none"]
lines += ["", "Exact duplicate audio (identical bytes):"]
lines += [f"  {v}" for v in hashes.values() if len(v) > 1] or ["  none"]
lines += ["", f"Near-duplicate pairs (fingerprint corr > 0.95): {len(pairs)}"]
lines += [f"  {s:.3f}  {a}  <->  {b}" for s, a, b in pairs]

(OUT / "dataset_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
