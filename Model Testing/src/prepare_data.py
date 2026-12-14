"""Clean the GTZAN .wav files, build leakage-free splits and cache features.

Steps
 1. index every .wav, drop unreadable ones
 2. duplicate detection (fingerprint correlation):
      corr >= 0.99 -> same recording: keep one copy (drop all copies if the labels disagree)
      corr >= 0.95 -> related clips: keep, but put them in the same group
 3. Protocol A split: stratified *group* split ~70/15/15 + 5 CV folds on train+val
 4. cache full-clip log-mels  -> cache/mels/<file>.npy (float16)
 5. cache hand-crafted features per 3-s segment -> cache/features_3s.csv (MLP baseline)
 6. sanity checks + summary   -> reports/prepare_summary.txt

Run from `Model Testing/`:  .venv/Scripts/python src/prepare_data.py [--skip-features]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "genres_original"
SPLITS, CACHE, REPORTS, CONFIGS = ROOT / "splits", ROOT / "cache", ROOT / "reports", ROOT / "configs"
DUP_THR, GROUP_THR, SEED = 0.99, 0.95, 42


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def fp_job(path):
    try:
        y, sr = sf.read(str(path), dtype="float32")
        if sr != F.SR or len(y) < F.SR * 29:
            return None, f"bad sr/length ({sr}, {len(y)})"
        return F.fingerprint(y), ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def mel_job(path, out):
    if not out.exists():
        np.save(out, F.clip_to_logmel(path).astype(np.float16))
    return out


def feat_job(path):
    y = F.normalize_loudness(F.load_audio(path)[: F.CLIP_SAMPLES])
    seg = int(F.SEGMENT_SECONDS * F.SR)
    return [F.handcrafted_features(y[i * seg:(i + 1) * seg]) for i in range(len(y) // seg)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-features", action="store_true", help="skip MLP baseline features")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    for d in (SPLITS, CACHE / "mels", REPORTS, CONFIGS):
        d.mkdir(parents=True, exist_ok=True)
    log = []

    # 1. index + fingerprints -------------------------------------------------------------
    paths = sorted(DATA.glob("*/*.wav"))
    print(f"[1/6] fingerprinting {len(paths)} files ...")
    res = Parallel(n_jobs=args.jobs)(delayed(fp_job)(p) for p in paths)
    idx = pd.DataFrame({"file": [p.name for p in paths],
                        "path": [p.relative_to(ROOT).as_posix() for p in paths],
                        "genre": [p.parent.name for p in paths]})
    idx["keep"], idx["reason"] = True, ""
    for i, (fp, err) in enumerate(res):
        if fp is None:
            idx.loc[i, ["keep", "reason"]] = [False, f"unreadable: {err}"]
    ok = [i for i, (fp, _) in enumerate(res) if fp is not None]
    fps = np.stack([res[i][0] for i in ok])
    sim = fps @ fps.T / fps.shape[1]

    # 2. duplicates and groups ------------------------------------------------------------
    dup_uf, grp_uf = UnionFind(len(idx)), UnionFind(len(idx))
    pairs = []
    for a, b in zip(*np.triu_indices(len(ok), 1)):
        s = sim[a, b]
        if s >= GROUP_THR:
            i, j = ok[a], ok[b]
            pairs.append((idx.file[i], idx.file[j], float(s)))
            grp_uf.union(i, j)
            if s >= DUP_THR:
                dup_uf.union(i, j)
    clusters = {}
    for i in ok:
        clusters.setdefault(dup_uf.find(i), []).append(i)
    for members in clusters.values():
        if len(members) < 2:
            continue
        names = ", ".join(idx.file[m] for m in members)
        if idx.genre[members].nunique() > 1:
            for m in members:
                idx.loc[m, ["keep", "reason"]] = [False, f"label conflict: same audio as {names}"]
        else:
            for m in sorted(members)[1:]:
                idx.loc[m, ["keep", "reason"]] = [False, f"duplicate of {idx.file[sorted(members)[0]]}"]
    roots = {r: g for g, r in enumerate(sorted({grp_uf.find(i) for i in range(len(idx))}))}
    idx["group"] = [roots[grp_uf.find(i)] for i in range(len(idx))]
    idx["label"] = idx.genre.map({g: k for k, g in enumerate(F.GENRES)})
    pd.DataFrame(pairs, columns=["file_a", "file_b", "corr"]).to_csv(SPLITS / "similar_pairs.csv", index=False)

    clean = idx[idx.keep].reset_index(drop=True)
    print(f"[2/6] kept {len(clean)} / {len(idx)} clips, {clean.group.nunique()} groups")

    # 3. Protocol A: stratified group split ---------------------------------------------
    # test = 1 of 7 folds (~14%), val = 1 of 6 folds of the rest (~14%), train = rest (~72%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest_i, test_i = next(sgkf.split(clean, clean.label, clean.group))
    rest = clean.iloc[rest_i]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_j, va_j = next(sgkf2.split(rest, rest.label, rest.group))
    clean["split"] = "test"
    clean.loc[rest.index[tr_j], "split"] = "train"
    clean.loc[rest.index[va_j], "split"] = "val"
    clean["cv_fold"] = -1
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, f_i) in enumerate(cv.split(rest, rest.label, rest.group)):
        clean.loc[rest.index[f_i], "cv_fold"] = k
    clean["mel_path"] = [f"cache/mels/{Path(f).stem}.npy" for f in clean.file]
    cols = ["file", "path", "mel_path", "genre", "label", "group", "split", "cv_fold"]
    clean[cols].to_csv(SPLITS / "protocol_A.csv", index=False)
    idx.to_csv(SPLITS / "clean_index.csv", index=False)
    print("[3/6] protocol A:", dict(Counter(clean.split)))

    # 4. mel cache ----------------------------------------------------------------------
    print("[4/6] caching log-mels ...")
    Parallel(n_jobs=args.jobs)(delayed(mel_job)(ROOT / p, ROOT / m)
                               for p, m in zip(clean.path, clean.mel_path))
    tr = [np.load(ROOT / m).astype(np.float32) for m in clean.mel_path[clean.split == "train"]]
    cat = np.concatenate(tr, axis=1)
    np.savez(SPLITS / "protocol_A_mel_stats.npz", mean=cat.mean(1), std=cat.std(1))
    shapes = Counter(np.load(ROOT / m, mmap_mode="r").shape for m in clean.mel_path)
    (CONFIGS / "preprocess.json").write_text(json.dumps(F.preprocess_config(), indent=2))

    # 5. hand-crafted features ----------------------------------------------------------
    if not args.skip_features:
        print("[5/6] hand-crafted features (MLP baseline) ...")
        feats = Parallel(n_jobs=args.jobs)(delayed(feat_job)(ROOT / p) for p in clean.path)
        rows = [dict(file=f, segment=s, **dict(zip(F.handcrafted_feature_names(), v)))
                for f, segs in zip(clean.file, feats) for s, v in enumerate(segs)]
        pd.DataFrame(rows).to_csv(CACHE / "features_3s.csv", index=False)
    else:
        print("[5/6] skipped hand-crafted features")

    # 6. sanity checks + summary --------------------------------------------------------
    split_of = dict(zip(clean.file, clean.split))
    groups_multi = clean.groupby("group").split.nunique().max()
    cross = [(a, b) for a, b, _ in pairs if a in split_of and b in split_of and split_of[a] != split_of[b]]
    cv_groups = clean[clean.cv_fold >= 0].groupby("group").cv_fold.nunique().max()
    assert groups_multi == 1, "a group spans several splits"
    assert not cross, f"similar clips across splits: {cross}"
    assert cv_groups == 1, "a group spans several CV folds"

    log += [f"Clips: {len(idx)} found, {len(clean)} kept, {len(idx) - len(clean)} dropped",
            f"Groups: {clean.group.nunique()} ({(clean.groupby('group').size() > 1).sum()} with >1 clip)",
            f"Similar pairs (corr >= {GROUP_THR}): {len(pairs)}", "", "Dropped:"]
    log += [f"  {r.file}: {r.reason}" for r in idx[~idx.keep].itertuples()]
    log += ["", "Protocol A clips per genre and split:",
            pd.crosstab(clean.genre, clean.split, margins=True).to_string(), "",
            "CV folds (train+val) per genre:",
            pd.crosstab(clean.genre[clean.cv_fold >= 0], clean.cv_fold[clean.cv_fold >= 0]).to_string(), "",
            f"Mel cache shapes: {dict(shapes)}",
            "Leakage checks: every group in one split OK, no similar pair across splits OK, "
            "every group in one CV fold OK"]
    (REPORTS / "prepare_summary.txt").write_text("\n".join(log), encoding="utf-8")
    print("[6/6] done\n" + "\n".join(log))


if __name__ == "__main__":
    main()
