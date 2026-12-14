"""5-fold grouped cross-validation on train+val (test set stays locked).

  .venv/Scripts/python src/run_cv.py configs/m0_mlp.yaml configs/m1_cnn_noaug.yaml configs/m1_cnn_aug.yaml
  .venv/Scripts/python src/run_cv.py --aggregate-only           # just rebuild the summary

Each fold is a separate train.py process (clean GPU state). Folds that already have a summary.json are
skipped, so an interrupted run can be resumed. Results: reports/cv_summary.csv, reports/cv_per_class_f1.csv,
reports/cv_comparison.png
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5


def run(configs, seed):
    for cfg_path in configs:
        name = yaml.safe_load(Path(cfg_path).read_text())["name"]
        for k in range(N_FOLDS):
            out = ROOT / "runs" / f"{name}_fold{k}_s{seed}"
            if (out / "summary.json").exists():
                print(f"skip {out.name} (done)")
                continue
            t = time.perf_counter()
            print(f"=== {name} fold {k} ===", flush=True)
            log = ROOT / "runs" / f"log_{name}_fold{k}_s{seed}.txt"
            with open(log, "w") as f:
                subprocess.run([sys.executable, str(ROOT / "src" / "train.py"), cfg_path,
                                "--fold", str(k), "--seed", str(seed)], stdout=f, stderr=subprocess.STDOUT,
                               check=True, cwd=ROOT)
            s = json.loads((out / "summary.json").read_text())
            print(f"    val acc {s['val_acc']:.3f}  F1 {s['val_f1']:.3f}  gap {s['gap_f1']:.3f}  "
                  f"best ep {s['best_epoch']}  ({(time.perf_counter() - t) / 60:.1f} min)", flush=True)


def aggregate():
    rows, per_class = [], []
    for p in sorted((ROOT / "runs").glob("*_fold*_s*/summary.json")):
        s = json.loads(p.read_text())
        name = s["run"].rsplit("_fold", 1)[0]
        rows.append({"experiment": name, **{k: s[k] for k in ("fold", "seed", "params", "best_epoch",
                                                               "train_time_s", "train_f1", "val_acc",
                                                               "val_f1", "val_loss", "gap_f1")}})
        per_class.append({"experiment": name, "fold": s["fold"], **s["val_per_class_f1"]})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no CV runs found")
        return
    agg = df.groupby("experiment").agg(
        folds=("fold", "count"), params=("params", "first"),
        val_acc_mean=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
        val_f1_mean=("val_f1", "mean"), val_f1_std=("val_f1", "std"),
        train_f1_mean=("train_f1", "mean"), gap_f1_mean=("gap_f1", "mean"),
        best_epoch_mean=("best_epoch", "mean"), train_min_per_fold=("train_time_s", lambda x: x.mean() / 60),
    ).sort_values("val_f1_mean")
    agg.round(4).to_csv(ROOT / "reports" / "cv_summary.csv")
    df.to_csv(ROOT / "reports" / "cv_folds.csv", index=False)
    pc = pd.DataFrame(per_class).groupby("experiment").mean().drop(columns="fold")
    pc.round(3).to_csv(ROOT / "reports" / "cv_per_class_f1.csv")

    pd.set_option("display.width", 200)
    print("\nPer fold val macro-F1:")
    print(df.pivot_table(index="experiment", columns="fold", values="val_f1").round(3).to_string())
    print("\nCV summary (mean over folds):")
    print(agg.round(3).to_string())
    print("\nMean per-class val F1:")
    print(pc.round(2).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    names = list(agg.index)
    for i, n in enumerate(names):
        v = df[df.experiment == n]
        ax[0].scatter([i] * len(v), v.val_f1, alpha=0.6)
        ax[0].errorbar(i + 0.15, agg.loc[n, "val_f1_mean"], yerr=agg.loc[n, "val_f1_std"], fmt="o", c="k", capsize=5)
        ax[0].scatter([i - 0.15] * len(v), v.train_f1, marker="x", c="gray", alpha=0.6)
    ax[0].set_xticks(range(len(names)), names)
    ax[0].set_ylabel("macro-F1 (o = val per fold, x = train, black = mean ± std)")
    ax[0].set_title("5-fold CV: validation macro-F1")
    ax[0].grid(alpha=0.3)
    pc.loc[names].T.plot(kind="bar", ax=ax[1])
    ax[1].set_ylim(0.5, 1.0)
    ax[1].legend(ncol=3, fontsize=8, loc="lower left")
    ax[1].set_title("mean per-genre val F1")
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "cv_comparison.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    if not a.aggregate_only:
        run(a.configs, a.seed)
    aggregate()
