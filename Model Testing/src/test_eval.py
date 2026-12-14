"""Final evaluation on the LOCKED test set (138 clips). Run this once, after model selection is finished.

  .venv/Scripts/python src/test_eval.py                     # default experiments below
  .venv/Scripts/python src/test_eval.py ast_ft_v1_best m0_mlp

No retraining: every experiment already has 5 cross-validation models (runs/<exp>_fold{k}_s42/best.pt).
Each was trained on ~80% of train+val and early-stopped on the other ~20%, so together they use every
train+val clip and no epoch count has to be guessed. Each model is scored on the test set once:
  * per-model test scores -> mean +- std over the 5 models (how much a single trained model varies)
  * ensemble              -> average of the 5 models' probabilities (the "final system" score),
                             with a 95% bootstrap confidence interval (138 test clips: 1 clip ~ 0.7%)
Model choice was made on CV validation scores (reports/cv_summary.csv) BEFORE this script was run; the
test numbers are only reported, never used to pick or tune anything.

Output in reports/test/: test_summary.csv, test_folds.csv, test_per_class_f1.csv,
confusion_<exp>.png, probs_<exp>.npy (ensemble probabilities), test_comparison.png
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu  # noqa: E402
import models  # noqa: E402
from dataset import load_split  # noqa: E402
from evaluate import metrics, plot_confusion, predict_clips  # noqa: E402
from features import GENRES  # noqa: E402
from train import make_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "test"
N_FOLDS, SEED = 5, 42
DEFAULT = ["m0_mlp", "m1_cnn_noaug", "m1_cnn_aug", "cnn_v1_best", "m2_ast_probe", "m2_ast_ft", "ast_ft_v1_best"]
ROLE = {"m0_mlp": "M0 baseline MLP", "m1_cnn_noaug": "M1 CNN (hand-picked)", "m1_cnn_aug": "M1 CNN + aug (hand-picked)",
        "cnn_v1_best": "M1 CNN (Optuna)", "m2_ast_probe": "M2 AST linear probe",
        "m2_ast_ft": "M2 AST fine-tune (original)", "ast_ft_v1_best": "M2 AST fine-tune (Optuna) - FINAL",
        "m3_panns_probe": "M3 PANNs CNN14 linear probe", "panns_ft_v1_best": "M3 PANNs CNN14 fine-tune (Optuna)",
        "m4_eat_probe": "M4 EfficientAT linear probe", "eat_ft_v1_best": "M4 EfficientAT fine-tune (Optuna)",
        "m5_mert_probe": "M5 MERT linear probe", "mert_ft_v1_best": "M5 MERT fine-tune (Optuna)"}


def bootstrap_ci(probs: np.ndarray, y: np.ndarray, n: int = 2000, seed: int = 0):
    """95% CI of accuracy and macro-F1 by resampling test clips."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    pred = probs.argmax(1)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append((pred[i] == y[i]).mean())
        f1.append(f1_score(y[i], pred[i], average="macro", labels=range(len(GENRES)), zero_division=0))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


@torch.no_grad()
def eval_fold(exp: str, k: int, device) -> tuple[np.ndarray, np.ndarray]:
    ck = torch.load(ROOT / "runs" / f"{exp}_fold{k}_s{SEED}" / "best.pt", map_location="cpu")
    cfg = ck["config"]
    assert cfg["fold"] == k, f"{exp} fold {k}: checkpoint says fold {cfg['fold']}"
    data = make_data(cfg, load_split(cfg.get("protocol", "A"), k), device, include_test=True)
    model = models.build(cfg, in_dim=getattr(data, "dim", None))
    model.load_state_dict(ck["state_dict"])
    model = gpu.prepare_model(model, device)
    probs = predict_clips(model, data, "test", cfg.get("eval_clips_per_chunk", 32)).cpu().numpy()
    y = data.labels["test"].cpu().numpy()
    del model, data, ck
    gc.collect()
    torch.cuda.empty_cache()
    return probs, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", default=DEFAULT)
    exps = ap.parse_args().experiments
    OUT.mkdir(parents=True, exist_ok=True)
    device = gpu.setup(SEED)
    cv = pd.read_csv(ROOT / "reports" / "cv_summary.csv", index_col=0)

    fold_rows, summary, per_class = [], [], []
    for exp in exps:
        fold_probs, y = [], None
        for k in range(N_FOLDS):
            p, y = eval_fold(exp, k, device)
            m = metrics(torch.tensor(p), torch.tensor(y))
            fold_rows.append({"experiment": exp, "fold": k, "test_acc": m["acc"], "test_f1": m["macro_f1"],
                              "test_loss": m["loss"]})
            fold_probs.append(p)
        ens = np.mean(fold_probs, 0)
        np.save(OUT / f"probs_{exp}.npy", ens)
        m = metrics(torch.tensor(ens), torch.tensor(y))
        ci_acc, ci_f1 = bootstrap_ci(ens, y)
        f = pd.DataFrame([r for r in fold_rows if r["experiment"] == exp])
        summary.append({
            "experiment": exp, "role": ROLE.get(exp, ""),
            "cv_val_f1": cv.loc[exp, "val_f1_mean"] if exp in cv.index else np.nan,
            "test_f1_single_mean": f.test_f1.mean(), "test_f1_single_std": f.test_f1.std(),
            "test_acc_single_mean": f.test_acc.mean(),
            "test_f1_ensemble": m["macro_f1"], "test_f1_ci_low": ci_f1[0], "test_f1_ci_high": ci_f1[1],
            "test_acc_ensemble": m["acc"], "test_acc_ci_low": ci_acc[0], "test_acc_ci_high": ci_acc[1],
            "test_precision_ensemble": m["macro_precision"], "test_recall_ensemble": m["macro_recall"],
            "test_loss_ensemble": m["loss"]})
        per_class.append({"experiment": exp, **m["per_class_f1"]})
        plot_confusion(m["confusion"], OUT / f"confusion_{exp}.png",
                       f"{ROLE.get(exp, exp)}\nTEST (5-model ensemble): acc {m['acc']:.3f}, macro-F1 {m['macro_f1']:.3f}")
        (OUT / f"confusion_{exp}.json").write_text(json.dumps(m["confusion"]))
        print(f"{exp:16s} single {f.test_f1.mean():.3f} +- {f.test_f1.std():.3f} | ensemble F1 {m['macro_f1']:.3f} "
              f"[{ci_f1[0]:.3f}, {ci_f1[1]:.3f}] acc {m['acc']:.3f}", flush=True)

    # add to / update the existing tables, so models evaluated later (e.g. PANNs) join the earlier ones
    s = upsert(OUT / "test_summary.csv", pd.DataFrame(summary).set_index("experiment").round(4))
    folds = pd.DataFrame(fold_rows).round(4)
    if (OUT / "test_folds.csv").exists():
        old = pd.read_csv(OUT / "test_folds.csv")
        folds = pd.concat([old[~old.experiment.isin(exps)], folds], ignore_index=True)
    folds.to_csv(OUT / "test_folds.csv", index=False)
    pc = upsert(OUT / "test_per_class_f1.csv", pd.DataFrame(per_class).set_index("experiment").round(3))
    pd.set_option("display.width", 220)
    print("\nTEST SET (138 clips, used once):")
    print(s.drop(columns="role").round(3).to_string())
    print("\nTest per-class F1 (ensemble):")
    print(pc.round(2).to_string())
    plot_comparison(s)


def upsert(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        new = pd.concat([old.drop(index=new.index, errors="ignore"), new])
    new.to_csv(path)
    return new


def plot_comparison(s: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = s.sort_values("test_f1_ensemble")
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(max(12, 1.6 * len(s) + 1), 5.5))
    ax.bar(x - 0.27, s.cv_val_f1, 0.27, label="CV val F1 (mean of 5)", color="#9aa5b1")
    ax.bar(x, s.test_f1_single_mean, 0.27, yerr=s.test_f1_single_std, capsize=3,
           label="test F1, single model (mean +- std)", color="#5b8def")
    ax.bar(x + 0.27, s.test_f1_ensemble, 0.27,
           yerr=[s.test_f1_ensemble - s.test_f1_ci_low, s.test_f1_ci_high - s.test_f1_ensemble], capsize=3,
           label="test F1, 5-model ensemble (95% CI)", color="#1f3f8a")
    import textwrap
    ax.set_xticks(x, [textwrap.fill(ROLE.get(e, e), 16) for e in s.index], fontsize=8)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("macro-F1")
    ax.set_title("Locked test set (138 clips) vs cross-validation")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "test_comparison.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
