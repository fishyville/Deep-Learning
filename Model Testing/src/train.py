"""Train one model from a YAML config.

  .venv/Scripts/python src/train.py configs/m1_cnn_aug.yaml              # fixed train/val split
  .venv/Scripts/python src/train.py configs/m1_cnn_aug.yaml --fold 2     # CV fold 2 as validation
  .venv/Scripts/python src/train.py configs/m1_cnn_aug.yaml --seed 1 --epochs 3   # quick override

The test set is NOT touched here (it stays locked until the final runs).
Outputs in runs/<name>[_fold k]_s<seed>/: config.json, history.csv, best.pt, summary.json,
curves.png, confusion_val.png. One summary row is appended to reports/results.csv.

train() can also be called from Python (src/tune.py does this for Optuna): pass on_epoch(epoch, best_val_f1)
to report progress (it may raise to stop the run) and save=False to skip checkpoints/plots/results.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import gpu  # noqa: E402
import models  # noqa: E402
from dataset import FeatData, MelData, load_split  # noqa: E402
from evaluate import metrics, plot_confusion, plot_curves, predict_clips  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs (smoke tests)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.epochs:
        cfg["epochs"] = args.epochs
    train(cfg, args.fold, args.seed, args.name)


def make_data(cfg: dict, splits: dict, device, include_test: bool = False):
    """Data object for a config. Shared with test_eval.py so evaluation sees exactly the training setup
    (same windows; mel normalisation from the same training clips)."""
    if cfg["data"] == "mel":
        return MelData(splits, device, crop=cfg.get("crop_frames", F.SEGMENT_FRAMES),
                       crops_per_clip=cfg.get("crops_per_clip", 8), include_test=include_test)
    if cfg["data"] == "ast":
        return MelData(splits, device, crop=F.AST_FRAMES, eval_hop=cfg.get("eval_hop", 982),
                       crops_per_clip=cfg.get("crops_per_clip", 1), source="ast",
                       norm=(F.AST_MEAN, 2 * F.AST_STD),          # same normalisation as AST pretraining
                       store=cfg.get("store", "cpu"),             # keep VRAM for the model
                       include_test=include_test)
    if cfg["data"] == "panns":
        crop = cfg.get("crop_frames", 1000)                       # 1000 frames = 10 s (CNN14's training length)
        return MelData(splits, device, crop=crop, eval_hop=cfg.get("eval_hop", 500),
                       crops_per_clip=cfg.get("crops_per_clip", 1), source="panns",
                       norm=(F.PANNS_IN_MEAN, F.PANNS_IN_STD),    # undone inside the model (see PANNsCNN14)
                       store=cfg.get("store", "gpu"), include_test=include_test)
    if cfg["data"] == "eat":                                      # EfficientAT: cache is already normalised
        return MelData(splits, device, crop=cfg.get("crop_frames", 1000), eval_hop=cfg.get("eval_hop", 500),
                       crops_per_clip=cfg.get("crops_per_clip", 1), source="eat", norm=(0.0, 1.0),
                       store=cfg.get("store", "gpu"), include_test=include_test)
    if cfg["data"] == "mert":                                     # 24 kHz waveform "1-band spectrogram"
        crop = int(cfg.get("crop_seconds", 5) * F.MERT_SR)         # MERT was pretrained on 5-s excerpts
        return MelData(splits, device, crop=crop, eval_hop=int(cfg.get("eval_hop_seconds", 2.5) * F.MERT_SR),
                       crops_per_clip=cfg.get("crops_per_clip", 1), source="mert", norm=(0.0, 1.0),
                       store=cfg.get("store", "cpu"), include_test=include_test)
    if not include_test:
        splits = {k: v for k, v in splits.items() if k != "test"}
    return FeatData(splits, device)


def train(cfg: dict, fold: int = -1, seed: int = 42, name: str | None = None, on_epoch=None,
          save: bool = True, log=print) -> dict:
    name = name or cfg["name"]
    run_name = f"{name}{f'_fold{fold}' if fold >= 0 else ''}_s{seed}"
    cfg = {**cfg, "fold": fold, "seed": seed, "run": run_name}
    if save:
        out = ROOT / "runs" / run_name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))

    device = gpu.setup(seed)
    data = make_data(cfg, load_split(cfg.get("protocol", "A"), fold), device)
    model = models.build(cfg, in_dim=getattr(data, "dim", None))
    if cfg.get("init_from"):                                      # e.g. start fine-tuning from the linear probe
        tag = f"_fold{fold}" if fold >= 0 else ""
        ck = ROOT / cfg["init_from"].format(fold_tag=tag, seed=seed)
        model.load_state_dict(torch.load(ck, map_location="cpu")["state_dict"])
        log(f"initialised from {ck.relative_to(ROOT)}")
    model = gpu.prepare_model(model, device)
    n_params = models.count_params(model)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"{run_name}: {n_params / 1e6:.3f} M trainable / {n_total / 1e6:.1f} M params | train {data.n('train')} clips, "
          f"val {data.n('val')} clips | device {device}")

    aug = cfg.get("aug", {}) or {}
    mix_a = float(cfg.get("mixup_alpha", 0) or 0)
    ls = float(cfg.get("label_smoothing", 0.0))
    epochs, batch = cfg["epochs"], cfg["batch"]
    steps = sum(1 for _ in range(0, (data.n("train") * (data.crops_per_clip if hasattr(data, "crops_per_clip")
                                                         else data.W)) - batch + 1, batch))
    if hasattr(model, "param_groups"):                            # AST: head lr + layer-wise lr decay
        groups = model.param_groups(cfg)
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"],
                   "weight_decay": cfg["weight_decay"]}]
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * steps,
                                                pct_start=cfg.get("warmup_frac", 0.1))
    grad_clip = cfg.get("grad_clip")
    chunk = cfg.get("eval_clips_per_chunk", 32)
    beta = torch.distributions.Beta(mix_a, mix_a) if mix_a > 0 else None

    history, best, best_state, bad = [], (-1.0, math.inf), None, 0
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y in data.epoch(batch, aug):
            x = gpu.to_input(x)
            with gpu.autocast(device):
                if beta is not None:
                    lam = float(beta.sample())
                    perm = torch.randperm(x.shape[0], device=device)
                    logits = model(lam * x + (1 - lam) * x[perm])
                    loss = (lam * Fnn.cross_entropy(logits.float(), y, label_smoothing=ls)
                            + (1 - lam) * Fnn.cross_entropy(logits.float(), y[perm], label_smoothing=ls))
                else:
                    loss = Fnn.cross_entropy(model(x).float(), y, label_smoothing=ls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1

        nan = {"loss": math.nan, "acc": math.nan, "macro_f1": math.nan}
        tr = (metrics(predict_clips(model, data, "train", chunk), data.labels["train"])
              if cfg.get("eval_train_every_epoch", True) else nan)      # tuning skips this to save time
        va = metrics(predict_clips(model, data, "val", chunk), data.labels["val"])
        row = dict(epoch=epoch, lr=sched.get_last_lr()[0], train_batch_loss=tot / max(nb, 1),
                   **{f"train_{k}": tr[k] for k in ("loss", "acc", "macro_f1")},
                   **{f"val_{k}": va[k] for k in ("loss", "acc", "macro_f1")},
                   time_s=time.perf_counter() - t_start)
        history.append(row)
        improved = (va["macro_f1"] > best[0]) or (va["macro_f1"] == best[0] and va["loss"] < best[1])
        if improved:
            best, bad = (va["macro_f1"], va["loss"]), 0
            # keep the best weights in CPU RAM: a second 350 MB AST copy in VRAM pushed the 8 GB card into
            # Windows' shared-memory fallback and made every epoch ~5x slower
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            bad += 1
        if epoch == 1 or epoch % 5 == 0 or improved:
            log(f"ep {epoch:3d} | batch loss {row['train_batch_loss']:.3f} | train F1 {tr['macro_f1']:.3f} "
                  f"acc {tr['acc']:.3f} | val F1 {va['macro_f1']:.3f} acc {va['acc']:.3f} loss {va['loss']:.3f}"
                  f"{' *' if improved else ''}")
        if on_epoch is not None:
            on_epoch(epoch, best[0])            # Optuna: best-so-far val F1; may raise TrialPruned
        if bad >= cfg.get("patience", 15):
            log(f"early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    tr = metrics(predict_clips(model, data, "train", chunk), data.labels["train"])
    va = metrics(predict_clips(model, data, "val", chunk), data.labels["val"])
    hist = pd.DataFrame(history)

    summary = dict(run=run_name, model=cfg["model"], fold=fold, seed=seed, params=n_params,
                   params_total=n_total,
                   best_epoch=best_epoch, epochs_run=len(history), train_time_s=round(train_time, 1),
                   train_acc=tr["acc"], train_f1=tr["macro_f1"], val_acc=va["acc"], val_f1=va["macro_f1"],
                   val_loss=va["loss"], gap_f1=tr["macro_f1"] - va["macro_f1"])
    if save:
        torch.save({"state_dict": best_state, "config": cfg}, out / "best.pt")
        hist.to_csv(out / "history.csv", index=False)
        plot_curves(hist, out / "curves.png", f"{run_name}  (best epoch {best_epoch})")
        plot_confusion(va["confusion"], out / "confusion_val.png",
                       f"{run_name} val: acc {va['acc']:.3f}, macro-F1 {va['macro_f1']:.3f}")
        (out / "summary.json").write_text(json.dumps({**summary, "val_per_class_f1": va["per_class_f1"],
                                                       "val_confusion": va["confusion"]}, indent=2))
        res = ROOT / "reports" / "results.csv"
        new = pd.DataFrame([summary])
        if res.exists():                              # concat (not append) so new columns stay aligned
            new = pd.concat([pd.read_csv(res), new], ignore_index=True)
        new.to_csv(res, index=False)
    log(f"\nBEST epoch {best_epoch}: train F1 {tr['macro_f1']:.3f} | val acc {va['acc']:.3f} "
          f"F1 {va['macro_f1']:.3f} | gap {summary['gap_f1']:.3f} | {train_time / 60:.1f} min | {gpu.gpu_memory()}")
    log("val per-class F1: " + str({k: round(v, 2) for k, v in va["per_class_f1"].items()}))
    del model, data, opt, best_state
    torch.cuda.empty_cache()                           # free VRAM between Optuna trials
    return {**summary, "val_per_class_f1": va["per_class_f1"]}


if __name__ == "__main__":
    main()
